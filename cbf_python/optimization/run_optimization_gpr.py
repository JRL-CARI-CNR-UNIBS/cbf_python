"""
Optuna Multi-Objective Grid Optimization for GPR Dataset Generation.

Executes 2-second in-flight encounter slices across an oversampled 2D grid
of (h_target, v_rel) interaction regimes using NSGA-III to populate a 4D Pareto front:
  1. Maximize: performance (Mean progression scaling minus weighted Cartesian tracking error)
  2. Maximize: safety_index_min (Worst-case capsule-aware barrier margin min(out["h_min"]) [m])
  3. Minimize: normalized_jerk (Physical RMS joint jerk + velocity-error oscillation index)
  4. Minimize: unfeasible_count (Count of QP solver fallback occurrences: out["unfeasible_cnt"] == "UNFEASIBLE")
"""

from __future__ import annotations
import argparse
import itertools
from typing import Any, Dict, List, Tuple

import numpy as np
import optuna
import pinocchio as pin
from sharework import loadSharework

from cbf_python.controllers.base_optimal_controller import (
    BCFOptimalController,
    ControllerConfig,
)
from cbf_python.controllers.kernels.numba_kernels import append_cbf_rows_loop
from cbf_python.trajectory.joint_interpolator import SegmentedJointTrap
from cbf_python.utils.config_loader import load_yaml, populate_controller_config
from cbf_python.utils.obstacle_generators import compute_required_d
from cbf_python.utils.optimization_helpers import run_episode_with_timeout
from cbf_python.utils.simulation_helpers import (
    HOME,
    UR10E_JOINTS,
    plan_path,
)


def get_cruising_state(
    planner: SegmentedJointTrap,
    t_cruise: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample cruising state from the nominal planner."""
    q_nom, dq_nom, ddq_nom = planner.getMotionLaw(t_cruise)
    return (
        np.array(q_nom, dtype=np.float64),
        np.array(dq_nom, dtype=np.float64),
        np.array(ddq_nom, dtype=np.float64),
    )


def _calibrate_spawn_distance(
    ctrl: BCFOptimalController,
    q_cruise: np.ndarray,
    dq_cruise: np.ndarray,
    p_ee: np.ndarray,
    u_dir: np.ndarray,
    h_target: float,
    v_target: float,
    d_init: float,
) -> float:
    """Calibrate initial obstacle distance along u_dir so capsule-aware h_min(t=0) matches h_target."""
    cfg = ctrl.cfg
    model = ctrl.model
    data = model.createData()

    pin.computeForwardKinematicsDerivatives(model, data, q_cruise, dq_cruise, np.zeros_like(q_cruise))
    pin.updateFramePlacements(model, data)

    nF = len(ctrl.frames_ids)
    frames_p = np.zeros((nF, 3), dtype=np.float64)
    frames_v = np.zeros((nF, 3), dtype=np.float64)
    Jlins = np.zeros((nF, 3, ctrl.nq), dtype=np.float64)
    dJlins = np.zeros((nF, 3, ctrl.nq), dtype=np.float64)

    for i, f_id in enumerate(ctrl.frames_ids):
        frames_p[i, :] = data.oMf[f_id].translation
        twist = pin.getFrameVelocity(model, data, f_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        frames_v[i, :] = twist.linear

    margin_C = cfg.C_0 if getattr(cfg, "C_0", None) is not None else cfg.C
    obs_vel = (-v_target * u_dir).reshape(1, 3)
    obs_acc = np.zeros((1, 3), dtype=np.float64)
    sigma_zero = np.zeros(4, dtype=np.float64)

    d_spawn = max(0.01, float(d_init))
    for _ in range(5):
        obs_pos = (p_ee + d_spawn * u_dir).reshape(1, 3)
        _, h_eval, *_ = append_cbf_rows_loop(
            ctrl.A,
            ctrl.c,
            0,
            frames_p,
            frames_v,
            obs_pos,
            obs_vel,
            obs_acc,
            Jlins,
            dJlins,
            dq_cruise,
            cfg.Tr,
            cfg.a_s,
            margin_C,
            cfg.gamma,
            1e-12,
            False,
            -1,
            0.0,
            cfg.Tc,
            sigma_zero,
            cfg.beta,
            ctrl.capsule_segments,
            cfg.robot_capsule_radius,
            cfg.human_capsule_radius,
        )
        err = h_target - float(h_eval)
        if abs(err) < 1e-5:
            break
        d_spawn = max(0.01, d_spawn + err)

    return d_spawn


def run_slice_episode(
    cfg: ControllerConfig,
    h_target: float,
    v_target: float,
    t_cruise: float = 1.30,
    duration: float = 2.0,
    alpha_cart_error: float = 2.0,
) -> Dict[str, Any]:
    """Execute a 2.0s encounter slice starting at steady cruising velocity."""
    model_wrapper = loadSharework(UR10E_JOINTS)
    model = model_wrapper.model
    data = model.createData()

    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)

    # Initialize nominal planner
    planner = SegmentedJointTrap(Dq_max=cfg.Dq_max * 0.25, DDq_max=cfg.DDq_max * 0.125)
    plan_path(planner, HOME.copy())
    T_total = planner.computeTime()

    # Fast-forward robot to cruising condition
    q_cruise, dq_cruise, _ = get_cruising_state(planner, t_cruise % T_total)
    ctrl.reset_state(q_cruise, dq_cruise)

    # Determine Cartesian state of the tool frame at t_start
    tool_frame_id = ctrl.tool_frame_id
    pin.forwardKinematics(model, data, q_cruise, dq_cruise)
    pin.updateFramePlacements(model, data)
    T_tool = data.oMf[tool_frame_id]
    p_ee = np.array(T_tool.translation, dtype=np.float64)

    twist = pin.getFrameVelocity(model, data, tool_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    v_ee = np.array(twist.linear, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_ee))

    # Unit vector along motion direction
    u_dir = v_ee / v_norm if v_norm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Compute analytical required distance for target safety margin h, then calibrate for capsules
    v_r_proj = -v_norm
    margin_C = cfg.C_0 if getattr(cfg, "C_0", None) is not None else cfg.C
    r_total = (cfg.robot_capsule_radius + cfg.human_capsule_radius) if cfg.use_capsules else 0.0
    d_req = compute_required_d(
        h=h_target,
        v_r=v_r_proj,
        v_h=v_target,
        a_h=0.0,
        Tr=cfg.Tr,
        a_s=cfg.a_s,
        C=margin_C,
        tc=cfg.Tc,
    )
    d_init = max(0.01, d_req + r_total)
    d_spawn = _calibrate_spawn_distance(
        ctrl=ctrl,
        q_cruise=q_cruise,
        dq_cruise=dq_cruise,
        p_ee=p_ee,
        u_dir=u_dir,
        h_target=h_target,
        v_target=v_target,
        d_init=d_init,
    )

    # Spawn single obstacle in front of the robot's motion vector
    p_obs = p_ee + d_spawn * u_dir
    v_obs = -v_target * u_dir  # Closing velocity directed towards robot
    a_obs = np.zeros(3, dtype=np.float64)

    obs_positions = p_obs.reshape(1, 3)
    obs_velocities = v_obs.reshape(1, 3)
    obs_accelerations = a_obs.reshape(1, 3)

    # Slicing loop metrics
    t = 0.0
    trajectory_time = 0.0
    nsteps = 0
    sum_scale = 0.0
    sum_cart_error = 0.0
    trajectory_error_sum = 0.0
    min_s_index = float("inf")
    h_initial = None
    violations = 0
    sum_penetration = 0.0
    unfeasible_count = 0
    recovering_count = 0
    sum_jerk_sq = 0.0
    sum_osc = 0.0
    traj_cart_error_log: List[float] = []

    u_prev = np.zeros(ctrl.nq, dtype=np.float64)
    dot_e_prev = np.zeros(ctrl.nq, dtype=np.float64)
    Tc = cfg.Tc

    while t < duration:
        current_traj_time = (t_cruise + trajectory_time) % T_total
        nominal_q, nominal_Dq, nominal_DDq = planner.getMotionLaw(current_traj_time)

        try:
            out = ctrl.step(
                obs_pos=obs_positions,
                obs_vel=obs_velocities,
                obs_acc=obs_accelerations,
                nominal_q=nominal_q,
                nominal_Dq=nominal_Dq,
                nominal_DDq=nominal_DDq,
            )
            curr_scaling = float(out["Dtrajectory_time"])
            ee_pos = out["end_effector_pos"]
            ee_nom = out["Tbt_nominal"].translation
            cart_err = float(np.linalg.norm(ee_pos - ee_nom))
            traj_cart_error_log.append(cart_err)
            sum_cart_error += cart_err
            trajectory_error_sum += float(out["trajectory_error"])

            if out["unfeasible_cnt"] == "UNFEASIBLE":
                unfeasible_count += 1
            elif out["unfeasible_cnt"] == "RECOVERING":
                recovering_count += 1

            # Capsule-aware dynamic SSM barrier margin across all monitored links
            s_index = float(out["h_min"])
            if h_initial is None:
                h_initial = s_index
            if s_index < min_s_index:
                min_s_index = s_index
            if s_index < 0.0:
                violations += 1
                sum_penetration += (-s_index)

            # Physical joint jerk and velocity-error sign-reversal oscillation
            ddq = out["ddq"]
            dot_e = out["dq"] - curr_scaling * nominal_Dq
            if nsteps > 0:
                jerk = (ddq - u_prev) / Tc
                sum_jerk_sq += float(np.sum(jerk ** 2))
                osc = float(np.sum(np.maximum(0.0, -dot_e * dot_e_prev)))
                sum_osc += osc

            dot_e_prev = dot_e.copy()
            u_prev = ddq.copy()

        except Exception:
            return {
                "performance": -10.0,
                "safety_index_min": -10.0,
                "normalized_jerk": 1e4,
                "unfeasible_count": 1000,
                "recovering_count": 0,
                "h_initial": float(h_target),
                "mean_scaling": 0.0,
                "mean_cart_err": 10.0,
                "mean_traj_err": 10.0,
                "rms_jerk": 1e4,
                "mean_osc": 10.0,
                "tv_cart": 100.0,
                "safety_penetration": 10.0,
                "peak_penetration": 10.0,
                "mean_penetration": 10.0,
                "violation_rate": 1.0,
                "failed": True,
            }

        # Propagate obstacle in simulation
        obs_positions[0] += obs_velocities[0] * Tc

        t += Tc
        trajectory_time = out["trajectory_time"]
        sum_scale += curr_scaling
        nsteps += 1

    steps_safe = max(1, nsteps)
    mean_scale = sum_scale / steps_safe
    mean_cart_err = sum_cart_error / steps_safe
    mean_traj_err = trajectory_error_sum / steps_safe

    worst_s_index = min_s_index if min_s_index != float("inf") else 10.0
    worst_s_index = float(np.clip(worst_s_index, -10.0, 10.0))

    peak_penetration = float(max(0.0, -min_s_index)) if min_s_index != float("inf") else 0.0
    mean_penetration = float(sum_penetration / steps_safe)
    composite_penetration = float(peak_penetration + mean_penetration)
    violation_rate = float(violations / steps_safe)

    rms_jerk = float(np.sqrt(sum_jerk_sq / max(1, nsteps - 1))) if nsteps > 1 else 0.0
    mean_osc = float(sum_osc / max(1, nsteps - 1)) if nsteps > 1 else 0.0
    normalized_jerk = float((rms_jerk + 100.0 * mean_osc) / 1000.0)

    # Diagnostic TV Cartesian error
    err_arr = np.array(traj_cart_error_log)
    tv_cart = float(np.sum(np.abs(np.diff(err_arr))) / steps_safe) * 1000.0 if len(err_arr) > 1 else 0.0

    # Combined Task Performance Metric (maximize)
    perf_metric = float(mean_scale - alpha_cart_error * mean_cart_err)

    return {
        "performance": perf_metric,
        "safety_index_min": worst_s_index,
        "normalized_jerk": normalized_jerk,
        "unfeasible_count": int(unfeasible_count),
        "recovering_count": int(recovering_count),
        "h_initial": float(h_initial) if h_initial is not None else float(h_target),
        "mean_scaling": float(mean_scale),
        "mean_cart_err": float(mean_cart_err),
        "mean_traj_err": float(mean_traj_err),
        "rms_jerk": rms_jerk,
        "mean_osc": mean_osc,
        "tv_cart": tv_cart,
        "safety_penetration": composite_penetration,
        "peak_penetration": peak_penetration,
        "mean_penetration": mean_penetration,
        "violation_rate": violation_rate,
        "failed": False,
    }


def make_slice_objective(
    h_target: float,
    v_target: float,
    opt_cfg: Dict[str, Any],
):
    """Build Optuna multi-objective evaluation function for a single (h, v_rel) cell."""
    ep_cfg = opt_cfg.get("episode", {})
    Tc = float(ep_cfg.get("Tc", 0.002))
    duration = float(ep_cfg.get("duration", 2.0))
    alpha_cart = float(ep_cfg.get("alpha_cart_error", 2.0))
    t_cruise = float(ep_cfg.get("cruise_t_start", 1.30))
    timeout = float(opt_cfg.get("study", {}).get("timeout", 300.0))

    ranges = opt_cfg.get("ranges", {})
    ctrl_overrides = opt_cfg.get("controller", {})

    try:
        base_defaults = load_yaml("controller_defaults.yaml")
    except Exception:
        base_defaults = {}

    merged_ctrl = {"use_soft_tube": False, **base_defaults, **ctrl_overrides}
    fixed_delta_deg = float(ep_cfg.get("delta_deg", merged_ctrl.get("delta_deg", 4.5)))

    def objective(trial: optuna.Trial) -> Tuple[float, float, float, float]:
        cfg = ControllerConfig()
        populate_controller_config(cfg, merged_ctrl)
        cfg.Tc = Tc

        p_r = [float(x) for x in ranges.get("lambda_pos", [100.0, 100000.0])]
        v_r = [float(x) for x in ranges.get("lambda_vel", [0.01, 100.0])]
        a_r = [float(x) for x in ranges.get("lambda_acc", [1e-11, 1e-4])]
        s_r = [float(x) for x in ranges.get("lambda_scaling", [5.0, 500.0])]
        g_r = [float(x) for x in ranges.get("gamma", [0.5, 15.0])]

        cfg.lambda_pos = trial.suggest_float("lambda_pos", p_r[0], p_r[1], log=True)
        cfg.lambda_vel = trial.suggest_float("lambda_vel", v_r[0], v_r[1], log=True)
        cfg.lambda_acc = trial.suggest_float("lambda_acc", a_r[0], a_r[1], log=True)
        cfg.lambda_scaling = trial.suggest_float("lambda_scaling", s_r[0], s_r[1], log=True)
        cfg.gamma = trial.suggest_float("gamma", g_r[0], g_r[1], log=True)

        if cfg.use_soft_tube and "lambda_tube" in ranges:
            t_r = [float(x) for x in ranges.get("lambda_tube", [1.0e3, 1.0e7])]
            cfg.lambda_tube = trial.suggest_float("lambda_tube", t_r[0], t_r[1], log=True)

        if "delta_deg" in ranges:
            d_r = [float(x) for x in ranges["delta_deg"]]
            delta_deg = trial.suggest_float("delta_deg", d_r[0], d_r[1], log=False)
        else:
            delta_deg = fixed_delta_deg

        # Scale joint tube limits accordingly
        cfg.delta_q_max[0:2] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg)
        cfg.delta_q_max[2:4] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 2.0
        cfg.delta_q_max[4:6] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 4.0

        try:
            res = run_episode_with_timeout(
                run_slice_episode,
                cfg=cfg,
                h_target=h_target,
                v_target=v_target,
                t_cruise=t_cruise,
                duration=duration,
                alpha_cart_error=alpha_cart,
                timeout=timeout,
            )
        except (TimeoutError, Exception):
            return -10.0, -10.0, 1e4, 1000.0

        # Store rich diagnostics as trial user attributes
        trial.set_user_attr("unfeasible_count", int(res["unfeasible_count"]))
        trial.set_user_attr("recovering_count", int(res["recovering_count"]))
        trial.set_user_attr("h_target", float(h_target))
        trial.set_user_attr("v_target", float(v_target))
        trial.set_user_attr("h_initial", float(res["h_initial"]))
        trial.set_user_attr("delta_deg", float(delta_deg))
        trial.set_user_attr("mean_scaling", float(res["mean_scaling"]))
        trial.set_user_attr("cartesian_error_mean_m", float(res["mean_cart_err"]))
        trial.set_user_attr("joint_traj_err_rad", float(res["mean_traj_err"]))
        trial.set_user_attr("rms_jerk_rad_s3", float(res["rms_jerk"]))
        trial.set_user_attr("mean_osc", float(res["mean_osc"]))
        trial.set_user_attr("tv_cart", float(res["tv_cart"]))
        trial.set_user_attr("safety_penetration_m", float(res["safety_penetration"]))
        trial.set_user_attr("peak_penetration_cm", float(res["peak_penetration"] * 100.0))
        trial.set_user_attr("mean_penetration_cm", float(res["mean_penetration"] * 100.0))
        trial.set_user_attr("violation_rate", float(res["violation_rate"]))

        return (
            float(res["performance"]),
            float(res["safety_index_min"]),
            float(res["normalized_jerk"]),
            float(res["unfeasible_count"]),
        )

    return objective


def main(config_file: str = "optimization_gpr.yaml", argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Optuna GPR grid optimization")
    parser.add_argument("--config", type=str, default=config_file, help="Configuration YAML file")
    parser.add_argument("--max_points", type=int, default=None, help="Cap number of grid cells for testing")
    parser.add_argument("--sqlite", action="store_true", help="Force SQLite storage instead of PostgreSQL URL")
    args = parser.parse_args(argv)

    opt_cfg = load_yaml(args.config)
    db_cfg = opt_cfg.get("database", {})
    study_cfg = opt_cfg.get("study", {})
    grid_cfg = opt_cfg.get("grid", {})
    ep_cfg = opt_cfg.get("episode", {})
    ranges = opt_cfg.get("ranges", {})
    ctrl_overrides = opt_cfg.get("controller", {})

    try:
        base_defaults = load_yaml("controller_defaults.yaml")
    except Exception:
        base_defaults = {}
    merged_ctrl = {"use_soft_tube": False, **base_defaults, **ctrl_overrides}
    cfg_preview = ControllerConfig()
    populate_controller_config(cfg_preview, merged_ctrl)

    h_values = [float(x) for x in grid_cfg.get("h_values", [0.0, 0.2, 0.5])]
    v_values = [float(x) for x in grid_cfg.get("v_values", [0.0, 0.5, 1.0])]

    all_grid_points = list(itertools.product(h_values, v_values))
    if args.max_points is not None:
        all_grid_points = all_grid_points[: args.max_points]

    delta_mode = "optimized" if "delta_deg" in ranges else f"fixed={float(ep_cfg.get('delta_deg', merged_ctrl.get('delta_deg', 4.5)))} deg"
    print(f"=== Starting GPR Grid Optimization across {len(all_grid_points)} Regimes ===")
    print(
        f"Controller: soft_tube={cfg_preview.use_soft_tube}, use_capsules={cfg_preview.use_capsules}, "
        f"links={cfg_preview.robot_links}, delta_deg={delta_mode}"
    )
    print(f"h values ({len(h_values)}): {h_values}")
    print(f"v values ({len(v_values)}): {v_values}")

    force_sqlite = bool(args.sqlite)
    use_sqlite_fallback = bool(db_cfg.get("use_sqlite_fallback", True))
    db_url = str(db_cfg.get("url", "") or "").strip()
    sqlite_path = db_cfg.get("sqlite_path", "optuna_gpr_grid.db")
    storage: Any = None

    if force_sqlite:
        storage = f"sqlite:///{sqlite_path}"
        print(f"Using SQLite storage (--sqlite): {storage}")
    else:
        if db_url:
            try:
                storage = optuna.storages.RDBStorage(url=db_url)
            except Exception as exc:
                if not use_sqlite_fallback:
                    raise
                print(f"RDBStorage connection failed ({exc}); falling back to SQLite.")
        if storage is None and (use_sqlite_fallback or not db_url):
            storage = f"sqlite:///{sqlite_path}"
            print(f"Using SQLite fallback storage: {storage}")

    prefix = study_cfg.get("name_prefix", "gpr_slice_capsule")
    n_trials = int(study_cfg.get("n_trials", 35))
    n_jobs = int(study_cfg.get("n_jobs", 1))

    for idx, (h_t, v_t) in enumerate(all_grid_points):
        study_name = f"{prefix}_h_{h_t:+.3f}_v_{v_t:+.2f}".replace("+", "p").replace("-", "m")
        print(f"\n[{idx + 1}/{len(all_grid_points)}] Launching study '{study_name}' (h={h_t:.3f}, v={v_t:.2f})")

        study = optuna.create_study(
            directions=["maximize", "maximize", "minimize", "minimize"],
            storage=storage,
            study_name=study_name,
            sampler=optuna.samplers.NSGAIIISampler(),
            load_if_exists=True,
        )
        study.set_metric_names(["performance", "safety_index_min", "normalized_jerk", "unfeasible_count"])

        completed_count = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        needed_trials = max(0, n_trials - completed_count)

        if needed_trials > 0:
            study.optimize(
                make_slice_objective(h_target=h_t, v_target=v_t, opt_cfg=opt_cfg),
                n_trials=needed_trials,
                n_jobs=n_jobs,
            )
            print(f"Completed {needed_trials} new trials (total {len(study.trials)}) for '{study_name}'.")
        else:
            print(f"Study '{study_name}' already has {completed_count} completed trials. Skipping.")

    print("\n=== All Grid Optimization Studies Completed Successfully! ===")


if __name__ == "__main__":
    main()
