"""
Optuna Multi-Objective Grid Optimization for GPR Dataset Generation.

Workflow Overview
-----------------
To train a Gaussian Process Regression (GPR) model that adapts QP controller
weights online, we first build an Optuna database of Pareto-optimal parameter
sets across a 2D interaction grid of ``(h_target, v_rel_target)``:

  - ``h_target`` [m]: Initial stopping-horizon safety margin ``h = d_min - C_0``
    (``h >= 0`` is inside the safe set; ``h < 0`` is a protective violation).
  - ``v_rel_target = v_r - v_h`` [m/s]: Line-of-sight relative velocity from the
    obstacle toward the robot (``v_rel < 0`` means approaching / closing;
    ``v_rel > 0`` means separating).

Why 0.50 s Local Slices + a 4-Scenario Ensemble?
------------------------------------------------
1. **Short horizon (0.50 s = 250 steps at 500 Hz):** Long constant-velocity
   encounters cause ``(h, v_rel)`` to drift across multiple grid cells (regime
   smearing) and can force unavoidable collisions through a hard joint-space
   tube (``use_soft_tube=False``). A 0.50 s window matches the robot's reaction
   and braking timescale (~0.43 s) so metrics remain tied to ``(h_target, v_rel_target)``.
2. **4-scenario ensemble:** Evaluating one posture and speed split risks
   overfitting to a single Jacobian conditioning or robot-driven braking. Running
   four complementary scenarios per trial forces Optuna to pick generalizable weights.

NSGA-III Objectives (4D Pareto Front per Grid Cell)
---------------------------------------------------
  1. Maximize ``performance``: mean trajectory scaling minus weighted Cartesian error.
  2. Maximize ``safety_index_min``: worst-case capsule-aware ``h_min`` across all steps/scenarios.
  3. Minimize ``normalized_jerk``: ``0.5 * mean + 0.5 * max`` of physical jerk + oscillation.
  4. Minimize ``unfeasible_count``: total QP fallback cycles (``"UNFEASIBLE"``) across scenarios.
"""

from __future__ import annotations
import argparse
import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from cbf_python.utils.optimization_helpers import (
    compute_closed_loop_settling,
    lambda_pos_from_tau_exact,
    max_overdamped_lambda_acc,
    run_episode_with_timeout,
)
from cbf_python.utils.simulation_helpers import (
    HOME,
    UR10E_JOINTS,
    plan_path,
)


# Four deterministic encounter scenarios evaluated per Optuna trial so a single
# parameter vector cannot overfit to one arm posture, approach angle, or v_r/v_h split:
#   1. fast_headon_tool      : High-speed tool cruise (~0.70 m/s), head-on -> robot-driven braking.
#   2. moderate_oblique_tool : Medium lateral sweep (~0.45 m/s), 35 deg oblique -> scaling vs. evasion.
#   3. slow_human_driven_tool: Low speed / lower manipulability (~0.15 m/s) -> human-driven closing.
#   4. mid_link_capsule      : Medium sweep (~0.53 m/s), obstacle aimed at forearm capsule wall.
DEFAULT_SCENARIOS: List[Dict[str, Any]] = [
    {"name": "fast_headon_tool", "t_start": 1.30, "lateral_angle_deg": 0.0, "target": "tool"},
    {"name": "moderate_oblique_tool", "t_start": 7.72, "lateral_angle_deg": 35.0, "target": "tool"},
    {"name": "slow_human_driven_tool", "t_start": 4.63, "lateral_angle_deg": 0.0, "target": "tool"},
    {"name": "mid_link_capsule", "t_start": 10.81, "lateral_angle_deg": 0.0, "target": "mid_link"},
]


def get_cruising_state(
    planner: SegmentedJointTrap,
    t_cruise: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an in-flight state ``(q, dq, ddq)`` from the nominal path planner.

    Starting "in-flight" at ``t_cruise`` (rather than from zero velocity at rest)
    is essential so the robot already carries realistic cruising momentum when the
    safety encounter begins.
    """
    q_nom, dq_nom, ddq_nom = planner.getMotionLaw(t_cruise)
    return (
        np.array(q_nom, dtype=np.float64),
        np.array(dq_nom, dtype=np.float64),
        np.array(ddq_nom, dtype=np.float64),
    )


def _compute_scenario_anchor_and_direction(
    frames_p: np.ndarray,
    frames_v: np.ndarray,
    target: str = "tool",
    lateral_angle_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Determine the robot anchor point, its velocity, and obstacle approach direction ``u_dir``.

    Note: ``u_dir`` points *from* the robot anchor *toward* the spawned obstacle, so
    a positive obstacle speed ``vh_cmd`` moves along ``-u_dir`` (closing toward the robot).

    - ``target == "mid_link"``: Anchors at the midpoint of the proximal capsule
      (``frames_p[0] -> frames_p[1]``) and builds an outward normal perpendicular to
      the capsule axis facing away from ``tool0`` so the obstacle tests the cylinder
      wall rather than hitting the distal wrist/tool first.
    - ``target == "tool"``: Anchors at ``tool0`` (``frames_p[-1]``) along the tool's
      motion direction ``u_vel``, optionally tilted horizontally by ``lateral_angle_deg``
      toward the operator side (``+x``) for oblique reach encounters.
    """
    if target == "mid_link" and frames_p.shape[0] >= 2:
        p_anc = 0.5 * (frames_p[0] + frames_p[1])
        v_anc = 0.5 * (frames_v[0] + frames_v[1])
        seg = frames_p[1] - frames_p[0]
        seg_norm = float(np.linalg.norm(seg))
        e_seg = (seg / seg_norm) if seg_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        # Project "away from tool0" orthogonal to the link axis so the obstacle
        # approaches the forearm cylinder wall without triggering wrist/tool first.
        away = p_anc - frames_p[-1]
        u_dir = away - float(np.dot(away, e_seg)) * e_seg
        v_perp = v_anc - float(np.dot(v_anc, e_seg)) * e_seg
        if float(np.linalg.norm(v_perp)) > 1e-3 and float(np.dot(v_perp, away)) > 0.0:
            u_dir = v_perp

        u_norm = float(np.linalg.norm(u_dir))
        if u_norm <= 1e-6:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            u_dir = fallback - float(np.dot(fallback, e_seg)) * e_seg
            u_norm = float(np.linalg.norm(u_dir))
        u_dir = (u_dir / u_norm) if u_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return p_anc, v_anc, u_dir

    # Tool-frame anchor: align with current tool Cartesian velocity vector
    p_anc = frames_p[-1]
    v_anc = frames_v[-1]
    v_norm = float(np.linalg.norm(v_anc))
    u_vel = v_anc / v_norm if v_norm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    if abs(lateral_angle_deg) > 1e-6:
        # Build horizontal normal orthogonal to u_vel, oriented toward +x (operator side)
        n_lat = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), u_vel)
        lat_norm = float(np.linalg.norm(n_lat))
        n_lat = (n_lat / lat_norm) if lat_norm >= 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if n_lat[0] < 0.0:
            n_lat = -n_lat
        theta = float(np.deg2rad(lateral_angle_deg))
        u_dir = np.cos(theta) * u_vel + np.sin(theta) * n_lat
        u_dir = u_dir / max(1e-9, float(np.linalg.norm(u_dir)))
    else:
        u_dir = u_vel

    return p_anc, v_anc, u_dir


def _calibrate_spawn_state(
    ctrl: BCFOptimalController,
    q0: np.ndarray,
    dq0: np.ndarray,
    frames_p: np.ndarray,
    frames_v: np.ndarray,
    p_anc: np.ndarray,
    v_anc: np.ndarray,
    u_dir: np.ndarray,
    h_target: float,
    v_rel_target: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrate initial obstacle ``(pos, vel)`` for exact ``(h_target, v_rel_target)``.

    Why an iterative calibration loop is needed
    -------------------------------------------
    ``compute_required_d(...) + r_total`` gives an accurate analytical starting guess
    for a single point along ``u_dir``, *but* the real controller evaluates all robot
    link capsules simultaneously and uses causality lower bound ``tc``. Another link
    or segment projection can therefore become the critical (minimum-``h``) pair,
    shifting ``h_min(0)`` and ``v_rel(0)`` by several centimeters or cm/s.

    We resolve this with a nested fixed-point loop calling ``append_cbf_rows_loop``
    with ``HAS_CBF=False`` (read-only distance/margin evaluation, no QP assembly):
      - **Inner loop:** Nudges spawn distance ``d_spawn`` so the critical capsule
        pair reports ``h_min(0) == h_target`` within ``1e-5 m``.
      - **Outer loop:** Adjusts obstacle speed ``vh_cmd`` (plus analytical distance
        compensation ``d_req_new - d_req_old``) so ``vr_min - vh_min == v_rel_target``
        within ``1e-4 m/s``.
    """
    cfg = ctrl.cfg
    nF = len(ctrl.frames_ids)
    Jlins = np.zeros((nF, 3, ctrl.nq), dtype=np.float64)
    dJlins = np.zeros((nF, 3, ctrl.nq), dtype=np.float64)

    margin_C = cfg.C_0 if getattr(cfg, "C_0", None) is not None else cfg.C
    r_total = (cfg.robot_capsule_radius + cfg.human_capsule_radius) if cfg.use_capsules else 0.0

    # Initial projection along line of sight: robot moving along -u_dir approaches obstacle
    vr_init = float(np.dot(-u_dir, v_anc))
    vh_cmd = vr_init - v_rel_target

    d_req = compute_required_d(
        h=h_target,
        v_r=vr_init,
        v_h=vh_cmd,
        a_h=0.0,
        Tr=cfg.Tr,
        a_s=cfg.a_s,
        C=margin_C,
        tc=cfg.Tc,
    )
    d_spawn = max(0.01, d_req + r_total)
    obs_acc = np.zeros((1, 3), dtype=np.float64)
    sigma_zero = np.zeros(4, dtype=np.float64)

    obs_pos = (p_anc + d_spawn * u_dir).reshape(1, 3)
    obs_vel = (-vh_cmd * u_dir).reshape(1, 3)
    h_eval = h_target
    vr_eval = vr_init
    vh_eval = vh_cmd

    for _ in range(8):
        # Inner loop: converge d_spawn for the current obstacle speed vh_cmd
        for _ in range(5):
            obs_pos = (p_anc + d_spawn * u_dir).reshape(1, 3)
            obs_vel = (-vh_cmd * u_dir).reshape(1, 3)
            _, h_eval, _, vr_eval, vh_eval, *_ = append_cbf_rows_loop(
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
                dq0,
                cfg.Tr,
                cfg.a_s,
                margin_C,
                cfg.gamma,
                1e-12,
                False,  # HAS_CBF=False: read-only barrier evaluation without writing QP rows
                -1,
                0.0,
                cfg.Tc,
                sigma_zero,
                cfg.beta,
                ctrl.capsule_segments,
                cfg.robot_capsule_radius,
                cfg.human_capsule_radius,
            )
            err_h = h_target - float(h_eval)
            if abs(err_h) < 1e-5:
                break
            d_spawn = max(0.01, d_spawn + err_h)

        err_v = (float(vr_eval) - float(vh_eval)) - v_rel_target
        if abs(h_target - float(h_eval)) < 1e-5 and abs(err_v) < 1e-4:
            break

        # Outer loop: correct vh_cmd and analytically re-seed d_spawn to avoid lag
        vh_cmd_new = vh_cmd + err_v
        d_req_new = compute_required_d(
            h=h_target,
            v_r=float(vr_eval),
            v_h=float(vr_eval) - v_rel_target,
            a_h=0.0,
            Tr=cfg.Tr,
            a_s=cfg.a_s,
            C=margin_C,
            tc=cfg.Tc,
        )
        d_req_old = compute_required_d(
            h=h_target,
            v_r=float(vr_eval),
            v_h=float(vh_eval),
            a_h=0.0,
            Tr=cfg.Tr,
            a_s=cfg.a_s,
            C=margin_C,
            tc=cfg.Tc,
        )
        vh_cmd = vh_cmd_new
        d_spawn = max(0.01, d_spawn + (d_req_new - d_req_old))

    return obs_pos.astype(np.float64), obs_vel.astype(np.float64)


def run_slice_episode(
    cfg: ControllerConfig,
    h_target: float,
    v_rel_target: float,
    t_cruise: float = 1.30,
    duration: float = 0.50,
    alpha_cart_error: float = 2.0,
    lateral_angle_deg: float = 0.0,
    target: str = "tool",
    model_wrapper: Optional[Any] = None,
    ctrl: Optional[BCFOptimalController] = None,
    planner: Optional[SegmentedJointTrap] = None,
) -> Dict[str, Any]:
    """Execute one local encounter slice starting at calibrated ``(h_target, v_rel_target)``.

    Optional ``model_wrapper``, ``ctrl``, and ``planner`` may be passed in by
    ``run_multi_scenario_slice`` so Pinocchio/URDF loading is done only once per trial.
    """
    # ------------------------------------------------------------------
    # 1. Setup & Reuse of Model / Controller / Nominal Planner
    # ------------------------------------------------------------------
    if model_wrapper is None:
        model_wrapper = loadSharework(UR10E_JOINTS)
    model = model_wrapper.model
    data = model.createData()

    if ctrl is None:
        ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)

    if planner is None:
        planner = SegmentedJointTrap(Dq_max=cfg.Dq_max * 0.25, DDq_max=cfg.DDq_max * 0.125)
        plan_path(planner, HOME.copy())
    T_total = planner.computeTime()

    # ------------------------------------------------------------------
    # 2. In-Flight Kinematics & Calibrated Obstacle Spawning
    # ------------------------------------------------------------------
    q_cruise, dq_cruise, _ = get_cruising_state(planner, t_cruise % T_total)
    ctrl.reset_state(q_cruise, dq_cruise)

    pin.computeForwardKinematicsDerivatives(model, data, q_cruise, dq_cruise, np.zeros_like(q_cruise))
    pin.updateFramePlacements(model, data)

    nF = len(ctrl.frames_ids)
    frames_p = np.zeros((nF, 3), dtype=np.float64)
    frames_v = np.zeros((nF, 3), dtype=np.float64)
    for i, f_id in enumerate(ctrl.frames_ids):
        frames_p[i, :] = data.oMf[f_id].translation
        twist = pin.getFrameVelocity(model, data, f_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        frames_v[i, :] = twist.linear

    p_anc, v_anc, u_dir = _compute_scenario_anchor_and_direction(
        frames_p=frames_p,
        frames_v=frames_v,
        target=target,
        lateral_angle_deg=lateral_angle_deg,
    )

    obs_positions, obs_velocities = _calibrate_spawn_state(
        ctrl=ctrl,
        q0=q_cruise,
        dq0=dq_cruise,
        frames_p=frames_p,
        frames_v=frames_v,
        p_anc=p_anc,
        v_anc=v_anc,
        u_dir=u_dir,
        h_target=h_target,
        v_rel_target=v_rel_target,
    )
    obs_accelerations = np.zeros((1, 3), dtype=np.float64)

    # ------------------------------------------------------------------
    # 3. Closed-Loop 500 Hz Simulation & Metric Accumulation
    # ------------------------------------------------------------------
    t = 0.0
    trajectory_time = 0.0
    nsteps = 0
    sum_scale = 0.0
    sum_cart_error = 0.0
    trajectory_error_sum = 0.0
    min_s_index = float("inf")
    h_initial = None
    vr_initial = None
    vh_initial = None
    v_rel_initial = None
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
            # 3a. Path progression scaling and tool Cartesian tracking error
            curr_scaling = float(out["Dtrajectory_time"])
            ee_pos = out["end_effector_pos"]
            ee_nom = out["Tbt_nominal"].translation
            cart_err = float(np.linalg.norm(ee_pos - ee_nom))
            traj_cart_error_log.append(cart_err)
            sum_cart_error += cart_err
            trajectory_error_sum += float(out["trajectory_error"])

            # 3b. QP feasibility vs. tube recovery accounting
            # Only actual QP fallback steps ("UNFEASIBLE") count toward unfeasible_count;
            # post-fallback contraction steps ("RECOVERING") are tracked separately.
            if out["unfeasible_cnt"] == "UNFEASIBLE":
                unfeasible_count += 1
            elif out["unfeasible_cnt"] == "RECOVERING":
                recovering_count += 1

            # 3c. Capsule-aware stopping-horizon safety margin h_min across all links
            s_index = float(out["h_min"])
            if h_initial is None:
                h_initial = s_index
                vr_initial = float(out["vr_min"])
                vh_initial = float(out["vh_min"])
                v_rel_initial = vr_initial - vh_initial
            if s_index < min_s_index:
                min_s_index = s_index
            if s_index < 0.0:
                violations += 1
                sum_penetration += (-s_index)

            # 3d. Physical joint jerk (du/dt) and velocity-error sign-reversal oscillation
            # dot_e compares actual dq against the time-scaled nominal velocity
            # curr_scaling * nominal_Dq so slowing down smoothly is not penalized.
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
            # Numerical failure / divergence: return worst-case sentinel penalties
            return {
                "performance": -10.0,
                "safety_index_min": -10.0,
                "normalized_jerk": 1e4,
                "unfeasible_count": 1000,
                "recovering_count": 0,
                "h_initial": float(h_target),
                "vr_initial": 0.0,
                "vh_initial": 0.0,
                "v_rel_initial": float(v_rel_target),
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

        # Advance obstacle along constant-velocity straight-line trajectory
        obs_positions[0] += obs_velocities[0] * Tc

        t += Tc
        trajectory_time = out["trajectory_time"]
        sum_scale += curr_scaling
        nsteps += 1

    # ------------------------------------------------------------------
    # 4. Episode Summary Metrics
    # ------------------------------------------------------------------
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
    # Normalize physical jerk (~1000 rad/s^3) + oscillation into O(1) dimensionless scale
    normalized_jerk = float((rms_jerk + 100.0 * mean_osc) / 1000.0)

    # Legacy diagnostic: Total Variation (TV) of Cartesian error [mm/step]
    err_arr = np.array(traj_cart_error_log)
    tv_cart = float(np.sum(np.abs(np.diff(err_arr))) / steps_safe) * 1000.0 if len(err_arr) > 1 else 0.0

    # Task Performance Objective (maximize): progression minus weighted Cartesian deviation
    perf_metric = float(mean_scale - alpha_cart_error * mean_cart_err)

    return {
        "performance": perf_metric,
        "safety_index_min": worst_s_index,
        "normalized_jerk": normalized_jerk,
        "unfeasible_count": int(unfeasible_count),
        "recovering_count": int(recovering_count),
        "h_initial": float(h_initial) if h_initial is not None else float(h_target),
        "vr_initial": float(vr_initial) if vr_initial is not None else 0.0,
        "vh_initial": float(vh_initial) if vh_initial is not None else 0.0,
        "v_rel_initial": float(v_rel_initial) if v_rel_initial is not None else float(v_rel_target),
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


def run_multi_scenario_slice(
    cfg: ControllerConfig,
    h_target: float,
    v_rel_target: float,
    scenarios: Optional[Sequence[Dict[str, Any]]] = None,
    duration: float = 0.50,
    alpha_cart_error: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate a posture/angle/link scenario ensemble at fixed ``(h_target, v_rel_target)``.

    Builds the Pinocchio UR10e model, controller, and nominal planner once per trial
    and resets the controller cleanly before each scenario.

    Ensemble Aggregation Rationale
    ------------------------------
      - ``performance``      : ``mean`` across scenarios (balanced average productivity).
      - ``safety_index_min`` : ``min`` across scenarios (worst-case safety cannot be hidden).
      - ``normalized_jerk``  : ``0.5 * mean + 0.5 * max`` (penalizes single-posture chatter).
      - ``unfeasible_count`` : ``sum`` across scenarios (prefers zero fallbacks everywhere).
    """
    scenario_list = list(scenarios) if scenarios else DEFAULT_SCENARIOS

    model_wrapper = loadSharework(UR10E_JOINTS)
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)
    planner = SegmentedJointTrap(Dq_max=cfg.Dq_max * 0.25, DDq_max=cfg.DDq_max * 0.125)
    plan_path(planner, HOME.copy())

    results: List[Dict[str, Any]] = []
    for sc in scenario_list:
        res = run_slice_episode(
            cfg=cfg,
            h_target=h_target,
            v_rel_target=v_rel_target,
            t_cruise=float(sc.get("t_start", 1.30)),
            duration=duration,
            alpha_cart_error=alpha_cart_error,
            lateral_angle_deg=float(sc.get("lateral_angle_deg", 0.0)),
            target=str(sc.get("target", "tool")),
            model_wrapper=model_wrapper,
            ctrl=ctrl,
            planner=planner,
        )
        if res.get("failed", False):
            return {
                "performance": -10.0,
                "safety_index_min": -10.0,
                "normalized_jerk": 1e4,
                "unfeasible_count": 1000,
                "recovering_count": 0,
                "h_initial": float(h_target),
                "v_rel_initial": float(v_rel_target),
                "h_initial_err_max": 10.0,
                "v_rel_initial_err_max": 10.0,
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
                "n_scenarios": len(scenario_list),
                "failed": True,
            }
        results.append(res)

    perfs = [r["performance"] for r in results]
    safes = [r["safety_index_min"] for r in results]
    jerks = [r["normalized_jerk"] for r in results]

    return {
        "performance": float(np.mean(perfs)),
        "safety_index_min": float(np.min(safes)),
        "normalized_jerk": float(0.5 * np.mean(jerks) + 0.5 * np.max(jerks)),
        "unfeasible_count": int(sum(r["unfeasible_count"] for r in results)),
        "recovering_count": int(sum(r["recovering_count"] for r in results)),
        "h_initial": float(results[0]["h_initial"]),
        "v_rel_initial": float(results[0]["v_rel_initial"]),
        "h_initial_err_max": float(max(abs(r["h_initial"] - h_target) for r in results)),
        "v_rel_initial_err_max": float(max(abs(r["v_rel_initial"] - v_rel_target) for r in results)),
        "mean_scaling": float(np.mean([r["mean_scaling"] for r in results])),
        "mean_cart_err": float(np.mean([r["mean_cart_err"] for r in results])),
        "mean_traj_err": float(np.mean([r["mean_traj_err"] for r in results])),
        "rms_jerk": float(np.mean([r["rms_jerk"] for r in results])),
        "mean_osc": float(np.mean([r["mean_osc"] for r in results])),
        "tv_cart": float(np.mean([r["tv_cart"] for r in results])),
        "safety_penetration": float(np.max([r["safety_penetration"] for r in results])),
        "peak_penetration": float(np.max([r["peak_penetration"] for r in results])),
        "mean_penetration": float(np.mean([r["mean_penetration"] for r in results])),
        "violation_rate": float(np.mean([r["violation_rate"] for r in results])),
        "n_scenarios": len(results),
        "scenario_performances": [float(x) for x in perfs],
        "scenario_safety_mins": [float(x) for x in safes],
        "failed": False,
    }


def _resolve_tau_exact_range(
    h_target: float,
    v_rel_target: float,
    ranges: Dict[str, Any],
) -> Tuple[float, float]:
    """Resolve regime-aware ``(tau_lo, tau_hi)`` bounds [s] for one ``(h, v_rel)`` cell."""
    tau_base = [float(x) for x in ranges.get("tau_exact", [0.1, 3.0])]
    lo, hi = tau_base[0], tau_base[1]

    if (h_target >= 0.15 or v_rel_target >= 0.0) and ranges.get("tau_exact_safe_max") is not None:
        hi = float(ranges["tau_exact_safe_max"])
    elif (h_target <= 0.03 and v_rel_target < 0.0) and ranges.get("tau_exact_close_max") is not None:
        hi = float(ranges["tau_exact_close_max"])

    if lo <= 0.0 or hi <= lo:
        raise ValueError(
            f"Invalid tau_exact bounds ({lo}, {hi}) for cell (h={h_target}, v_rel={v_rel_target})."
        )
    return lo, hi


def make_slice_objective(
    h_target: float,
    v_rel_target: float,
    opt_cfg: Dict[str, Any],
):
    """Build an Optuna objective closure for one ``(h_target, v_rel_target)`` grid cell.

    Configuration Layering
    ----------------------
    Base defaults from ``controller_defaults.yaml`` are merged with the ``controller``
    block of ``optimization_gpr.yaml`` (defaulting ``use_soft_tube=False``).

    Decision Variables & Tube Scaling
    ---------------------------------
    Positive QP parameters are sampled in log-space relative to the canonical gauge
    weight ``episode.lambda_scaling`` (default ``1.0``), unless ``lambda_scaling`` is
    explicitly enabled in ``ranges``. By default (when ``tau_exact`` is configured, or
    when neither ``lambda_pos`` nor ``lambda_acc`` is specified), ``(lambda_vel,
    tau_exact, acc_ratio, gamma)`` are sampled and ``(lambda_pos, lambda_acc)`` are
    derived analytically so every trial is strictly overdamped (``zeta = 1.0``) with
    exact closed-loop settling time ``tau_exact`` at rest; legacy YAMLs specifying
    ``lambda_pos`` / ``lambda_acc`` without ``tau_exact`` remain supported. Under hard
    tube (``use_soft_tube=False``), ``delta_deg`` is typically fixed via
    ``episode.delta_deg`` (unless explicitly enabled in ``ranges``) and scaled along
    the UR10e chain as ``[1, 1, 2, 2, 4, 4]`` from shoulder to wrist.
    """
    ep_cfg = opt_cfg.get("episode", {})
    Tc = float(ep_cfg.get("Tc", 0.002))
    duration = float(ep_cfg.get("duration", 0.50))
    alpha_cart = float(ep_cfg.get("alpha_cart_error", 2.0))
    scenarios = ep_cfg.get("scenarios", DEFAULT_SCENARIOS)
    timeout = float(opt_cfg.get("study", {}).get("timeout", 300.0))

    ranges = opt_cfg.get("ranges", {})
    ctrl_overrides = opt_cfg.get("controller", {})
    use_tau_param = ("tau_exact" in ranges) or ("lambda_pos" not in ranges and "lambda_acc" not in ranges)

    try:
        base_defaults = load_yaml("controller_defaults.yaml")
    except Exception:
        base_defaults = {}

    merged_ctrl = {"use_soft_tube": False, **base_defaults, **ctrl_overrides}
    fixed_delta_deg = float(ep_cfg.get("delta_deg", merged_ctrl.get("delta_deg", 4.5)))
    fixed_lambda_scaling = float(ep_cfg.get("lambda_scaling", 1.0))

    def objective(trial: optuna.Trial) -> Tuple[float, float, float, float]:
        cfg = ControllerConfig()
        populate_controller_config(cfg, merged_ctrl)
        cfg.Tc = Tc

        v_r = [float(x) for x in ranges.get("lambda_vel", [2.0e-5, 25.0])]
        g_r = [float(x) for x in ranges.get("gamma", [0.5, 15.0])]

        cfg.lambda_vel = trial.suggest_float("lambda_vel", v_r[0], v_r[1], log=True)
        if use_tau_param:
            tau_lo, tau_hi = _resolve_tau_exact_range(h_target, v_rel_target, ranges)
            tau_target = trial.suggest_float("tau_exact", tau_lo, tau_hi, log=True)
            acc_ratio_range = [float(x) for x in ranges.get("acc_ratio", [1.0e-6, 0.95])]
            acc_ratio_hi = min(0.99, acc_ratio_range[1])
            acc_ratio_lo = (
                min(acc_ratio_hi * 0.1, acc_ratio_range[0])
                if acc_ratio_range[0] >= acc_ratio_hi
                else acc_ratio_range[0]
            )
            acc_ratio = trial.suggest_float("acc_ratio", acc_ratio_lo, acc_ratio_hi, log=True)
            c_max_acc = max_overdamped_lambda_acc(tau_target, cfg.lambda_vel, Tc)
            cfg.lambda_acc = float(acc_ratio * c_max_acc)
            cfg.lambda_pos = lambda_pos_from_tau_exact(tau_target, cfg.lambda_vel, cfg.lambda_acc, Tc)
        else:
            p_r = [float(x) for x in ranges.get("lambda_pos", [1.0, 20000.0])]
            a_r = [float(x) for x in ranges.get("lambda_acc", [1.0e-9, 1.0e-4])]
            cfg.lambda_pos = trial.suggest_float("lambda_pos", p_r[0], p_r[1], log=True)
            cfg.lambda_acc = trial.suggest_float("lambda_acc", a_r[0], a_r[1], log=True)

        if "lambda_scaling" in ranges:
            s_r = [float(x) for x in ranges["lambda_scaling"]]
            cfg.lambda_scaling = trial.suggest_float("lambda_scaling", s_r[0], s_r[1], log=True)
        else:
            cfg.lambda_scaling = fixed_lambda_scaling
        cfg.gamma = trial.suggest_float("gamma", g_r[0], g_r[1], log=True)

        if cfg.use_soft_tube and "lambda_tube" in ranges:
            t_r = [float(x) for x in ranges.get("lambda_tube", [1.0e3, 1.0e7])]
            cfg.lambda_tube = trial.suggest_float("lambda_tube", t_r[0], t_r[1], log=True)

        if "delta_deg" in ranges:
            d_r = [float(x) for x in ranges["delta_deg"]]
            delta_deg = trial.suggest_float("delta_deg", d_r[0], d_r[1], log=False)
        else:
            delta_deg = fixed_delta_deg

        # Scale joint-space tube half-widths distally along the 6-DOF arm: [1, 1, 2, 2, 4, 4] * delta_deg
        cfg.delta_q_max[0:2] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg)
        cfg.delta_q_max[2:4] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 2.0
        cfg.delta_q_max[4:6] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 4.0

        # Store canonical weights and exact closed-loop settling metadata before simulation
        # so downstream tools (build_gpr_dataset.py) always have them even if a trial fails.
        tau_exact_s, is_osc, damping_zeta = compute_closed_loop_settling(
            cfg.lambda_pos, cfg.lambda_vel, cfg.lambda_acc, Tc
        )
        trial.set_user_attr("lambda_pos", float(cfg.lambda_pos))
        trial.set_user_attr("lambda_vel", float(cfg.lambda_vel))
        trial.set_user_attr("lambda_acc", float(cfg.lambda_acc))
        trial.set_user_attr("lambda_scaling", float(cfg.lambda_scaling))
        trial.set_user_attr("delta_deg", float(delta_deg))
        trial.set_user_attr("tau_exact_s", float(tau_exact_s))
        trial.set_user_attr("is_oscillatory", bool(is_osc))
        trial.set_user_attr("damping_zeta", float(damping_zeta))

        # Execute in an isolated child process with hard timeout so stalled or crashing
        # trials return worst-case sentinel penalties instead of aborting the study.
        try:
            res = run_episode_with_timeout(
                run_multi_scenario_slice,
                cfg=cfg,
                h_target=h_target,
                v_rel_target=v_rel_target,
                scenarios=scenarios,
                duration=duration,
                alpha_cart_error=alpha_cart,
                timeout=timeout,
            )
        except (TimeoutError, Exception):
            return -10.0, -10.0, 1e4, 1000.0

        # Persist detailed diagnostics as Optuna user_attrs for downstream dataset filtering
        trial.set_user_attr("unfeasible_count", int(res["unfeasible_count"]))
        trial.set_user_attr("recovering_count", int(res["recovering_count"]))
        trial.set_user_attr("h_target", float(h_target))
        trial.set_user_attr("v_rel_target", float(v_rel_target))
        trial.set_user_attr("n_scenarios", int(res["n_scenarios"]))
        trial.set_user_attr("h_initial", float(res["h_initial"]))
        trial.set_user_attr("v_rel_initial", float(res["v_rel_initial"]))
        trial.set_user_attr("h_initial_err_max", float(res["h_initial_err_max"]))
        trial.set_user_attr("v_rel_initial_err_max", float(res["v_rel_initial_err_max"]))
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


def main(config_file: str = "optimization_gpr.yaml", argv: Optional[List[str]] = None) -> None:
    """Entry point: iterate over the 2D ``(h, v_rel)`` grid and populate Optuna studies.

    CLI Options
    -----------
    - ``--config``    : YAML configuration file (default: ``optimization_gpr.yaml``).
    - ``--max_points``: Optional cap on grid cells for quick smoke testing.
    - ``--sqlite``    : Force local SQLite storage instead of the PostgreSQL URL.

    Study Naming & Resumability
    ---------------------------
    Each grid cell gets a deterministic study name encoding its coordinates
    (e.g. ``gpr_slice_vrel_h_m0.040_vrel_m0.50``), which ``build_gpr_dataset.py``
    parses back into ``(h_target, v_rel_target)``. Because ``load_if_exists=True``
    is enabled and ``needed_trials = max(0, n_trials - completed_count)``,
    interrupted grid runs can be safely resumed from where they stopped.
    """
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

    h_values = [float(x) for x in grid_cfg.get("h_values", [-0.04, 0.0, 0.06, 0.15, 0.32, 0.65])]
    v_rel_raw = grid_cfg.get("v_rel_values", grid_cfg.get("v_values", [-1.5, -0.8, -0.3, 0.1]))
    v_rel_values = [float(x) for x in v_rel_raw]

    scenarios = ep_cfg.get("scenarios", DEFAULT_SCENARIOS)
    duration = float(ep_cfg.get("duration", 0.50))

    all_grid_points = list(itertools.product(h_values, v_rel_values))
    if args.max_points is not None:
        all_grid_points = all_grid_points[: args.max_points]

    delta_mode = (
        "optimized"
        if "delta_deg" in ranges
        else f"fixed={float(ep_cfg.get('delta_deg', merged_ctrl.get('delta_deg', 4.5)))} deg"
    )
    scaling_mode = (
        "optimized"
        if "lambda_scaling" in ranges
        else f"fixed={float(ep_cfg.get('lambda_scaling', 1.0))}"
    )
    use_tau_param = ("tau_exact" in ranges) or ("lambda_pos" not in ranges and "lambda_acc" not in ranges)
    if use_tau_param:
        tau_base = [float(x) for x in ranges.get("tau_exact", [0.1, 3.0])]
        tau_safe = ranges.get("tau_exact_safe_max")
        tau_close = ranges.get("tau_exact_close_max")
        param_mode = (
            f"tau_exact+acc_ratio (base={tau_base}, safe_max={tau_safe}, close_max={tau_close})"
        )
    else:
        param_mode = "legacy(lambda_pos, lambda_acc)"
    print(f"=== Starting GPR Grid Optimization across {len(all_grid_points)} Regimes ===")
    print(
        f"Controller: soft_tube={cfg_preview.use_soft_tube}, beta={cfg_preview.beta}, "
        f"sigma=({cfg_preview.sigma_p}, {cfg_preview.sigma_v}, {cfg_preview.sigma_a}), "
        f"use_capsules={cfg_preview.use_capsules}, links={cfg_preview.robot_links}, "
        f"delta_deg={delta_mode}, lambda_scaling={scaling_mode}"
    )
    print(f"Parameterization: {param_mode}")
    print(f"Ensemble: duration={duration:.2f}s x {len(scenarios)} scenarios")
    print(f"h values ({len(h_values)}): {h_values}")
    print(f"v_rel values ({len(v_rel_values)}): {v_rel_values}")

    # Storage setup: prefer PostgreSQL RDBStorage when configured, with optional SQLite fallback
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

    prefix = study_cfg.get("name_prefix", "gpr_slice_vrel")
    n_trials = int(study_cfg.get("n_trials", 35))
    n_jobs = int(study_cfg.get("n_jobs", 1))

    for idx, (h_t, v_rel_t) in enumerate(all_grid_points):
        # Encode sign explicitly ('p'/'m') so study names stay valid SQL/Optuna identifiers
        study_name = f"{prefix}_h_{h_t:+.3f}_vrel_{v_rel_t:+.2f}".replace("+", "p").replace("-", "m")
        print(
            f"\n[{idx + 1}/{len(all_grid_points)}] Launching study '{study_name}' "
            f"(h={h_t:.3f}, v_rel={v_rel_t:.2f})"
        )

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
                make_slice_objective(h_target=h_t, v_rel_target=v_rel_t, opt_cfg=opt_cfg),
                n_trials=needed_trials,
                n_jobs=n_jobs,
            )
            print(f"Completed {needed_trials} new trials (total {len(study.trials)}) for '{study_name}'.")
        else:
            print(f"Study '{study_name}' already has {completed_count} completed trials. Skipping.")

    print("\n=== All Grid Optimization Studies Completed Successfully! ===")


if __name__ == "__main__":
    main()
