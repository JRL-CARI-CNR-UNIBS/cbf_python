"""
Main experiment runner for the Sharework HRI Safety & Performance Validation Program.

Supports:
  - exp1_blind_replay     : Offline replay via FakeCommandBridge (optimal or nominal)
  - exp2a_disjoint        : Live disjoint nominal baseline (P1<->P2 vs P5<->P6)
  - exp2b_crossing        : Live lateral sweep x reach-in crossing
  - exp2c_intrusion       : Live shared-target intrusion (P_h == P_r)
  - exp2d_redirection     : Live sudden mid-reach human redirection
  - exp3_stratified_live  : Live continuous 6-station stratified asynchronous collaboration
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import functools
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import rclpy
from sharework import loadSharework
import yaml

from cbf_python.bridges.fake_bridge import FakeCommandBridge
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.controllers.base_optimal_controller import BCFOptimalController, ControllerConfig
from cbf_python.utils.config_loader import (
    load_yaml,
    populate_controller_config,
    populate_controller_from_params_config,
    resolve_path,
)
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS, bring_robot_home, compute_ee_pose
from cbf_python.utils.visualizer import VisualizationDaemon
from cbf_python.utils.waypoint_task_manager import WaypointTaskManager, load_stations


stop_event = threading.Event()


def _sigint_handler(bridge: Any, signum: int, frame: Any) -> None:
    print("\nInterrupt received! Flushing logs and shutting down safely...")
    stop_event.set()


def _is_world_frame_csv(csv_path: Path) -> bool:
    try:
        cols = pd.read_csv(csv_path, nrows=0).columns
        return "is_world_frame" in cols
    except Exception:
        return False


def _compute_true_clearance(
    q: np.ndarray,
    model: pin.Model,
    data: pin.Data,
    frame_ids: List[int],
    obs_pos: np.ndarray,
    c_margin: float,
) -> tuple[float, float]:
    """Compute true (d_min, h_min) between monitored robot frames and obstacles."""
    if obs_pos is None or obs_pos.size == 0:
        return 999.0, 999.0
    valid = np.all(np.isfinite(obs_pos), axis=1)
    if not np.any(valid):
        return 999.0, 999.0
    pts = obs_pos[valid]
    pin.framesForwardKinematics(model, data, q)
    d_min = math.inf
    for fid in frame_ids:
        fp = data.oMf[fid].translation
        d = float(np.min(np.linalg.norm(pts - fp[None, :], axis=1)))
        if d < d_min:
            d_min = d
    return d_min, d_min - c_margin


def main() -> None:
    exp_choices = [
        "exp1_blind_replay",
        "exp2a_disjoint",
        "exp2b_crossing",
        "exp2c_intrusion",
        "exp2d_redirection",
        "exp3_stratified_live",
    ]
    parser = argparse.ArgumentParser(description="Run Sharework HRI Validation Program experiments.")
    parser.add_argument("--exp", required=True, choices=exp_choices, help="Experiment ID to execute.")
    parser.add_argument(
        "--controller",
        default="optimal",
        choices=["optimal", "nominal"],
        help="Controller mode ('nominal' only allowed offline).",
    )
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--csv", default=None, help="Optional skeleton CSV override for FakeCommandBridge.")
    parser.add_argument("--world-frame", action="store_true", help="Treat --csv keypoints as world-frame directly.")
    parser.add_argument("--sim", action="store_true", help="Force FakeCommandBridge dry-run simulation.")
    parser.add_argument("--no-viz", action="store_true", help="Disable Meshcat 3D viewer.")
    parser.add_argument("--duration", type=float, default=None, help="Override experiment duration (seconds).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    args = parser.parse_args()

    prog_cfg = load_yaml(args.config)
    bridge_config = load_yaml("bridges.yaml")
    base_defaults = load_yaml("controller_defaults.yaml")
    stations = load_stations(prog_cfg)

    exp_cfg = dict(prog_cfg["experiments"][args.exp])
    tm_cfg = dict(prog_cfg.get("task_manager", {}))
    ctrl_over = dict(prog_cfg.get("controller", {}))
    log_cfg = dict(prog_cfg.get("logging", {}))

    use_bridge = bool(exp_cfg.get("use_bridge", False)) and (not args.sim)
    if args.controller == "nominal" and use_bridge:
        print("[SAFETY BLOCK] Refusing to run '--controller nominal' (CBF OFF) on real hardware! Use --sim or exp1_blind_replay.")
        sys.exit(2)

    duration = float(args.duration if args.duration is not None else exp_cfg.get("duration", 60.0))

    # 1. Load Sharework Robot Model
    mw = loadSharework(UR10E_JOINTS)
    model = mw.model
    data = model.createData()

    # 2. Configure BCFOptimalController
    cfg = ControllerConfig()
    populate_controller_config(cfg, base_defaults)
    populate_controller_config(cfg, ctrl_over)
    csv_meta = populate_controller_from_params_config(cfg, ctrl_over, verbose=True)

    delta_deg = float(
        csv_meta.get("delta_deg")
        if (csv_meta and csv_meta.get("delta_deg") is not None)
        else ctrl_over.get("delta_deg", base_defaults.get("delta_deg", 4.5))
    )
    cfg.delta_q_max[0:2] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg)
    cfg.delta_q_max[2:4] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg) * 2.0
    cfg.delta_q_max[4:6] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg) * 4.0

    use_cbf = args.controller == "optimal"
    ctrl = BCFOptimalController(model_wrapper=mw, cfg=cfg, useCbf=use_cbf, keypoint_to_log=-1)

    dq_scale = float(ctrl_over.get("dq_scale", 0.25))
    ddq_scale = float(ctrl_over.get("ddq_scale", 0.125))
    task_mgr = WaypointTaskManager(
        experiment_name=args.exp,
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=cfg.Dq_max * dq_scale,
        ddq_max=cfg.DDq_max * ddq_scale,
        seed_override=args.seed,
    )

    # 3. Setup Bridge (Real Hardware vs Offline FakeCommandBridge)
    target_name = bridge_config.get("joint_bridge", {}).get("target_name", "ur10e_wrist_3_joint")
    tool_frame_id = model.getFrameId(target_name)
    bridge: Any = None
    ros_inited_here = False

    if use_bridge:
        threshold = float(bridge_config.get("joint_bridge", {}).get("threshold", 1.1))
        bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=threshold)
        first_pos = bridge.wait_for_first_state(target_name, timeout=5.0)
        signal.signal(signal.SIGINT, functools.partial(_sigint_handler, bridge))
        if math.isnan(first_pos):
            print("[ERROR] Timeout waiting for /joint_states.")
            bridge.shutdown()
            sys.exit(1)
        q_start = bridge.getPositions()
        bridge.switch_to_forward_position_controller_service()
    else:
        fake_cfg = bridge_config.get("fake_bridge", {})
        csv_rel = args.csv or exp_cfg.get("csv_path", fake_cfg.get("csv_path", "skeleton_vectors/skeleton_vectors_23.csv"))
        csv_file = resolve_path(csv_rel)

        if args.world_frame or _is_world_frame_csv(csv_file):
            T_wc = pin.SE3.Identity()
            print(f"Using world-frame skeleton CSV directly: {csv_file}")
        else:
            cam_cfg = fake_cfg.get("camera_pose", {})
            quat = pin.Quaternion(*cam_cfg.get("quaternion", [0.83, 0.185, 0.513, 0.12]))
            quat.normalize()
            trans = np.array(cam_cfg.get("type_0_translation", [-0.094, -0.93, 2.309]))
            T_wc = pin.SE3(quat.toRotationMatrix(), trans)
            print(f"Using camera-frame skeleton CSV with T_wc: {csv_file}")

        bridge = FakeCommandBridge(
            UR10E_JOINTS,
            csv_path=str(csv_file),
            Tworld_to_cam=T_wc,
            slowdown_factor=float(fake_cfg.get("slowdown_factor", 1.0)),
            t0=0.0,
        )
        if not rclpy.ok():
            rclpy.init()
            ros_inited_here = True
        q_start = HOME.copy()
        signal.signal(signal.SIGINT, functools.partial(_sigint_handler, bridge))

    # 4. Prepare Output Directory & Loggers
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "live" if use_bridge else "sim"
    out_root = resolve_path(log_cfg.get("output_root", "results/hri_validation_program"))
    run_dir = out_root / f"{args.exp}_{args.controller}_{mode_tag}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = run_dir / "raw_500hz.csv"
    ep_csv_path = run_dir / "episodes_summary.csv"
    meta_yaml_path = run_dir / "run_metadata.yaml"

    with open(meta_yaml_path, "w", encoding="utf-8") as mf:
        yaml.safe_dump(
            {
                "experiment": args.exp,
                "controller": args.controller,
                "use_cbf": use_cbf,
                "use_bridge": use_bridge,
                "duration_s": duration,
                "seed": args.seed if args.seed is not None else exp_cfg.get("seed", 2026),
                "timestamp": stamp,
                "config_file": args.config,
            },
            mf,
            sort_keys=False,
        )

    # 5. Optional Meshcat Visualizer
    viz_daemon: Optional[VisualizationDaemon] = None
    if not args.no_viz:
        viz = MeshcatVisualizer(mw.model, mw.collision_model, mw.visual_model)
        viz.initViewer(open=True)
        viz.loadViewerModel()
        viz_daemon = VisualizationDaemon(viz=viz, refresh_hz=60.0)

    # 6. Move Robot Safely to HOME
    bring_robot_home(cfg, q_start, HOME, bridge, ctrl)
    ctrl.reset_state(HOME)
    q = HOME.copy()

    planner, _, init_cue = task_mgr.initialize_first_segment(q)
    ctrl.trajectory_time = 0.0
    ctrl.Dtrajectory_time = 1.0

    min_z_guard = float(tm_cfg.get("min_z_guardrail_m", 1.15))
    max_y_guard = float(tm_cfg.get("max_abs_y_guardrail_m", 0.90))
    c_eff_margin = float((cfg.C_0 if cfg.C_0 is not None else cfg.C) + cfg.delta_H)

    print(f"\n=== Running {args.exp} | controller={args.controller} | bridge={use_bridge} | duration={duration:.1f}s ===")
    print(f"Logs -> {run_dir}")
    print(init_cue)

    t = 0.0
    guardrail_warned = False
    raw_file = open(raw_csv_path, "w", newline="", encoding="utf-8")
    raw_writer = csv.writer(raw_file)
    raw_writer.writerow(
        [
            "t_s",
            "episode_id",
            "P_r_goal",
            "P_h_goal",
            "h_min_m",
            "d_min_m",
            "scaling",
            "eps_norm_rad",
            "ee_x",
            "ee_y",
            "ee_z",
            "unfeasible",
            "solve_ms",
        ]
    )

    try:
        while t < duration and not stop_event.is_set():
            loop_start = time.perf_counter()

            obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=t)
            nom_q, nom_dq, nom_ddq = planner.getMotionLaw(ctrl.trajectory_time)

            if args.controller == "nominal":
                # Pure nominal baseline: disable both CBF constraints and proximity scaling
                ctrl.set_ref_scaling(1.0)
                empty = np.zeros((0, 3), dtype=float)
                out = ctrl.step(
                    obs_pos=empty,
                    obs_vel=empty,
                    obs_acc=empty,
                    nominal_q=nom_q,
                    nominal_Dq=nom_dq,
                    nominal_DDq=nom_ddq,
                )
                d_true, h_true = _compute_true_clearance(
                    out["q"], model, data, ctrl.frames_ids, obs_pos, c_eff_margin
                )
            else:
                out = ctrl.step(
                    obs_pos=obs_pos,
                    obs_vel=obs_vel,
                    obs_acc=obs_acc,
                    nominal_q=nom_q,
                    nominal_Dq=nom_dq,
                    nominal_DDq=nom_ddq,
                )
                d_true = float(out["d_min"])
                h_true = float(out["h_min"])

            q = out["q"]
            bridge.sendCommand(q)
            ee_pos = out["end_effector_pos"]
            solve_ms = (time.perf_counter() - loop_start) * 1000.0

            # Guardrail monitoring for static workbench/column envelope
            if (ee_pos[2] < min_z_guard or abs(ee_pos[1]) > max_y_guard) and not guardrail_warned:
                guardrail_warned = True
                print(
                    f"[GUARDRAIL WARNING t={t:.2f}s] tool0 near cell envelope: "
                    f"z={ee_pos[2]:.3f}m (min {min_z_guard:.2f}m), y={ee_pos[1]:+.3f}m (max |y| {max_y_guard:.2f}m)"
                )

            raw_writer.writerow(
                [
                    round(t, 4),
                    task_mgr.episode_id + 1,
                    task_mgr.r_goal,
                    task_mgr.h_goal,
                    round(h_true, 5),
                    round(d_true, 5),
                    round(out["Dtrajectory_time"], 4),
                    round(float(np.linalg.norm(out["slack"])), 6),
                    round(float(ee_pos[0]), 4),
                    round(float(ee_pos[1]), 4),
                    round(float(ee_pos[2]), 4),
                    out.get("unfeasible", "FEASIBLE"),
                    round(solve_ms, 3),
                ]
            )

            switched, human_cue, ep_row = task_mgr.step_update(
                dt=cfg.Tc,
                q=q,
                dq=out["dq"],
                ee_pos=ee_pos,
                obs_pos=obs_pos,
                trajectory_time=float(out["trajectory_time"]),
                scaling=float(out["Dtrajectory_time"]),
                h_min_step=h_true,
                slack=out["slack"],
                unfeasible_status=str(out.get("unfeasible", "FEASIBLE")),
            )

            if human_cue:
                print(human_cue)

            if switched:
                planner = task_mgr.planner
                # Bumpless transition at rest: reset segment clock (nom_dq(0)==0 so Dtrajectory_time=1.0 is smooth)
                ctrl.trajectory_time = 0.0
                ctrl.Dtrajectory_time = 1.0
                ctrl.DDtrajectory_time = 0.0
                print(
                    f"[Episode {ep_row['episode_id']:02d} | {ep_row['outcome']}] "
                    f"{ep_row['P_r_start']}->{ep_row['P_r_goal']} (H={ep_row['P_h_goal']}, {ep_row['scenario_class']}) | "
                    f"ratio={ep_row['time_ratio']:.2f} | h_min={ep_row['h_min_m']:+.3f}m | max_eps={ep_row['max_eps_rad']:.4f}"
                )

            if viz_daemon:
                hud = (
                    f"Exp: {args.exp} ({args.controller})\n"
                    f"H target: {task_mgr.h_goal} | R: {task_mgr.r_start}->{task_mgr.r_goal}\n"
                    f"h_min: {h_true:+.3f} m | scale: {out['Dtrajectory_time']:.2f}"
                )
                viz_daemon.push_state(
                    q=q,
                    Tgoal=out["Tbt_nominal"],
                    obstacles=[p for p in obs_pos],
                    obstacle_velocities=[v for v in obs_vel],
                    viz_string=hud,
                )

            t += cfg.Tc
            rest = cfg.Tc - (time.perf_counter() - loop_start)
            if rest > 0:
                time.sleep(rest)
    finally:
        raw_file.close()
        task_mgr.flush_partial_episode()
        task_mgr.save_episodes_csv(ep_csv_path)
        if bridge is not None:
            bridge.shutdown()
        if ros_inited_here and rclpy.ok():
            rclpy.shutdown()

    print(f"\n=== Finished {args.exp} ===")
    print(f"Episodes recorded: {len(task_mgr.episodes)}")
    print(f"Summary CSV      : {ep_csv_path}")
    print(f"Raw 500 Hz CSV   : {raw_csv_path}")


if __name__ == "__main__":
    main()
