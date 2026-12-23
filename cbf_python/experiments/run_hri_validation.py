"""
Main Experiment Runner for the Sharework HRI Validation Program
================================================================

What this script does
---------------------
Executes all six experiments of the Sharework Human-Robot Interaction (HRI)
safety and performance validation suite using `BCFOptimalController` at 500 Hz,
in either offline simulation (`FakeCommandBridge`) or live hardware
(`JointStateCommandBridge`), while publishing telemetry to the standalone
`hri_logger_node`.

Supported experiments (`--exp`):
  - `exp1_blind_replay`    : Offline replay of recorded non-yielding human CSVs.
  - `exp2a_disjoint`       : Live disjoint baseline (robot P1<->P2, human P5<->P6).
  - `exp2b_crossing`       : Live lateral sweep x center reach-in crossing.
  - `exp2c_intrusion`      : Live shared-target intrusion (P_h == P_r = P3).
  - `exp2d_redirection`    : Live sudden mid-sweep human redirection (P6 -> P3).
  - `exp3_stratified_live` : Live continuous 6-station asynchronous collaboration.

How it works
------------
1. Loads `config/hri_validation_program.yaml` and `bridges.yaml`, then instantiates
   `BCFOptimalController` (with capsule CBFs and Optuna-tuned weights from
   `params_csv/best_trials_capsule_no_tube.csv` by default, overridable via
   `--params-file`, `--rank`, or `--trial-number`).
2. Blocks `--controller nominal` (CBF OFF) whenever `use_bridge=True` as a hard
   safety interlock against running unfiltered trajectories on hardware.
3. Connects either `JointStateCommandBridge` (live ROS 2 UR10e + ZED/RealSense)
   or `FakeCommandBridge` (auto-detecting `is_world_frame` CSVs vs. camera-frame
   CSVs needing `T_wc`), then safely homes the robot to `HOME`.
4. Supports three `--controller` modes:
   - `optimal`: Full `BCFOptimalController` with CBF-QP constraints (`useCbf=True`).
   - `ssm`: Standard ISO/TS 15066 Speed & Separation Monitoring velocity scaling
     without CBF constraints (`useCbf=False` with real `obs_pos` fed into
     `compute_velocity_scaling_for_human_proximity()`). Allowed both offline and live.
   - `nominal`: Unfiltered baseline (`useCbf=False`, empty obstacles, offline only).
5. Runs the 500 Hz control loop:
   - Evaluates the active `SegmentedJointTrap` nominal law and solves the CBF-QP.
   - Sends `out["q"]` to the robot/sim bridge and checks static cell envelope
     guardrails (`z >= 1.15 m`, `|y| <= 0.90 m`).
   - Publishes step telemetry via `HriTopicPublisher` (`joint_target`,
     `joint_command`, `cbf_output`, `human_pos_keypoints`, `controller_status`,
     plus simulated `/joint_states` when offline).
   - Updates `WaypointTaskManager` for human dwell arrival, robot settlement,
     shared-goal/deadlock detection, and bumpless segment switching.
5. On completion or Ctrl+C, flushes any partial episode and sends `test_start=False`
   so `hri_logger_node` cleanly closes all CSVs.

How to use it
-------------
Start `hri_logger_node` in Terminal 1, then run experiments in Terminal 2:

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    # Offline blind-human replay (Experiment 1: Optimal CBF vs SSM vs Nominal)
    python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller optimal
    python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller ssm
    python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller nominal

    # Offline dry-run of any live experiment (--sim)
    python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --sim --duration 30

    # Live Sharework cell execution (Experiments 2A-2D & 3: optimal or ssm)
    python -m cbf_python.experiments.run_hri_validation --exp exp2a_disjoint
    python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller ssm --duration 240 --seed 2026
"""

from __future__ import annotations

import argparse
from datetime import datetime
import functools
import math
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

from cbf_python.bridges.fake_bridge import FakeCommandBridge
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.controllers.base_optimal_controller import BCFOptimalController, ControllerConfig
from cbf_python.utils.config_loader import (
    load_yaml,
    populate_controller_config,
    populate_controller_from_params_config,
    resolve_path,
)
from cbf_python.utils.hri_data_logger import STATUS_ENCODING, HriTopicPublisher
from cbf_python.utils.operator_display import OperatorCueDisplay
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS, bring_robot_home, compute_ee_pose
from cbf_python.utils.visualizer import VisualizationDaemon
from cbf_python.utils.waypoint_task_manager import WaypointTaskManager, load_stations


stop_event = threading.Event()


def _sigint_handler(bridge: Any, signum: int, frame: Any) -> None:
    """Signal the 500 Hz loop to stop cleanly on Ctrl+C."""
    print("\nInterrupt received! Flushing logs and shutting down safely...")
    stop_event.set()


def _is_world_frame_csv(csv_path: Path) -> bool:
    """Return True if the CSV was recorded in Sharework world frame (by record_blind_human.py)."""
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
    """Compute true (d_min, h_min) externally when running unfiltered --controller nominal."""
    # Because nominal mode calls ctrl.step() with empty obstacles, we must evaluate
    # actual robot-to-human separation separately for fair safety comparison.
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
    # --- 0. Parse CLI arguments ---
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
        choices=["optimal", "ssm", "nominal"],
        help="Controller mode: 'optimal' (CBF-QP), 'ssm' (ISO/TS 15066 velocity scaling only), or 'nominal' (unfiltered, offline only).",
    )
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--csv", default=None, help="Optional skeleton CSV override for FakeCommandBridge.")
    parser.add_argument("--world-frame", action="store_true", help="Treat --csv keypoints as world-frame directly.")
    parser.add_argument("--sim", action="store_true", help="Force FakeCommandBridge dry-run simulation.")
    parser.add_argument("--no-viz", action="store_true", help="Disable Meshcat 3D viewer.")
    parser.add_argument("--duration", type=float, default=None, help="Override experiment duration (seconds).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--params-file",
        default=None,
        help="Override controller.params_filename CSV path (e.g. params_csv/best_trials_capsule_no_tube.csv).",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Override controller.rank (1-indexed row in params CSV).",
    )
    parser.add_argument(
        "--trial-number",
        type=int,
        default=None,
        help="Override controller.trial_number (selects by Optuna trial number instead of rank).",
    )
    parser.add_argument(
        "--no-ros-logs",
        action="store_true",
        help="Disable publishing telemetry topics for hri_logger_node.",
    )
    parser.add_argument(
        "--no-operator-display",
        action="store_true",
        help="Disable the fullscreen operator cue monitor.",
    )
    parser.add_argument(
        "--windowed-display",
        action="store_true",
        help="Show the operator cue monitor in a standard window instead of fullscreen.",
    )
    args = parser.parse_args()

    # Load experiment program and bridge extrinsics
    prog_cfg = load_yaml(args.config)
    bridge_config = load_yaml("bridges.yaml")
    stations = load_stations(prog_cfg)

    exp_cfg = dict(prog_cfg["experiments"][args.exp])
    tm_cfg = dict(prog_cfg.get("task_manager", {}))
    ctrl_cfg = dict(prog_cfg.get("controller", {}))
    log_cfg = dict(prog_cfg.get("logging", {}))

    # Apply optional CLI overrides for parameter CSV file, rank, or trial number
    if args.params_file is not None:
        ctrl_cfg["params_filename"] = args.params_file
        ctrl_cfg["load_from_csv"] = True
    if args.trial_number is not None:
        ctrl_cfg["trial_number"] = args.trial_number
        ctrl_cfg.pop("rank", None)
    elif args.rank is not None:
        ctrl_cfg["rank"] = args.rank
        ctrl_cfg.pop("trial_number", None)

    # Hard safety interlock: never allow CBF-OFF (--controller nominal) on physical hardware
    use_bridge = bool(exp_cfg.get("use_bridge", False)) and (not args.sim)
    if args.controller == "nominal" and use_bridge:
        print("[SAFETY BLOCK] Refusing to run '--controller nominal' (CBF OFF) on real hardware! Use --sim or exp1_blind_replay.")
        sys.exit(2)

    duration = float(args.duration if args.duration is not None else exp_cfg.get("duration", 60.0))

    # --- 1. Load Sharework Robot Model (UR10e + cell geometry) ---
    mw = loadSharework(UR10E_JOINTS)
    model = mw.model
    data = model.createData()

    # --- 2. Configure BCFOptimalController (common YAML section -> best Optuna CSV) ---
    cfg = ControllerConfig()
    populate_controller_config(cfg, ctrl_cfg)
    csv_meta = populate_controller_from_params_config(cfg, ctrl_cfg, verbose=True)

    delta_deg = float(
        csv_meta.get("delta_deg")
        if (csv_meta and csv_meta.get("delta_deg") is not None)
        else ctrl_cfg.get("delta_deg", 4.5)
    )
    # Per-joint soft tube half-widths: tighter on shoulder joints, wider on wrist joints
    cfg.delta_q_max[0:2] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg)
    cfg.delta_q_max[2:4] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg) * 2.0
    cfg.delta_q_max[4:6] = np.deg2rad(np.array([1.0, 1.0]) * delta_deg) * 4.0

    use_cbf = args.controller == "optimal"
    ctrl = BCFOptimalController(model_wrapper=mw, cfg=cfg, useCbf=use_cbf, keypoint_to_log=-1)

    # Create task manager handling station scheduling, arrival detection, and episode KPIs
    dq_scale = float(ctrl_cfg.get("dq_scale", 0.25))
    ddq_scale = float(ctrl_cfg.get("ddq_scale", 0.125))
    task_mgr = WaypointTaskManager(
        experiment_name=args.exp,
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=cfg.Dq_max * dq_scale,
        ddq_max=cfg.DDq_max * ddq_scale,
        seed_override=args.seed,
    )

    # --- 3. Setup Bridge (Real ROS 2 Hardware vs Offline FakeCommandBridge) ---
    target_name = bridge_config.get("joint_bridge", {}).get("target_name", "ur10e_wrist_3_joint")
    tool_frame_id = model.getFrameId(target_name)
    bridge: Any = None
    ros_inited_here = False

    if use_bridge:
        # Connect to UR10e /joint_states, ZED/RealSense skeleton topics, and forward controller
        threshold = float(bridge_config.get("joint_bridge", {}).get("threshold", 1.1))
        bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=threshold)
        first_pos = bridge.wait_for_first_state(target_name, timeout=5.0)
        signal.signal(signal.SIGINT, functools.partial(_sigint_handler, bridge))
        if math.isnan(first_pos):
            print("[ERROR] Timeout waiting for /joint_states.")
            bridge.shutdown()
            sys.exit(1)
        q_start = bridge.getPositions()
        try:
            bridge.switch_to_forward_position_controller_service()
        except Exception:
            bridge.shutdown()
            if rclpy.ok():
                rclpy.shutdown()
            raise
    else:
        # Offline simulation: replay recorded human skeleton CSV via FakeCommandBridge
        fake_cfg = bridge_config.get("fake_bridge", {})
        csv_rel = args.csv or exp_cfg.get("csv_path", fake_cfg.get("csv_path", "skeleton_vectors/skeleton_vectors_23.csv"))
        csv_file = resolve_path(csv_rel)

        # World-frame CSVs (from record_blind_human.py) use Identity; legacy camera CSVs apply T_wc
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

    # --- 4. Prepare Metadata & ROS Topic Publisher for Standalone hri_logger_node ---
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_human_keypoints = int(log_cfg.get("n_human_keypoints", 20))
    publish_ros_topics = (not args.no_ros_logs) and bool(log_cfg.get("publish_ros_topics", True))
    run_metadata = {
        "experiment": args.exp,
        "controller": args.controller,
        "use_cbf": use_cbf,
        "use_bridge": use_bridge,
        "duration_s": duration,
        "seed": args.seed if args.seed is not None else exp_cfg.get("seed", 2026),
        "timestamp": stamp,
        "config_file": args.config,
        "params_filename": csv_meta.get("source_file") if csv_meta else ctrl_cfg.get("params_filename"),
        "rank": csv_meta.get("rank") if csv_meta else ctrl_cfg.get("rank"),
        "trial_number": csv_meta.get("trial_number") if csv_meta else ctrl_cfg.get("trial_number"),
        "n_human_keypoints": n_human_keypoints,
        "publish_ros_topics": publish_ros_topics,
        "status_encoding": {k: int(v) for k, v in STATUS_ENCODING.items()},
    }

    # --- 5. Optional Meshcat 3D Viewer & Fullscreen Operator Cue Display ---
    viz_daemon: Optional[VisualizationDaemon] = None
    if not args.no_viz:
        viz = MeshcatVisualizer(mw.model, mw.collision_model, mw.visual_model)
        viz.initViewer(open=True)
        viz.loadViewerModel()
        viz_daemon = VisualizationDaemon(viz=viz, refresh_hz=60.0)
        viz_daemon.publish_stations(stations, target_box_half_extents=task_mgr.human_arr_tol_xyz)

    op_display = OperatorCueDisplay(
        station_names=sorted(stations.keys()),
        enabled=(not args.no_operator_display),
        fullscreen=(not args.windowed_display),
        initial_cue="NONE",
    )

    # --- 6. Move Robot Safely to HOME and Initialize First Segment ---
    bring_robot_home(cfg, q_start, HOME, bridge, ctrl)
    ctrl.reset_state(HOME)
    q = HOME.copy()

    planner, _, init_cue = task_mgr.initialize_first_segment(q)
    op_display.set_cue(task_mgr.current_display_cue())
    ctrl.trajectory_time = 0.0
    ctrl.Dtrajectory_time = 1.0

    min_z_guard = float(tm_cfg.get("min_z_guardrail_m", 1.15))
    max_x_guard = float(tm_cfg.get("max_x_guardrail_m", 0.45))
    max_y_guard = float(tm_cfg.get("max_abs_y_guardrail_m", 0.90))
    c_eff_margin = float((cfg.C_0 if cfg.C_0 is not None else cfg.C) + cfg.delta_H)

    print(f"\n=== Running {args.exp} | controller={args.controller} | bridge={use_bridge} | duration={duration:.1f}s ===")
    print(f"ROS telemetry publishing -> {'ON (hri_logger_node)' if publish_ros_topics else 'OFF (--no-ros-logs)'}")
    print(init_cue)

    t = 0.0
    guardrail_warned = False
    # In offline simulation, also publish simulated /joint_states; in live mode,
    # hri_logger_node records strictly the real robot's /joint_states topic.
    pub = HriTopicPublisher(
        joint_names=UR10E_JOINTS,
        n_human_keypoints=n_human_keypoints,
        publish_sim_joint_states=(not use_bridge),
        enabled=publish_ros_topics,
    )
    pub.start(run_metadata)

    # --- 7. Main 500 Hz Control Loop ---
    try:
        while t < duration and not stop_event.is_set():
            loop_start = time.perf_counter()

            # 7a. Read current human skeleton keypoints and nominal trajectory point
            obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=t)
            hand_pos = bridge.getKeypointPositions(task_mgr.human_arrival_kp_idx, elapsed=t)
            nom_q, nom_dq, nom_ddq = planner.getMotionLaw(ctrl.trajectory_time)

            # 7b. Solve CBF-QP (optimal), ISO/TS 15066 velocity scaling (ssm), or unfiltered nominal baseline
            if args.controller == "nominal":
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
            elif args.controller == "ssm":
                # Filter out non-finite keypoints so velocity_scaling never computes NaN distances
                if obs_pos is not None and obs_pos.size > 0:
                    valid_mask = np.all(np.isfinite(obs_pos), axis=1)
                    obs_p_ssm = obs_pos[valid_mask]
                    obs_v_ssm = obs_vel[valid_mask]
                    obs_a_ssm = obs_acc[valid_mask]
                else:
                    obs_p_ssm = np.zeros((0, 3), dtype=float)
                    obs_v_ssm = obs_p_ssm
                    obs_a_ssm = obs_p_ssm
                out = ctrl.step(
                    obs_pos=obs_p_ssm,
                    obs_vel=obs_v_ssm,
                    obs_acc=obs_a_ssm,
                    nominal_q=nom_q,
                    nominal_Dq=nom_dq,
                    nominal_DDq=nom_ddq,
                )
                d_true = float(out["d_min"])
                h_true = float(out["h_min"])
                if not math.isfinite(h_true) or abs(h_true) > 90.0:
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

            # 7c. Dispatch command to robot/sim bridge and time QP execution
            q = out["q"]
            bridge.sendCommand(q)
            ee_pos = out["end_effector_pos"]
            solve_ms = (time.perf_counter() - loop_start) * 1000.0

            # 7d. Warn once if tool0 approaches the static table/rail/column/operator envelope
            if (ee_pos[2] < min_z_guard or ee_pos[0] > max_x_guard or abs(ee_pos[1]) > max_y_guard) and not guardrail_warned:
                guardrail_warned = True
                print(
                    f"[GUARDRAIL WARNING t={t:.2f}s] tool0 near cell envelope: "
                    f"x={ee_pos[0]:.3f}m (max {max_x_guard:.2f}m), z={ee_pos[2]:.3f}m (min {min_z_guard:.2f}m), "
                    f"y={ee_pos[1]:+.3f}m (max |y| {max_y_guard:.2f}m)"
                )

            # 7e. Broadcast telemetry to standalone hri_logger_node (no local disk I/O)
            pub.publish_step(
                t=t,
                cmd_q=q,
                cmd_dq=out["dq"],
                cmd_ddq=out["ddq"],
                nom_q=nom_q,
                nom_dq=nom_dq,
                nom_ddq=nom_ddq,
                h_min=h_true,
                d_min=d_true,
                trajectory_error=float(out["trajectory_error"]),
                ee_pos=ee_pos,
                ee_vel=out["end_effector_vel"],
                vr_min=float(out.get("vr_min", 0.0)),
                vh_min=float(out.get("vh_min", 0.0)),
                scaling=float(out["Dtrajectory_time"]),
                obs_pos=obs_pos,
                status_str=str(out.get("unfeasible", "FEASIBLE")),
            )

            # 7f. Advance human cueing, robot target switching, and episode KPIs
            switched, human_cue, ep_row = task_mgr.step_update(
                dt=cfg.Tc,
                q=q,
                dq=out["dq"],
                ee_pos=ee_pos,
                obs_pos=obs_pos,
                human_hand_pos=hand_pos,
                trajectory_time=float(out["trajectory_time"]),
                scaling=float(out["Dtrajectory_time"]),
                h_min_step=h_true,
                slack=out["slack"],
                unfeasible_status=str(out.get("unfeasible", "FEASIBLE")),
            )

            if human_cue:
                print(human_cue)
            op_display.set_cue(task_mgr.current_display_cue())

            if switched:
                pub.publish_episode(ep_row)
                planner = task_mgr.planner
                if task_mgr.last_switch_was_continuous:
                    # Seamless rolling rebase: preserve exact fractional progress & active scaling
                    ctrl.trajectory_time = max(0.0, ctrl.trajectory_time - task_mgr.last_switch_time_shift)
                else:
                    # Replanned from actual robot q after SHARED_GOAL_YIELD / DEADLOCK at rest
                    ctrl.trajectory_time = 0.0
                    ctrl.Dtrajectory_time = 1.0
                    ctrl.DDtrajectory_time = 0.0
                    ctrl.check_delta = False
                    ctrl.delta_q_max = np.copy(cfg.delta_q_max)
                print(
                    f"[Episode {ep_row['episode_id']:02d} | {ep_row['outcome']}] "
                    f"{ep_row['P_r_start']}->{ep_row['P_r_goal']} (next={task_mgr.r_next}, H={ep_row['P_h_goal']}, {ep_row['scenario_class']}) | "
                    f"ratio={ep_row['time_ratio']:.2f} | h_min={ep_row['h_min_m']:+.3f}m | max_eps={ep_row['max_eps_rad']:.4f}"
                )

            # 7g. Update 3D Meshcat visualization (non-blocking 60 Hz background thread)
            if viz_daemon:
                hud = (
                    f"Exp: {args.exp} ({args.controller})\n"
                    f"H target: {task_mgr.h_goal} | R: {task_mgr.r_start}->{task_mgr.r_goal} (next: {task_mgr.r_next})\n"
                    f"h_min: {h_true:+.3f} m | scale: {out['Dtrajectory_time']:.2f}"
                )
                viz_daemon.push_state(
                    q=q,
                    Tgoal=out["Tbt_nominal"],
                    obstacles=[p for p in obs_pos],
                    obstacle_velocities=[v for v in obs_vel],
                    viz_string=hud,
                )

            # 7h. Advance simulation clock and sleep remainder of 2 ms cycle
            t += cfg.Tc
            rest = cfg.Tc - (time.perf_counter() - loop_start)
            if rest > 0:
                time.sleep(rest)
    finally:
        # Flush any in-progress episode before signaling test_start=False to hri_logger_node
        partial_row = task_mgr.flush_partial_episode()
        pub.publish_episode(partial_row)
        pub.close()
        op_display.close()
        if bridge is not None:
            bridge.shutdown()
        if ros_inited_here and rclpy.ok():
            rclpy.shutdown()

    print(f"\n=== Finished {args.exp} ===")
    print(f"Episodes completed: {len(task_mgr.episodes)}")


if __name__ == "__main__":
    main()
