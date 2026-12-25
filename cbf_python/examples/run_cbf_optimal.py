"""Optimal CBF Controller simulation and hardware execution runner."""

from datetime import datetime
import functools
import math
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import rclpy
from sharework import loadSharework

from cbf_python.bridges.fake_bridge import FakeCommandBridge, MultiRegionGestureSequencer
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.controllers.base_optimal_controller import BCFOptimalController, ControllerConfig
from cbf_python.trajectory.joint_interpolator import SegmentedJointTrap
from cbf_python.utils.config_loader import (
    load_run_config,
    load_yaml,
    populate_controller_config,
    populate_controller_from_params_config,
    resolve_path,
)
from cbf_python.utils.metrics import StatisticsCalculator, compute_dynamic_risk_index
from cbf_python.utils.publishers import (
    DoubleArrayCsvPublisher,
    DoubleArrayPublisher,
    JointTargetCsvPublisher,
    JointTargetPublisher,
    TestStartCsvPublisher,
    TestStartPublisher,
)
from cbf_python.utils.simulation_helpers import (
    HOME,
    UR10E_JOINTS,
    bring_robot_home,
    compute_cartesian_poses,
    compute_ee_pose,
    plan_path,
)
from cbf_python.utils.visualizer import VisualizationDaemon, make_summary_figure


stop_event = threading.Event()


def _sigint_handler(bridge: Any, signum: int, frame: Any) -> None:
    print("\nInterrupt received! Shutting down gracefully...")
    stop_event.set()
    if bridge is not None:
        try:
            bridge.shutdown()
        except Exception:
            pass


def main(config_file: str = "run.yaml") -> None:
    config = load_run_config("cbf_optimal", config_file)
    bridge_config = load_yaml("bridges.yaml")

    flags = config.get("flags", {})
    show_data = flags.get("show_data", True)
    use_bridge = flags.get("use_bridge", False)
    log_data = flags.get("log_data", False)
    save_data = flags.get("save_data", False)
    duration = float(flags.get("duration", 30.0))

    params = config.get("parameters", {})
    parameters_type = str(params.get("parameters_type", "0"))
    log_path = str(resolve_path(params.get("log_path", "results/simulation/scaling")))

    # 1. Load Robot Model
    model_wrapper = loadSharework(UR10E_JOINTS)
    model = model_wrapper.model
    data = model.createData()

    # 2. Configure Controller
    base_defaults = load_yaml("controller_defaults.yaml")
    cfg = ControllerConfig()
    populate_controller_config(cfg, base_defaults)
    if "controller" in config:
        populate_controller_config(cfg, config["controller"])

    # Load parameters from CSV if enabled in config (overwrites baseline weights with optimized set)
    csv_meta = populate_controller_from_params_config(cfg, params, verbose=True)

    delta_deg = float(
        csv_meta.get("delta_deg")
        if (csv_meta and csv_meta.get("delta_deg") is not None)
        else config.get("controller", {}).get("delta_deg", 4.5)
    )
    cfg.delta_q_max[0:2] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg)
    cfg.delta_q_max[2:4] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 2
    cfg.delta_q_max[4:6] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 4

    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)

    # 3. Setup Command Bridge
    target_name = bridge_config.get("joint_bridge", {}).get("target_name", "ur10e_wrist_3_joint")
    bridge: Any = None
    fake_cfg: Dict[str, Any] = {}

    if use_bridge:
        threshold = float(bridge_config.get("joint_bridge", {}).get("threshold", 1.1))
        bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=threshold)
        first_joint_position = bridge.wait_for_first_state(target_name, timeout=5.0)
        signal.signal(signal.SIGINT, functools.partial(_sigint_handler, bridge))
        if math.isnan(first_joint_position):
            bridge.shutdown()
            return
        first_joint_position = bridge.getPositions()
        bridge.switch_to_forward_position_controller_service()
    else:
        fake_cfg = bridge_config.get("fake_bridge", {})
        csv_file = resolve_path(fake_cfg.get("csv_path", "skeleton_vectors/skeleton_vectors_23.csv"))
        cam_cfg = fake_cfg.get("camera_pose", {})
        quat = pin.Quaternion(*cam_cfg.get("quaternion", [0.83, 0.185, 0.513, 0.12]))
        quat.normalize()
        R = quat.toRotationMatrix()
        trans_key = "type_1_translation" if parameters_type == "1" else "type_0_translation"
        trans = np.array(cam_cfg.get(trans_key, [-0.094, -0.93, 2.309]))
        T_wc = pin.SE3(R, trans)

        bridge = FakeCommandBridge(
            UR10E_JOINTS,
            csv_path=str(csv_file),
            Tworld_to_cam=T_wc,
            slowdown_factor=float(fake_cfg.get("slowdown_factor", 1.0)),
            t0=float(fake_cfg.get("t0", 0.0)),
        )
        if not rclpy.ok():
            rclpy.init()
        first_joint_position = HOME.copy()
        signal.signal(signal.SIGINT, functools.partial(_sigint_handler, bridge))

    try:
        # 4. Optional Data Loggers
        loggers: Dict[str, Any] = {}
        if log_data:
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            test_dir = os.path.join(log_path, now_str)
            os.makedirs(test_dir, exist_ok=True)
            if use_bridge:
                loggers["joint_target"] = JointTargetPublisher(topic="joint_target", joint_names=UR10E_JOINTS)
                loggers["test_start"] = TestStartPublisher(topic="test_start")
                loggers["cbf_out"] = DoubleArrayPublisher(topic="cbf_output")
                loggers["human_pos"] = DoubleArrayPublisher(topic="human_pos_keypoints")
            else:
                loggers["joint_target"] = JointTargetCsvPublisher(
                    csv_path=os.path.join(test_dir, "reference_trajectory.csv"),
                    joint_names=UR10E_JOINTS,
                )
                loggers["joint_state"] = JointTargetCsvPublisher(
                    csv_path=os.path.join(test_dir, "joint_states.csv"),
                    joint_names=UR10E_JOINTS,
                )
                loggers["test_start"] = TestStartCsvPublisher(
                    csv_path=os.path.join(test_dir, "TEST_START.csv"),
                )
                loggers["cbf_out"] = DoubleArrayCsvPublisher(
                    csv_path=os.path.join(test_dir, "cbf_results.csv"),
                )
                loggers["human_pos"] = DoubleArrayCsvPublisher(
                    csv_path=os.path.join(test_dir, "human_positions.csv"),
                )

        # 5. Visualizer
        viz_daemon: Optional[VisualizationDaemon] = None
        if show_data:
            viz = MeshcatVisualizer(model_wrapper.model, model_wrapper.collision_model, model_wrapper.visual_model)
            viz.initViewer(open=True)
            viz.loadViewerModel()
            viz_daemon = VisualizationDaemon(viz=viz, refresh_hz=60.0)

        # 6. Trajectory Planning
        q = first_joint_position.copy()
        planner = SegmentedJointTrap(Dq_max=cfg.Dq_max * 0.25, DDq_max=cfg.DDq_max * 0.125)
        plan_path(planner, q)
        T_total = planner.computeTime()
        cartesian_configs = compute_cartesian_poses(q, model)
        stats = StatisticsCalculator(n_wp=9, T_total=T_total, cartesian_configs=cartesian_configs, Tc=cfg.Tc)

        # 7. Bring Robot to Home
        bring_robot_home(cfg, q, HOME, bridge, ctrl)
        ctrl.reset_state(HOME)
        q = HOME.copy()

        # Pre-render path
        if viz_daemon:
            path_pts = []
            for s in np.linspace(0, T_total, 300):
                q_nom, _, _ = planner.getMotionLaw(s)
                p_ee, _, _ = compute_ee_pose(q_nom, model, data, model.getFrameId(target_name))
                path_pts.append(p_ee)
            viz_daemon.publish_path(np.array(path_pts))

        # 8. Main Control Loop
        t = 0.0
        trajectory_time = 0.0
        computation_times: List[float] = []
        h_log: List[float] = []
        trj_error_log: List[float] = []
        scaling_log: List[float] = []

        mode = "live" if use_bridge else str(fake_cfg.get("mode", "multi_region")).lower()
        sequencer: Optional[MultiRegionGestureSequencer] = None
        if not use_bridge and mode == "multi_region":
            sequencer = MultiRegionGestureSequencer(bridge, gestures=fake_cfg.get("gestures"), T_total=T_total)

        target_xi = float(fake_cfg.get("target_xi", 0.475))
        lead_time = float(fake_cfg.get("lead_time", 2.80))
        gesture_duration = float(fake_cfg.get("gesture_duration", 7.0))
        rearm_for_next_lap = bool(fake_cfg.get("rearm_for_next_lap", True))

        target_s = target_xi * T_total
        triggered = False
        t_trigger = 0.0
        curr_scaling = 1.0

        print(f"Starting CBF Optimal Control Loop for duration = {duration}s...")
        if use_bridge:
            print("Obstacle mode: LIVE ROS 2 BRIDGE")
        elif mode == "multi_region" and sequencer is not None:
            print(f"Obstacle mode: MULTI-REGION GESTURE SEQUENCING ({len(sequencer.gestures)} authentic sectors)")
        elif mode == "predictive_trigger":
            print(f"Obstacle mode: SINGLE PREDICTIVE TRIGGER (target_xi={target_xi:.3f}, lead_time={lead_time:.2f}s)")
        else:
            print("Obstacle mode: TIME-INDEXED replay")

        while t < duration and not stop_event.is_set():
            loop_start = time.perf_counter()

            if not use_bridge and sequencer is not None:
                obs_pos, obs_vel, obs_acc, ev_msg = sequencer.step(t, trajectory_time, curr_scaling)
                if ev_msg:
                    print(ev_msg)
            elif not use_bridge and mode == "predictive_trigger":
                curr_s = trajectory_time % T_total
                v_est = max(0.05, curr_scaling)

                if not triggered:
                    if curr_s < target_s:
                        t_eta = (target_s - curr_s) / v_est
                    else:
                        t_eta = (target_s + T_total - curr_s) / v_est

                    if t_eta <= lead_time:
                        triggered = True
                        t_trigger = t
                        print(f"[Smooth Predictive Trigger] Launched authentic human gesture at t={t:.2f}s (robot s={curr_s:.2f}s, xi={curr_s/T_total:.3f}, ETA={t_eta:.2f}s)")

                if triggered:
                    tau = t - t_trigger
                    if gesture_duration > 0.0 and tau >= gesture_duration:
                        if rearm_for_next_lap and (curr_s < target_s - 1.0 or curr_s > target_s + 2.0):
                            triggered = False
                            obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=0.0)
                            obs_vel = np.zeros_like(obs_vel)
                            obs_acc = np.zeros_like(obs_acc)
                        else:
                            obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=0.0)
                            obs_vel = np.zeros_like(obs_vel)
                            obs_acc = np.zeros_like(obs_acc)
                    else:
                        obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=tau)
                else:
                    obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=0.0)
                    obs_vel = np.zeros_like(obs_vel)
                    obs_acc = np.zeros_like(obs_acc)
            else:
                obs_pos, obs_vel, obs_acc = bridge.getObstacles(elapsed=t)

            nominal_q, nominal_Dq, nominal_DDq = planner.getMotionLaw(trajectory_time % T_total)

            out = ctrl.step(
                obs_pos=obs_pos,
                obs_vel=obs_vel,
                obs_acc=obs_acc,
                nominal_q=nominal_q,
                nominal_Dq=nominal_Dq,
                nominal_DDq=nominal_DDq,
            )

            curr_scaling = out["Dtrajectory_time"]

            q = out["q"]
            bridge.sendCommand(q)

            # Logging & Stats
            end_eff_pos = out["end_effector_pos"]
            end_eff_vel = out["end_effector_vel"]
            trajectory_cart_err = float(np.linalg.norm(end_eff_pos - out["Tbt_nominal"].translation))

            s_index = compute_dynamic_risk_index(
                end_eff_pos=end_eff_pos,
                end_eff_vel=end_eff_vel,
                obs_positions=obs_pos,
                obs_velocities=obs_vel,
                obs_accelerations=obs_acc,
            )

            elapsed = time.perf_counter() - loop_start
            stats.update(out, trajectory_cart_err, s_index, elapsed, out.get("unfeasible", "FEASIBLE"), end_eff_pos)

            h_log.append(out["h_min"])
            trj_error_log.append(out["trajectory_error"])
            scaling_log.append(out["Dtrajectory_time"])
            computation_times.append(elapsed)

            if viz_daemon:
                hud_text = f"Scaling: {out['Dtrajectory_time']:.2f}\nh_min: {out['h_min']:.3f}m\nS_idx: {s_index:.3f}m"
                viz_daemon.push_state(
                    q=q,
                    Tgoal=out["Tbt_nominal"],
                    obstacles=[p for p in obs_pos],
                    obstacle_velocities=[v for v in obs_vel],
                    viz_string=hud_text,
                )

            t += cfg.Tc
            trajectory_time = out["trajectory_time"]

            rest = cfg.Tc - (time.perf_counter() - loop_start)
            if rest > 0:
                time.sleep(rest)

        print("\n--- Execution Finished ---")
        print(stats)
    finally:
        if bridge:
            try:
                bridge.shutdown()
            except Exception:
                pass

    if show_data:
        make_summary_figure(computation_times, h_log, trj_error_log, scaling_log, show=True)


if __name__ == "__main__":
    main()
