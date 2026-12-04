"""
Obstructive Obstacle Injection Test Runner
==========================================

What this script does
---------------------
Evaluates the `BCFOptimalController` under worst-case synthetic obstructive
obstacles that intentionally move into the robot end-effector's nominal path,
testing braking/time-scaling responsiveness, soft-tube deviation, and QP
feasibility both offline (simulated) and on live UR10e hardware.

How it works
------------
1. Loads the `obstructive_test` section from `config/run.yaml` (merged with
   `common` defaults and `controller_defaults.yaml`), including obstacle spawner
   parameters (`spawn_freq`, `d_objective`, `v_ref`, `enable_spawn`).
2. Connects either `JointStateCommandBridge` (if `use_bridge=True`) or
   `FakeCommandBridge` (`use_bridge=False`), plans the standard 9-waypoint
   `SegmentedJointTrap` benchmark trajectory (`plan_path`), and homes the arm.
3. Inside the 500 Hz loop, calls `generate_obs_state_h_fixed()` to spawn and
   steer synthetic dynamic obstacles directly toward the end-effector's active
   trajectory, solves the CBF-QP via `ctrl.step()`, and computes the dynamic
   risk index `S_index` and timing/safety statistics.
4. Optionally visualizes the robot and obstacle velocity vectors in Meshcat and
   displays a 4-panel summary plot (`make_summary_figure`) at the end.

How to use it
-------------
Adjust settings under `obstructive_test:` in `config/run.yaml`, then run:

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    python -m cbf_python.experiments.run_obstructive_test
"""

from datetime import datetime
import functools
import math
import os
import signal
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import rclpy
from sharework import loadSharework

from cbf_python.bridges.fake_bridge import FakeCommandBridge
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.controllers.base_optimal_controller import BCFOptimalController, ControllerConfig
from cbf_python.trajectory.joint_interpolator import SegmentedJointTrap
from cbf_python.utils.config_loader import load_run_config, load_yaml, populate_controller_config, resolve_path
from cbf_python.utils.metrics import StatisticsCalculator, compute_dynamic_risk_index
from cbf_python.utils.obstacle_generators import generate_obs_state_h_fixed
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
    """Stop the control loop and shut down the robot/sim bridge on Ctrl+C."""
    print("\nInterrupt received! Shutting down gracefully...")
    stop_event.set()
    if bridge is not None:
        try:
            bridge.shutdown()
        except Exception:
            pass


def main(config_file: str = "run.yaml") -> None:
    # --- 1. Load YAML Configuration & Spawner Settings ---
    config = load_run_config("obstructive_test", config_file)
    bridge_config = load_yaml("bridges.yaml")

    flags = config.get("flags", {})
    show_data = flags.get("show_data", True)
    use_bridge = flags.get("use_bridge", False)
    duration = float(flags.get("duration", 30.0))

    params = config.get("parameters", {})
    spawner_cfg = config.get("obstacle_spawner", {})
    spawn_freq = int(spawner_cfg.get("spawn_freq", 500))
    d_objective = float(spawner_cfg.get("d_objective", 0.25))
    v_ref = float(spawner_cfg.get("v_ref", 0.1))
    enable_spawn = bool(spawner_cfg.get("enable_spawn", True))

    # --- 2. Load Sharework Model & Configure BCFOptimalController ---
    model_wrapper = loadSharework(UR10E_JOINTS)
    model = model_wrapper.model
    data = model.createData()

    base_defaults = load_yaml("controller_defaults.yaml")
    cfg = ControllerConfig()
    populate_controller_config(cfg, base_defaults)
    if "controller" in config:
        populate_controller_config(cfg, config["controller"])

    # Scale per-joint trajectory tube limits from delta_deg (shoulder -> wrist)
    delta_deg = float(config.get("controller", {}).get("delta_deg", 4.5))
    cfg.delta_q_max[0:2] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg)
    cfg.delta_q_max[2:4] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 2
    cfg.delta_q_max[4:6] = np.deg2rad(np.array([1, 1], dtype=np.float64) * delta_deg) * 4

    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)

    # --- 3. Initialize Hardware or Simulated Command Bridge ---
    target_name = bridge_config.get("joint_bridge", {}).get("target_name", "ur10e_wrist_3_joint")
    tool_frame_id = model.getFrameId(target_name)
    bridge: Any = None

    if use_bridge:
        # Live hardware mode: wait for /joint_states and activate forward position controller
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
        # Offline simulation mode: instantiate FakeCommandBridge (obstacles overridden below)
        fake_cfg = bridge_config.get("fake_bridge", {})
        csv_file = resolve_path(fake_cfg.get("csv_path", "skeleton_vectors/skeleton_vectors_23.csv"))
        cam_cfg = fake_cfg.get("camera_pose", {})
        quat = pin.Quaternion(*cam_cfg.get("quaternion", [0.83, 0.185, 0.513, 0.12]))
        quat.normalize()
        R = quat.toRotationMatrix()
        trans = np.array(cam_cfg.get("type_0_translation", [-0.094, -0.93, 2.309]))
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

    # --- 4. Optional Meshcat 3D Visualizer ---
    viz_daemon: Optional[VisualizationDaemon] = None
    if show_data:
        viz = MeshcatVisualizer(model_wrapper.model, model_wrapper.collision_model, model_wrapper.visual_model)
        viz.initViewer(open=True)
        viz.loadViewerModel()
        viz_daemon = VisualizationDaemon(viz=viz, refresh_hz=60.0)

    # --- 5. Plan Benchmark Path & Home the Robot ---
    q = first_joint_position.copy()
    planner = SegmentedJointTrap(Dq_max=cfg.Dq_max * 0.25, DDq_max=cfg.DDq_max * 0.125)
    plan_path(planner, q)
    T_total = planner.computeTime()
    cartesian_configs = compute_cartesian_poses(q, model)
    stats = StatisticsCalculator(n_wp=9, T_total=T_total, cartesian_configs=cartesian_configs, Tc=cfg.Tc)

    bring_robot_home(cfg, q, HOME, bridge, ctrl)
    ctrl.reset_state(HOME)
    q = HOME.copy()

    # --- 6. Initialize Loop State, Synthetic Obstacle Buffers & Log Lists ---
    t = 0.0
    trajectory_time = 0.0
    cycles = 0
    count_move = 0
    dtraj_time = 1.0

    obs_positions = np.array([[0.0, 0.0, 0.0]])
    obs_velocities = np.array([[0.0, 0.0, 0.0]])
    obs_accelerations = np.array([[0.0, 0.0, 0.0]])

    computation_times: List[float] = []
    h_log: List[float] = []
    trj_error_log: List[float] = []
    scaling_log: List[float] = []

    # --- 7. Main 500 Hz Control & Obstacle-Injection Loop ---
    print(f"Starting Obstructive Test Control Loop for duration = {duration}s...")
    while t < duration and not stop_event.is_set():
        loop_start = time.perf_counter()
        nominal_q, nominal_Dq, nominal_DDq = planner.getMotionLaw(trajectory_time % T_total)

        # Compute current end-effector position and linear velocity for obstacle targeting
        p_ee, _, _ = compute_ee_pose(q, model, data, tool_frame_id)
        twist_ee = pin.getFrameVelocity(model, data, tool_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)

        # Periodically spawn/steer an obstructive virtual obstacle toward the robot EE
        obs_positions, obs_velocities, enable_spawn, count_move = generate_obs_state_h_fixed(
            obstacle_positions=obs_positions,
            obstacle_velocities=obs_velocities,
            cycles=cycles,
            enable_spawn=enable_spawn,
            model=model,
            data=data,
            tool_frame_id=tool_frame_id,
            end_eff_pos=p_ee,
            Dtrajectory_time=dtraj_time,
            count_move=count_move,
            d_objective=d_objective,
            v_ref=v_ref,
            spawn_freq=spawn_freq,
            ee_vel=twist_ee.linear,
        )

        # Solve CBF-QP and send filtered joint command
        out = ctrl.step(
            obs_pos=obs_positions,
            obs_vel=obs_velocities,
            obs_acc=obs_accelerations,
            nominal_q=nominal_q,
            nominal_Dq=nominal_Dq,
            nominal_DDq=nominal_DDq,
        )

        q = out["q"]
        bridge.sendCommand(q)

        # Compute Cartesian tracking error and dynamic risk index S_index
        end_eff_pos = out["end_effector_pos"]
        end_eff_vel = out["end_effector_vel"]
        trajectory_cart_err = float(np.linalg.norm(end_eff_pos - out["Tbt_nominal"].translation))

        s_index = compute_dynamic_risk_index(
            end_eff_pos=end_eff_pos,
            end_eff_vel=end_eff_vel,
            obs_positions=obs_positions,
            obs_velocities=obs_velocities,
            obs_accelerations=obs_accelerations,
        )

        # Record metrics and update Meshcat HUD
        elapsed = time.perf_counter() - loop_start
        stats.update(out, trajectory_cart_err, s_index, elapsed, out.get("unfeasible", "FEASIBLE"), end_eff_pos)

        h_log.append(out["h_min"])
        trj_error_log.append(out["trajectory_error"])
        scaling_log.append(out["Dtrajectory_time"])
        computation_times.append(elapsed)

        dtraj_time = out["Dtrajectory_time"]
        cycles += 1

        if viz_daemon:
            hud_text = f"Scaling: {out['Dtrajectory_time']:.2f}\nh_min: {out['h_min']:.3f}m"
            viz_daemon.push_state(q=q, Tgoal=out["Tbt_nominal"], obstacles=[p for p in obs_positions], obstacle_velocities=[v for v in obs_velocities], viz_string=hud_text)

        # Advance clocks and enforce 2 ms loop period
        t += cfg.Tc
        trajectory_time = out["trajectory_time"]

        rest = cfg.Tc - (time.perf_counter() - loop_start)
        if rest > 0:
            time.sleep(rest)

    # --- 8. Print Summary Statistics, Plot Results & Clean Up ---
    print("\n--- Execution Finished ---")
    print(stats)

    if show_data:
        make_summary_figure(computation_times, h_log, trj_error_log, scaling_log, show=True)

    if bridge:
        bridge.shutdown()


if __name__ == "__main__":
    main()
