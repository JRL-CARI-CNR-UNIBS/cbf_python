"""
Live Fullscreen Station-Detection Test (Read-Only, Left Hand Only)
==================================================================

What this script does
---------------------
Verifies ZED skeleton tracking and station marker calibration during the
experiment phase WITHOUT moving the robot and WITHOUT recording any data:
  1. Never switches robot controllers, never calls `sendCommand()`, and never
     waits for `/joint_states` (the UR10e can stay parked or powered off).
  2. Never creates `HriTopicPublisher` or writes any CSV / log files to disk.
  3. Tracks STRICTLY the operator's **left hand keypoint** (ZED `BODY_18`
     `LEFT_WRIST`, default index `7` from `config/hri_validation_program.yaml`).
     Legs, torso, arms, head, and tracking blurs / sudden teleport spikes
     (`> human_arrival_max_jump_m`) cannot trigger a station.
  4. Displays fullscreen ONLY the marker image (`P1`-`P6`) of the station the
     operator's left hand is currently dwelling on, or a neutral dark
     `"NO STATION"` screen otherwise.
  5. Opens the Meshcat 3D digital twin visualizer by default (disable with
     `--no-viz`), showing the Sharework cell, the live/parked UR10e pose, all
     `P1`-`P6` station markers with 3D target centers and translucent
     detection boxes (`human_arrival_tol_{x,y,z}_m`), all tracked human skeleton
     keypoints, and a cyan highlight sphere on the tracked left-hand keypoint.

How to use it
-------------
With the ZED skeleton tracking node running (and robot parked/off):

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    # Live fullscreen station detection (Ctrl+C or Esc/q in window to quit)
    python -m cbf_python.experiments.test_station_detection

    # Windowed mode with custom dwell / radius / jump thresholds
    python -m cbf_python.experiments.test_station_detection --windowed --radius 0.15 --dwell 0.30 --max-jump 0.35

    # Offline dry-run against a recorded skeleton CSV (no ROS required)
    python -m cbf_python.experiments.test_station_detection --sim --no-display --duration 2.0
"""

from __future__ import annotations

import argparse
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pinocchio as pin

from cbf_python.bridges.fake_bridge import FakeCommandBridge
from cbf_python.utils.config_loader import load_yaml, resolve_path
from cbf_python.utils.operator_display import OperatorCueDisplay
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS
from cbf_python.utils.waypoint_task_manager import (
    DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
    LeftHandStationTracker,
    load_stations,
    parse_human_arrival_tol_xyz,
)


stop_event = threading.Event()


def _sigint_handler(signum: int, frame: object) -> None:
    """Stop the display loop cleanly on Ctrl+C."""
    print("\nStopping station detection test...")
    stop_event.set()


def _is_world_frame_csv(csv_path: Path) -> bool:
    """Return True if the CSV was recorded in Sharework world frame."""
    try:
        cols = pd.read_csv(csv_path, nrows=0).columns
        return "is_world_frame" in cols
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only fullscreen station detection test (left hand keypoint only, no robot motion, no logging)."
    )
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--hz", type=float, default=60.0, help="Polling update rate in Hz.")
    parser.add_argument(
        "--tol-x",
        type=float,
        default=None,
        help="Override task_manager.human_arrival_tol_x_m box half-extent along X [m].",
    )
    parser.add_argument(
        "--tol-y",
        type=float,
        default=None,
        help="Override task_manager.human_arrival_tol_y_m box half-extent along Y [m].",
    )
    parser.add_argument(
        "--tol-z",
        type=float,
        default=None,
        help="Override task_manager.human_arrival_tol_z_m box half-extent along Z [m].",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Legacy uniform override: sets X/Y/Z box half-extents equally [m] (overridden by --tol-x/y/z).",
    )
    parser.add_argument(
        "--dwell",
        type=float,
        default=None,
        help="Override task_manager.human_arrival_dwell_s [s].",
    )
    parser.add_argument(
        "--max-jump",
        type=float,
        default=None,
        help="Override task_manager.human_arrival_max_jump_m [m].",
    )
    parser.add_argument(
        "--keypoint-index",
        type=int,
        default=None,
        help=f"Override task_manager.human_arrival_keypoint_index (default: {DEFAULT_LEFT_HAND_KEYPOINT_INDEX}, LEFT_WRIST).",
    )
    parser.add_argument("--windowed", action="store_true", help="Show a 960x720 window instead of fullscreen.")
    parser.add_argument("--no-display", action="store_true", help="Disable the Tkinter display window.")
    parser.add_argument("--no-viz", action="store_true", help="Disable Meshcat 3D digital twin visualizer.")
    parser.add_argument("--sim", action="store_true", help="Offline dry-run using FakeCommandBridge.")
    parser.add_argument("--csv", default=None, help="Optional skeleton CSV path for --sim.")
    parser.add_argument("--world-frame", action="store_true", help="Treat --csv keypoints as world-frame directly.")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional test duration in seconds (0 = run until Ctrl+C or Esc/q).",
    )
    args = parser.parse_args()

    prog_cfg = load_yaml(args.config)
    stations = load_stations(prog_cfg)
    tm_cfg = dict(prog_cfg.get("task_manager", {}))

    kp_idx = int(
        args.keypoint_index
        if args.keypoint_index is not None
        else tm_cfg.get("human_arrival_keypoint_index", DEFAULT_LEFT_HAND_KEYPOINT_INDEX)
    )
    arr_tol_xyz = parse_human_arrival_tol_xyz(tm_cfg)
    if args.radius is not None:
        arr_tol_xyz[:] = float(args.radius)
    if args.tol_x is not None:
        arr_tol_xyz[0] = float(args.tol_x)
    if args.tol_y is not None:
        arr_tol_xyz[1] = float(args.tol_y)
    if args.tol_z is not None:
        arr_tol_xyz[2] = float(args.tol_z)
    arr_dwell = float(
        args.dwell
        if args.dwell is not None
        else tm_cfg.get("human_arrival_dwell_s", 0.30)
    )
    max_jump = float(
        args.max_jump
        if args.max_jump is not None
        else tm_cfg.get("human_arrival_max_jump_m", 0.35)
    )

    stop_event.clear()
    signal.signal(signal.SIGINT, _sigint_handler)

    # Read-only bridge setup: never switches controllers, never sends commands, never records.
    bridge: Any = None
    rclpy_mod: Any = None
    if args.sim:
        bridge_config = load_yaml("bridges.yaml")
        fake_cfg = bridge_config.get("fake_bridge", {})
        csv_rel = args.csv or fake_cfg.get("csv_path", "skeleton_vectors/skeleton_vectors_23.csv")
        csv_file = resolve_path(csv_rel)

        if args.world_frame or _is_world_frame_csv(csv_file):
            T_wc = pin.SE3.Identity()
            print(f"[SIM] Using world-frame skeleton CSV directly: {csv_file}")
        else:
            cam_cfg = fake_cfg.get("camera_pose", {})
            quat = pin.Quaternion(*cam_cfg.get("quaternion", [0.83, 0.185, 0.513, 0.12]))
            quat.normalize()
            trans = np.array(cam_cfg.get("type_0_translation", [-0.094, -0.93, 2.309]))
            T_wc = pin.SE3(quat.toRotationMatrix(), trans)
            print(f"[SIM] Using camera-frame skeleton CSV with T_wc: {csv_file}")

        bridge = FakeCommandBridge(
            UR10E_JOINTS,
            csv_path=str(csv_file),
            Tworld_to_cam=T_wc,
            slowdown_factor=float(fake_cfg.get("slowdown_factor", 1.0)),
            t0=0.0,
        )
    else:
        import rclpy as _rclpy
        from cbf_python.bridges.joint_bridge import JointStateCommandBridge

        rclpy_mod = _rclpy
        bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=1.1)

    viz_daemon: Any = None
    meshcat_url: str | None = None
    if not args.no_viz:
        from pinocchio.visualize import MeshcatVisualizer
        from sharework import loadSharework
        from cbf_python.utils.visualizer import VisualizationDaemon

        mw = loadSharework(UR10E_JOINTS)
        viz = MeshcatVisualizer(mw.model, mw.collision_model, mw.visual_model)
        viz.initViewer(open=True)
        viz.loadViewerModel()
        meshcat_url = viz.viewer.url()
        viz_daemon = VisualizationDaemon(viz=viz, refresh_hz=60.0)
        viz_daemon.publish_stations(stations, target_box_half_extents=arr_tol_xyz)

    tracker = LeftHandStationTracker(
        stations=stations,
        arrival_tol_xyz_m=arr_tol_xyz,
        arrival_dwell_s=arr_dwell,
        max_jump_m=max_jump,
    )
    op_display = OperatorCueDisplay(
        station_names=sorted(stations.keys()),
        enabled=(not args.no_display),
        fullscreen=(not args.windowed),
        initial_cue="NONE",
    )

    print("\n=== Station Detection Test (NO ROBOT MOTION | NO RECORDING | LEFT HAND ONLY) ===")
    print(
        f"Mode={'SIM' if args.sim else 'LIVE ROS2'} | keypoint_index={kp_idx} (LEFT_WRIST) | "
        f"box_tol=(±{arr_tol_xyz[0]:.2f}, ±{arr_tol_xyz[1]:.2f}, ±{arr_tol_xyz[2]:.2f}) m | "
        f"dwell={arr_dwell:.2f} s | max_jump={max_jump:.2f} m"
    )
    print(f"Stations: {', '.join(sorted(stations.keys()))}")
    if meshcat_url is not None:
        print(f"Meshcat 3D digital twin: {meshcat_url}")
    print("Press Ctrl+C in terminal (or Esc/q in display window) to exit.\n")

    dt = 1.0 / max(1.0, float(args.hz))
    t_start = time.monotonic()
    last_print_t = -1.0
    prev_active = None

    try:
        while not stop_event.is_set():
            loop_t = time.monotonic()
            t_rel = loop_t - t_start

            if args.duration > 0.0 and t_rel >= args.duration:
                break
            if op_display.is_closed():
                print("Display window closed. Exiting.")
                break

            hand_pts = bridge.getKeypointPositions(
                kp_idx,
                elapsed=t_rel if args.sim else None,
                max_age_sec=0.5,
            )
            active_station, nearest_station, min_dist, dwell_s = tracker.update(dt, hand_pts)

            cue = active_station if active_station is not None else "NONE"
            op_display.set_cue(cue)

            if viz_daemon is not None:
                obs_pos, obs_vel, _ = bridge.getObstacles(
                    elapsed=t_rel if args.sim else 0.0,
                    max_age_sec=0.5,
                )
                q_curr = bridge.getPositions()
                q_viz = (
                    q_curr
                    if (q_curr.size == HOME.size and np.all(np.isfinite(q_curr)))
                    else HOME
                )
                near_str = nearest_station if nearest_station is not None else "--"
                dist_str = f"{min_dist:.3f} m" if math.isfinite(min_dist) else "--"
                hud = (
                    f"Station Detection (kp={kp_idx})\n"
                    f"Active: {cue} | Nearest: {near_str} ({dist_str})\n"
                    f"Dwell: {dwell_s:.2f}/{arr_dwell:.2f} s"
                )
                viz_daemon.push_state(
                    q=q_viz,
                    Tgoal=None,
                    obstacles=[p for p in obs_pos],
                    obstacle_velocities=[v for v in obs_vel],
                    viz_string=hud,
                    highlight_points=[p for p in hand_pts],
                )

            if active_station != prev_active:
                if prev_active is not None:
                    print(f"[t={t_rel:6.2f}s] [LEAVE] {prev_active}")
                if active_station is not None:
                    print(f"[t={t_rel:6.2f}s] [ENTER] {active_station} (dist={min_dist:.3f} m)")
                prev_active = active_station

            if (t_rel - last_print_t) >= 0.20:
                last_print_t = t_rel
                if hand_pts.shape[0] > 0:
                    hp = hand_pts[0]
                    hand_str = f"({hp[0]:+.3f}, {hp[1]:+.3f}, {hp[2]:+.3f})"
                else:
                    hand_str = "(no left hand)"
                near_str = nearest_station if nearest_station is not None else "--"
                dist_str = f"{min_dist:.3f}m" if math.isfinite(min_dist) else "--"
                print(
                    f"[t={t_rel:6.2f}s] left_hand={hand_str} | nearest={near_str} ({dist_str}) | "
                    f"dwell={dwell_s:.2f}/{arr_dwell:.2f}s | screen={cue}"
                )

            rest = dt - (time.monotonic() - loop_t)
            if rest > 0:
                time.sleep(rest)
    finally:
        op_display.close()
        if bridge is not None:
            bridge.shutdown()
        if rclpy_mod is not None and rclpy_mod.ok():
            rclpy_mod.shutdown()

    print("=== Station Detection Test Finished ===")


if __name__ == "__main__":
    main()
