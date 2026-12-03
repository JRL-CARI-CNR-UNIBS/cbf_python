"""
Blind-human skeleton recorder for Experiment 1 (Sharework HRI Validation Program).

Connects read-only to ROS 2 human tracking (ZED / RealSense via JointStateCommandBridge)
while the UR10e is parked/off, displays randomized station cues (P1-P6) to the operator,
and saves world-frame keypoints in a PoseReader-compatible CSV file.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import signal
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import rclpy

from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.utils.config_loader import load_yaml, resolve_path
from cbf_python.utils.simulation_helpers import UR10E_JOINTS
from cbf_python.utils.waypoint_task_manager import load_stations


stop_event = threading.Event()


def _sigint_handler(signum: int, frame: object) -> None:
    print("\nStopping recording...")
    stop_event.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record blind-human 6-station reaches for Experiment 1.")
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--duration", type=float, default=180.0, help="Recording duration in seconds.")
    parser.add_argument("--hz", type=float, default=60.0, help="Recording sample rate in Hz.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for human cue sequence.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: cbf_python/skeleton_vectors/blind_human_<timestamp>.csv).",
    )
    args = parser.parse_args()

    prog_cfg = load_yaml(args.config)
    stations = load_stations(prog_cfg)
    tm_cfg = prog_cfg.get("task_manager", {})
    arr_rad = float(tm_cfg.get("human_arrival_radius_m", 0.15))
    arr_dwell = float(tm_cfg.get("human_arrival_dwell_s", 0.30))

    if args.output:
        out_path = Path(args.output)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = resolve_path("skeleton_vectors") / f"blind_human_{stamp}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, _sigint_handler)

    bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=1.1)
    rng = np.random.default_rng(args.seed)
    station_names = sorted(stations.keys())
    curr_target = str(rng.choice(station_names))

    print("\n=== Blind-Human Skeleton Recorder (UR10e MUST BE PARKED/OFF) ===")
    print("Waiting 1.0 s for ZED/RealSense skeleton topics...")
    time.sleep(1.0)
    print(f"Recording for {args.duration:.1f} s at {args.hz:.0f} Hz -> {out_path}")
    print(f"\n>>> REACH TO [{curr_target}] (zone={stations[curr_target].zone.upper()}, y={stations[curr_target].xyz[1]:+.2f} m) <<<")

    dt = 1.0 / max(1.0, args.hz)
    t_start = time.monotonic()
    dwell = 0.0
    cue_elapsed = 0.0
    rows: List[dict] = []
    max_kp = 0

    try:
        while not stop_event.is_set():
            loop_t = time.monotonic()
            t_rel = loop_t - t_start
            if t_rel >= args.duration:
                break

            obs_p, obs_v, obs_a = bridge.getObstacles(max_age_sec=0.5)
            k = obs_p.shape[0]
            if k > max_kp:
                max_kp = k

            row = {"time": round(t_rel, 5), "is_world_frame": 1}
            for i in range(k):
                row[f"keypoint{i:02d}_x"] = float(obs_p[i, 0])
                row[f"keypoint{i:02d}_y"] = float(obs_p[i, 1])
                row[f"keypoint{i:02d}_z"] = float(obs_p[i, 2])
                row[f"keypoint{i:02d}_vel_x"] = float(obs_v[i, 0])
                row[f"keypoint{i:02d}_vel_y"] = float(obs_v[i, 1])
                row[f"keypoint{i:02d}_vel_z"] = float(obs_v[i, 2])
                row[f"keypoint{i:02d}_acc_x"] = float(obs_a[i, 0])
                row[f"keypoint{i:02d}_acc_y"] = float(obs_a[i, 1])
                row[f"keypoint{i:02d}_acc_z"] = float(obs_a[i, 2])
            if k > 0:
                rows.append(row)

            # Check arrival at cued station (with 6.0 s fallback cue advance)
            cue_elapsed += dt
            target_xyz = stations[curr_target].xyz
            arrived = False
            if k > 0:
                valid = np.all(np.isfinite(obs_p), axis=1)
                if np.any(valid):
                    d_min = float(np.min(np.linalg.norm(obs_p[valid] - target_xyz[None, :], axis=1)))
                    if d_min <= arr_rad:
                        dwell += dt
                    else:
                        dwell = 0.0
                    arrived = dwell >= arr_dwell

            if arrived or cue_elapsed >= 6.0:
                dwell = 0.0
                cue_elapsed = 0.0
                choices = [n for n in station_names if n != curr_target]
                curr_target = str(rng.choice(choices))
                print(
                    f"[t={t_rel:5.1f}s] >>> REACH TO [{curr_target}] "
                    f"(zone={stations[curr_target].zone.upper()}, y={stations[curr_target].xyz[1]:+.2f} m) <<<"
                )

            rest = dt - (time.monotonic() - loop_t)
            if rest > 0:
                time.sleep(rest)
    finally:
        bridge.shutdown()
        if rclpy.ok():
            rclpy.shutdown()

    if not rows:
        print("\n[ERROR] No skeleton frames were recorded! Verify ZED/RealSense obstacle topics are publishing.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} frames ({max_kp} keypoints max) to: {out_path}")


if __name__ == "__main__":
    main()
