"""
Blind-Human Skeleton Recorder for Experiment 1 (Sharework HRI Program)
======================================================================

What this script does
---------------------
Records authentic, non-yielding ("blind") human reaching trajectories across
the six workbench stations (P1-P6) while the UR10e robot is parked or powered
off. The resulting CSV is replayed offline in Experiment 1 (`exp1_blind_replay`)
to verify controller safety without human compliance/dodging bias.

How it works
------------
1. Opens a read-only `JointStateCommandBridge` strictly to subscribe to live
   ZED / RealSense human skeleton keypoints in the Sharework `world` frame
   (it never switches robot controllers or sends any joint commands).
2. Prompts the operator in the terminal (`>>> REACH TO [Px] <<<`) using a
   deterministic random sequence across P1-P6.
3. Advances automatically to the next cue once strictly the left hand keypoint
   (ZED BODY_18 LEFT_WRIST, index 7) dwells within `human_arrival_radius_m`
   of the cued station for `human_arrival_dwell_s` seconds (ignoring jumps
   above `human_arrival_max_jump_m`, with a 6.0 s timeout fallback so recording
   never stalls).
4. Writes all sampled positions, velocities, and accelerations at `--hz` (default
   60 Hz) to a `PoseReader`-compatible CSV tagged with `is_world_frame=1` so
   `run_hri_validation.py` automatically skips extra camera-to-world transforms.

How to use it
-------------
Ensure the UR10e is parked/powered off and only ZED/RealSense nodes are running:

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    python -m cbf_python.experiments.record_blind_human --duration 180 --seed 2026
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
    """Handle Ctrl+C gracefully so already-captured frames are flushed to CSV."""
    print("\nStopping recording...")
    stop_event.set()


def main() -> None:
    # --- 1. Parse CLI arguments ---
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

    # --- 2. Load stations and arrival thresholds from YAML ---
    prog_cfg = load_yaml(args.config)
    stations = load_stations(prog_cfg)
    tm_cfg = prog_cfg.get("task_manager", {})
    arr_kp_idx = int(tm_cfg.get("human_arrival_keypoint_index", 7))
    arr_max_jump = float(tm_cfg.get("human_arrival_max_jump_m", 0.35))
    arr_rad = float(tm_cfg.get("human_arrival_radius_m", 0.15))
    arr_dwell = float(tm_cfg.get("human_arrival_dwell_s", 0.30))

    # Build output file path inside skeleton_vectors/ unless --output overrides it
    if args.output:
        out_path = Path(args.output)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = resolve_path("skeleton_vectors") / f"blind_human_{stamp}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, _sigint_handler)

    # --- 3. Initialize read-only ROS 2 skeleton listener + seeded station RNG ---
    # JointStateCommandBridge transforms ZED/RealSense keypoints into world frame via TF.
    # We never call switch_to_forward_position_controller_service() or sendCommand().
    bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=1.1)
    rng = np.random.default_rng(args.seed)
    station_names = sorted(stations.keys())
    curr_target = str(rng.choice(station_names))

    print("\n=== Blind-Human Skeleton Recorder (UR10e MUST BE PARKED/OFF) ===")
    print("Waiting 1.0 s for ZED/RealSense skeleton topics...")
    time.sleep(1.0)
    print(f"Recording for {args.duration:.1f} s at {args.hz:.0f} Hz -> {out_path}")
    print(f"\n>>> REACH TO [{curr_target}] (zone={stations[curr_target].zone.upper()}, y={stations[curr_target].xyz[1]:+.2f} m) <<<")

    # --- 4. Fixed-rate sampling loop ---
    dt = 1.0 / max(1.0, args.hz)
    t_start = time.monotonic()
    dwell = 0.0
    last_hand_pos = None
    cue_elapsed = 0.0
    rows: List[dict] = []
    max_kp = 0

    try:
        while not stop_event.is_set():
            loop_t = time.monotonic()
            t_rel = loop_t - t_start
            if t_rel >= args.duration:
                break

            # Fetch latest valid world-frame obstacle keypoints from ZED/RealSense
            obs_p, obs_v, obs_a = bridge.getObstacles(max_age_sec=0.5)
            k = obs_p.shape[0]
            if k > max_kp:
                max_kp = k

            # Pack all detected keypoints into PoseReader-compatible column names.
            # is_world_frame=1 is ignored by PoseReader's _x/_y/_z parser and tells
            # run_hri_validation.py not to re-apply the camera-to-world transform T_wc.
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

            # Check whether strictly the left hand keypoint has dwelled steadily near the cued station
            cue_elapsed += dt
            target_xyz = stations[curr_target].xyz
            hand_p = bridge.getKeypointPositions(arr_kp_idx, max_age_sec=0.5)
            arrived = False
            if hand_p.shape[0] > 0:
                valid_h = np.all(np.isfinite(hand_p), axis=1)
                if np.any(valid_h):
                    pts_h = hand_p[valid_h]
                    dists_h = np.linalg.norm(pts_h - target_xyz[None, :], axis=1)
                    best_i = int(np.argmin(dists_h))
                    closest_h = pts_h[best_i]
                    jumped = (
                        last_hand_pos is not None
                        and arr_max_jump > 0.0
                        and float(np.linalg.norm(closest_h - last_hand_pos)) > arr_max_jump
                    )
                    last_hand_pos = closest_h.copy()
                    if float(dists_h[best_i]) <= arr_rad:
                        dwell = 0.0 if jumped else (dwell + dt)
                    else:
                        dwell = 0.0
                    arrived = dwell >= arr_dwell
                else:
                    last_hand_pos = None
                    dwell = 0.0
            else:
                last_hand_pos = None
                dwell = 0.0

            # Advance cue on arrival OR after 6.0 s timeout so recording never hangs
            if arrived or cue_elapsed >= 6.0:
                dwell = 0.0
                last_hand_pos = None
                cue_elapsed = 0.0
                choices = [n for n in station_names if n != curr_target]
                curr_target = str(rng.choice(choices))
                print(
                    f"[t={t_rel:5.1f}s] >>> REACH TO [{curr_target}] "
                    f"(zone={stations[curr_target].zone.upper()}, y={stations[curr_target].xyz[1]:+.2f} m) <<<"
                )

            # Sleep remainder of sampling period to maintain steady --hz cadence
            rest = dt - (time.monotonic() - loop_t)
            if rest > 0:
                time.sleep(rest)
    finally:
        # Always shut down ROS bridge cleanly even on early Ctrl+C
        bridge.shutdown()
        if rclpy.ok():
            rclpy.shutdown()

    # --- 5. Export recorded trajectory to CSV ---
    if not rows:
        print("\n[ERROR] No skeleton frames were recorded! Verify ZED/RealSense obstacle topics are publishing.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} frames ({max_kp} keypoints max) to: {out_path}")


if __name__ == "__main__":
    main()
