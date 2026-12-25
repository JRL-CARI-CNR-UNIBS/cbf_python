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
2. Displays the fullscreen operator cue monitor (`P1`-`P6` colored square
   marker <-> black-on-white `RETREAT` screen; disable with
   `--no-operator-display` or use `--windowed-display`) and mirrors the active
   cue in the terminal (`>>> OPERATOR CUE: REACH TO [Px] <<<` / `RETREAT`).
3. Transitions from `REACH` to `RETREAT` once strictly the left hand keypoint
   (ZED BODY_18 LEFT_WRIST, index 7) dwells within the axis-aligned box
   (`human_arrival_tol_x_m`, `human_arrival_tol_y_m`, `human_arrival_tol_z_m`)
   of the cued station for `human_arrival_dwell_s` seconds (ignoring jumps
   above `human_arrival_max_jump_m`, with a 6.0 s timeout fallback), then
   advances to the next station once all tracked keypoints withdraw behind
   `human_retreat_x_m` for `human_retreat_dwell_s` seconds (with a 6.0 s
   timeout fallback).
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
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import rclpy

from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.utils.config_loader import load_yaml, resolve_path
from cbf_python.utils.operator_display import OperatorCueDisplay
from cbf_python.utils.simulation_helpers import UR10E_JOINTS
from cbf_python.utils.waypoint_task_manager import (
    DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
    Station,
    load_stations,
    parse_human_arrival_tol_xyz,
)


stop_event = threading.Event()


def _sigint_handler(signum: int, frame: object) -> None:
    """Handle Ctrl+C gracefully so already-captured frames are flushed to CSV."""
    print("\nStopping recording...")
    stop_event.set()


class BlindHumanCueController:
    """Coordinates REACH (P1-P6) <-> RETREAT operator cues for blind-human recording."""

    def __init__(
        self,
        *,
        stations: Dict[str, Station],
        rng: np.random.Generator,
        arrival_tol_xyz_m: np.ndarray,
        arrival_dwell_s: float = 0.30,
        max_jump_m: float = 0.35,
        retreat_x_m: float = 0.60,
        retreat_dwell_s: float = 0.30,
        reach_timeout_s: float = 6.0,
        retreat_timeout_s: float = 6.0,
    ) -> None:
        self.stations = stations
        self.station_names = sorted(stations.keys())
        self.rng = rng
        self.arrival_tol_xyz_m = np.asarray(arrival_tol_xyz_m, dtype=float).reshape(3)
        self.arrival_dwell_s = float(arrival_dwell_s)
        self.max_jump_m = float(max_jump_m)
        self.retreat_x_m = float(retreat_x_m)
        self.retreat_dwell_s_req = float(retreat_dwell_s)
        self.reach_timeout_s = float(reach_timeout_s)
        self.retreat_timeout_s = float(retreat_timeout_s)

        self.curr_target: str = str(self.rng.choice(self.station_names))
        self.phase: str = "REACH"
        self.dwell_s: float = 0.0
        self.retreat_dwell_s: float = 0.0
        self.cue_elapsed_s: float = 0.0
        self.last_hand_pos: Optional[np.ndarray] = None

    def current_cue(self) -> str:
        """Return the active display cue ('P1'..'P6' or 'RETREAT')."""
        return "RETREAT" if self.phase == "RETREAT" else self.curr_target

    def format_reach_cue(self) -> str:
        """Format the operator terminal cue for the current target station."""
        st = self.stations[self.curr_target]
        return (
            f">>> OPERATOR CUE: REACH TO [{st.name}] "
            f"(zone={st.zone.upper()}, y={st.xyz[1]:+.2f} m, x={st.xyz[0]:+.2f} m) <<<"
        )

    def format_retreat_cue(self) -> str:
        """Format the operator terminal cue instructing withdrawal behind the workbench."""
        return f">>> OPERATOR CUE: RETREAT (withdraw behind workbench, x >= {self.retreat_x_m:.2f} m) <<<"

    def step(
        self,
        dt: float,
        obs_pos: Optional[np.ndarray],
        hand_pos: Optional[np.ndarray],
    ) -> Optional[str]:
        """Advance REACH <-> RETREAT state and return a cue string on transitions."""
        dt_val = max(0.0, float(dt))
        self.cue_elapsed_s += dt_val

        if self.phase == "REACH":
            target_xyz = self.stations[self.curr_target].xyz
            arrived = False
            if hand_pos is not None and hand_pos.size > 0:
                hand_arr = np.asarray(hand_pos, dtype=float).reshape(-1, 3)
                valid_h = np.all(np.isfinite(hand_arr), axis=1)
                if np.any(valid_h):
                    pts_h = hand_arr[valid_h]
                    deltas_h = np.abs(pts_h - target_xyz[None, :])
                    inside_mask = np.all(deltas_h <= self.arrival_tol_xyz_m[None, :], axis=1)
                    if np.any(inside_mask):
                        norm_d = np.max(deltas_h / self.arrival_tol_xyz_m[None, :], axis=1)
                        inside_idx = np.flatnonzero(inside_mask)
                        best_i = int(inside_idx[int(np.argmin(norm_d[inside_idx]))])
                        closest_h = pts_h[best_i]
                        inside_box = True
                    else:
                        dists_h = np.linalg.norm(pts_h - target_xyz[None, :], axis=1)
                        best_i = int(np.argmin(dists_h))
                        closest_h = pts_h[best_i]
                        inside_box = False

                    jumped = (
                        self.last_hand_pos is not None
                        and self.max_jump_m > 0.0
                        and float(np.linalg.norm(closest_h - self.last_hand_pos)) > self.max_jump_m
                    )
                    self.last_hand_pos = closest_h.copy()
                    if inside_box:
                        self.dwell_s = 0.0 if jumped else (self.dwell_s + dt_val)
                    else:
                        self.dwell_s = 0.0
                    arrived = self.dwell_s >= self.arrival_dwell_s
                else:
                    self.last_hand_pos = None
                    self.dwell_s = 0.0
            else:
                self.last_hand_pos = None
                self.dwell_s = 0.0

            if arrived or (self.reach_timeout_s > 0.0 and self.cue_elapsed_s >= self.reach_timeout_s):
                self.phase = "RETREAT"
                self.dwell_s = 0.0
                self.retreat_dwell_s = 0.0
                self.cue_elapsed_s = 0.0
                self.last_hand_pos = None
                return self.format_retreat_cue()
            return None

        # RETREAT phase: wait until all finite tracked keypoints withdraw behind retreat_x_m
        self.last_hand_pos = None
        if obs_pos is not None and obs_pos.size > 0:
            obs_arr = np.asarray(obs_pos, dtype=float).reshape(-1, 3)
            valid_mask = np.all(np.isfinite(obs_arr), axis=1)
            valid_pts = obs_arr[valid_mask] if np.any(valid_mask) else np.zeros((0, 3), dtype=float)
        else:
            valid_pts = np.zeros((0, 3), dtype=float)

        human_retreated = (valid_pts.shape[0] == 0) or (
            float(np.min(valid_pts[:, 0])) >= self.retreat_x_m
        )
        if human_retreated:
            self.retreat_dwell_s += dt_val
        else:
            self.retreat_dwell_s = 0.0

        if (self.retreat_dwell_s >= self.retreat_dwell_s_req) or (
            self.retreat_timeout_s > 0.0 and self.cue_elapsed_s >= self.retreat_timeout_s
        ):
            choices = [n for n in self.station_names if n != self.curr_target] or self.station_names
            self.curr_target = str(self.rng.choice(choices))
            self.phase = "REACH"
            self.retreat_dwell_s = 0.0
            self.dwell_s = 0.0
            self.cue_elapsed_s = 0.0
            self.last_hand_pos = None
            return self.format_reach_cue()
        return None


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

    # --- 2. Load stations and arrival thresholds from YAML ---
    prog_cfg = load_yaml(args.config)
    stations = load_stations(prog_cfg)
    tm_cfg = prog_cfg.get("task_manager", {})
    arr_kp_idx = int(tm_cfg.get("human_arrival_keypoint_index", DEFAULT_LEFT_HAND_KEYPOINT_INDEX))
    arr_max_jump = float(tm_cfg.get("human_arrival_max_jump_m", 0.35))
    arr_tol_xyz = parse_human_arrival_tol_xyz(tm_cfg)
    arr_dwell = float(tm_cfg.get("human_arrival_dwell_s", 0.30))
    retreat_x = float(tm_cfg.get("human_retreat_x_m", 0.60))
    retreat_dwell = float(tm_cfg.get("human_retreat_dwell_s", 0.30))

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
    op_display = OperatorCueDisplay(
        station_names=sorted(stations.keys()),
        enabled=(not args.no_operator_display),
        fullscreen=(not args.windowed_display),
        initial_cue="NONE",
    )

    print("\n=== Blind-Human Skeleton Recorder (UR10e MUST BE PARKED/OFF) ===")
    print("Waiting 1.0 s for ZED/RealSense skeleton topics...")
    time.sleep(1.0)
    cue_ctrl = BlindHumanCueController(
        stations=stations,
        rng=rng,
        arrival_tol_xyz_m=arr_tol_xyz,
        arrival_dwell_s=arr_dwell,
        max_jump_m=arr_max_jump,
        retreat_x_m=retreat_x,
        retreat_dwell_s=retreat_dwell,
    )
    op_display.set_cue(cue_ctrl.current_cue())
    print(f"Recording for {args.duration:.1f} s at {args.hz:.0f} Hz -> {out_path}")
    print(f"\n{cue_ctrl.format_reach_cue()}")

    # --- 4. Fixed-rate sampling loop ---
    dt = 1.0 / max(1.0, args.hz)
    t_start = time.monotonic()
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

            # Advance REACH (P1-P6) <-> RETREAT state and keep fullscreen display synchronized
            hand_p = bridge.getKeypointPositions(arr_kp_idx, max_age_sec=0.5)
            cue_msg = cue_ctrl.step(dt, obs_p, hand_p)
            op_display.set_cue(cue_ctrl.current_cue())
            if cue_msg:
                print(f"[t={t_rel:5.1f}s] {cue_msg}")

            # Sleep remainder of sampling period to maintain steady --hz cadence
            rest = dt - (time.monotonic() - loop_t)
            if rest > 0:
                time.sleep(rest)
    finally:
        # Always close display and shut down ROS bridge cleanly even on early Ctrl+C
        op_display.close()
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
