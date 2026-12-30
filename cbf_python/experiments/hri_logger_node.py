"""
Standalone ROS 2 Data Logger Node for the Sharework HRI Validation Program
==========================================================================

What this script does
---------------------
Runs as an independent ROS 2 process that records real robot `/joint_states`
and all CBF controller / experiment telemetry topics to CSV files, keeping all
disk I/O completely decoupled from the 500 Hz control loop.

How it works
------------
- Subscribes to `test_start` (`Bool`, TRANSIENT_LOCAL) and `hri_run_metadata`
  (`String` JSON, TRANSIENT_LOCAL) to automatically start and stop recordings
  across consecutive experiment runs without restarting this node.
- When `test_start=True` arrives, creates a timestamped directory under
  `--output-dir` (`experiment_<1|2a-d|3>_<method_name>_<YYYYMMDD_HHMMSS>/`), saves
  `run_metadata.yaml`, and opens 8 CSV files:
    1. `joint_states_<ts>.csv`: real `/joint_states` mapped by joint name,
       timestamped with `msg.header.stamp` and finite-difference acceleration.
    2. `reference_trajectory_<ts>.csv`: nominal planner reference (`joint_target`, synced `ros_time`).
    3. `commanded_joints_<ts>.csv`: CBF-filtered command (`joint_command`, synced `ros_time`).
    4. `cbf_results_<ts>.csv`: barrier margins, dynamic uncertainty, tau*, active set, timing (`cbf_output`).
    5. `human_positions_<ts>.csv`: 3D human keypoints (`human_pos_keypoints`).
    6. `ctrl_status_<ts>.csv`: numeric feasibility status (`controller_status`).
    7. `episodes_summary_<ts>.csv`: per-episode KPIs (`hri_episode_summary`).
    8. `events_<ts>.csv`: discrete cue/retreat/redirection event markers (`hri_event`).
- When `test_start=False` arrives (or on Ctrl+C), flushes and closes all CSVs.

How to use it
-------------
Start this node in **Terminal 1** and leave it running while executing
experiments with `run_hri_validation.py` in **Terminal 2**:

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    python -m cbf_python.experiments.hri_logger_node --output-dir results
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import signal
import threading
from typing import Any, Dict, List, Optional, Sequence

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
import yaml

from cbf_python.utils.hri_data_logger import (
    EVENT_CSV_HEADER,
    STATUS_ENCODING,
    cbf_results_header,
    commanded_joints_header,
    ctrl_status_header,
    human_positions_header,
    joint_states_header,
    reference_trajectory_header,
)
from cbf_python.utils.simulation_helpers import UR10E_JOINTS
from cbf_python.utils.waypoint_task_manager import EPISODE_CSV_HEADER


EXPERIMENT_DIR_TAGS: Dict[str, str] = {
    "exp1_blind_replay": "1",
    "exp2a_disjoint": "2a",
    "exp2b_crossing": "2b",
    "exp2c_intrusion": "2c",
    "exp2d_redirection": "2d",
    "exp3_stratified_live": "3",
}


def format_run_dirname(meta: Dict[str, Any], ts_dir: str) -> str:
    """Build run folder name: experiment_<1|2a-d|3>_<method_name>_<YYYYMMDD_HHMMSS>."""
    raw_exp = str(meta.get("experiment", "")).strip().lower()
    if raw_exp in EXPERIMENT_DIR_TAGS:
        exp_tag = EXPERIMENT_DIR_TAGS[raw_exp]
    elif raw_exp:
        exp_tag = raw_exp[3:] if raw_exp.startswith("exp") else raw_exp
        exp_tag = exp_tag.lstrip("_").replace("/", "_").replace(" ", "_") or "unknown"
    else:
        exp_tag = "unknown"

    controller = str(meta.get("controller", "")).strip().lower()
    cbf_mode = str(meta.get("cbf_mode", "")).strip().lower()
    unc_mode = str(meta.get("cbf_uncertainty_mode", "dynamic")).strip().lower()
    ssm_meas = bool(meta.get("ssm_use_measured_velocity", False))

    if controller == "nominal":
        method_name = "nominal"
    elif controller == "ssm_meas_vel" or (controller == "ssm" and ssm_meas):
        method_name = "ssm_meas_vel"
    elif controller == "ssm":
        method_name = "ssm_fixed"
    elif controller == "ssm_cbf" or (controller == "optimal" and cbf_mode == "ssm_cbf"):
        method_name = "ssm_cbf"
    elif controller == "ssm_cbf_fixed" or (controller == "optimal" and cbf_mode == "ssm_cbf_fixed"):
        method_name = "ssm_cbf_fixed"
    elif controller == "optimal":
        if unc_mode == "none":
            method_name = "pred_cbf_no_unc"
        elif unc_mode == "static":
            method_name = "pred_cbf_static"
        else:
            method_name = "proposed"
    else:
        method_name = controller.replace("/", "_").replace(" ", "_") or "unknown"

    return f"experiment_{exp_tag}_{method_name}_{ts_dir}"


class HriLoggerNode(Node):
    """Standalone ROS 2 node logging Sharework HRI experiment topics to CSV."""

    def __init__(
        self,
        *,
        output_dir: Path,
        n_human_keypoints: int = 20,
        joint_names: Sequence[str] = UR10E_JOINTS,
        metadata_wait_timeout_s: float = 0.5,
    ) -> None:
        super().__init__("hri_logger_node")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.n_human_keypoints = int(n_human_keypoints)
        self.joint_names = list(joint_names)
        self.dof = len(self.joint_names)
        self._metadata_wait_timeout_s = float(metadata_wait_timeout_s)

        # Mutex protecting file handles, writers, and counters across callbacks
        self._lock = threading.Lock()
        self._active = False
        self._run_dir: Optional[Path] = None
        self._pending_meta: Dict[str, Any] = {}
        self._has_fresh_meta: bool = False
        self._last_consumed_run_id: Optional[str] = None
        self._awaiting_metadata: bool = False
        self._meta_wait_timer: Optional[Any] = None

        self._files: Dict[str, Any] = {}
        self._writers: Dict[str, Any] = {}
        self._ep_writer: Optional[csv.DictWriter] = None
        self._event_writer: Optional[csv.DictWriter] = None

        # Previous velocity & timestamp for computing joint_states finite-diff acceleration
        self._prev_js_vel: Optional[List[float]] = None
        self._prev_js_t: Optional[float] = None
        self._msg_counts: Dict[str, int] = {}

        # QoS profiles:
        # - RELIABLE + TRANSIENT_LOCAL for start/stop and metadata so late joiners catch state
        # - RELIABLE + VOLATILE for discrete episode summaries
        # - BEST_EFFORT + VOLATILE + depth=1000 for high-rate 500 Hz streams
        #   (compatible with both BEST_EFFORT sim publishers and RELIABLE robot drivers)
        qos_start = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        qos_meta = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        qos_ep = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_stream = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1000,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        # Register all topic subscriptions matching HriTopicPublisher and UR10e driver
        self.create_subscription(String, "hri_run_metadata", self._on_metadata, qos_meta)
        self.create_subscription(Bool, "test_start", self._on_test_start, qos_start)
        self.create_subscription(JointState, "joint_states", self._on_joint_states, qos_stream)
        self.create_subscription(JointState, "joint_target", self._on_joint_target, qos_stream)
        self.create_subscription(JointState, "joint_command", self._on_joint_command, qos_stream)
        self.create_subscription(Float64MultiArray, "cbf_output", self._on_cbf_output, qos_stream)
        self.create_subscription(Float64MultiArray, "human_pos_keypoints", self._on_human_pos, qos_stream)
        self.create_subscription(Float64MultiArray, "controller_status", self._on_ctrl_status, qos_stream)
        self.create_subscription(String, "hri_episode_summary", self._on_episode_summary, qos_ep)
        self.create_subscription(String, "hri_event", self._on_event, qos_ep)

        self.get_logger().info(
            f"HriLoggerNode ready. Output root: {self.output_dir} (waiting for test_start=True)"
        )

    @staticmethod
    def _stamp_sec(msg: JointState) -> float:
        """Convert ROS header.stamp to floating-point seconds."""
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9

    def _cancel_meta_wait_timer_locked(self) -> None:
        """Cancel and destroy any pending metadata wait timer (expects self._lock held)."""
        if self._meta_wait_timer is not None:
            try:
                self._meta_wait_timer.cancel()
                self.destroy_timer(self._meta_wait_timer)
            except Exception:
                pass
            self._meta_wait_timer = None

    def _open_run_files(self) -> None:
        """Create run directory, write run_metadata.yaml, and open all 8 CSV files."""
        self._cancel_meta_wait_timer_locked()
        self._awaiting_metadata = False

        ts_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
        ts_file = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

        # Build standardized folder name: experiment_<1|2a-d|3>_<method_name>_<YYYYMMDD_HHMMSS>
        meta = dict(self._pending_meta)
        run_id = meta.get("run_id")
        if run_id is not None:
            self._last_consumed_run_id = str(run_id)
        self._has_fresh_meta = False
        run_dir = self.output_dir / format_run_dirname(meta, ts_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self._run_dir = run_dir

        # Write run_metadata.yaml capturing experiment parameters and status encoding
        meta_to_write = dict(meta)
        meta_to_write.setdefault("n_human_keypoints", self.n_human_keypoints)
        meta_to_write.setdefault("status_encoding", {k: int(v) for k, v in STATUS_ENCODING.items()})
        meta_to_write["logger_opened_at"] = ts_dir
        with open(run_dir / "run_metadata.yaml", "w", encoding="utf-8") as mf:
            yaml.safe_dump(meta_to_write, mf, sort_keys=False)

        # Define filenames and headers for all 6 high-rate stream CSVs
        schemas = {
            "joint_states": (f"joint_states_{ts_file}.csv", joint_states_header(self.dof)),
            "reference_trajectory": (f"reference_trajectory_{ts_file}.csv", reference_trajectory_header(self.dof)),
            "commanded_joints": (f"commanded_joints_{ts_file}.csv", commanded_joints_header(self.dof)),
            "cbf_results": (f"cbf_results_{ts_file}.csv", cbf_results_header()),
            "human_positions": (f"human_positions_{ts_file}.csv", human_positions_header(self.n_human_keypoints)),
            "ctrl_status": (f"ctrl_status_{ts_file}.csv", ctrl_status_header()),
        }

        self._files = {}
        self._writers = {}
        for key, (fname, hdr) in schemas.items():
            f = open(run_dir / fname, "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            w.writerow(hdr)
            self._files[key] = f
            self._writers[key] = w

        # Open the 7th CSV for per-episode KPI summaries
        ep_f = open(run_dir / f"episodes_summary_{ts_file}.csv", "w", newline="", encoding="utf-8")
        self._ep_writer = csv.DictWriter(ep_f, fieldnames=EPISODE_CSV_HEADER)
        self._ep_writer.writeheader()
        self._files["episodes_summary"] = ep_f

        # Open the 8th CSV for discrete experiment event markers
        ev_f = open(run_dir / f"events_{ts_file}.csv", "w", newline="", encoding="utf-8")
        self._event_writer = csv.DictWriter(ev_f, fieldnames=EVENT_CSV_HEADER)
        self._event_writer.writeheader()
        self._files["events"] = ev_f

        # Reset finite-difference history and row counters for the new recording
        self._prev_js_vel = None
        self._prev_js_t = None
        self._msg_counts = {k: 0 for k in list(schemas.keys()) + ["episodes_summary", "events"]}
        self._active = True
        self.get_logger().info(f"Recording started -> {run_dir}")

    def close_run_files(self) -> None:
        """Flush and close any open CSV files (thread-safe)."""
        with self._lock:
            self._close_run_files_locked()

    def _close_run_files_locked(self) -> None:
        """Internal helper (expects self._lock held) to flush and close all CSV handles."""
        self._cancel_meta_wait_timer_locked()
        self._awaiting_metadata = False
        self._pending_meta = {}
        self._has_fresh_meta = False
        if not self._active and not self._files:
            return
        self._active = False
        for f in self._files.values():
            try:
                f.flush()
                f.close()
            except Exception:
                pass
        self._files.clear()
        self._writers.clear()
        self._ep_writer = None
        self._event_writer = None
        if self._run_dir is not None:
            self.get_logger().info(f"Recording stopped ({self._run_dir}) | rows={self._msg_counts}")
            self._run_dir = None

    def _on_metadata_wait_timeout(self) -> None:
        """Fallback if test_start=True arrived without fresh metadata within timeout."""
        with self._lock:
            self._cancel_meta_wait_timer_locked()
            if not self._awaiting_metadata or self._active:
                return
            self._awaiting_metadata = False
            self.get_logger().warn(
                f"No fresh hri_run_metadata received within {self._metadata_wait_timeout_s:.2f}s "
                "after test_start=True; opening run folder with current metadata."
            )
            self._open_run_files()

    # ---- ROS 2 Subscription Callbacks ----
    def _on_metadata(self, msg: String) -> None:
        """Cache JSON experiment metadata and open deferred run if awaiting metadata."""
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                with self._lock:
                    run_id = data.get("run_id")
                    if run_id is not None and str(run_id) == self._last_consumed_run_id:
                        return
                    self._pending_meta = data
                    self._has_fresh_meta = True
                    if self._awaiting_metadata and not self._active:
                        self._open_run_files()
        except Exception as exc:
            self.get_logger().warn(f"Failed to parse hri_run_metadata: {exc}")

    def _on_test_start(self, msg: Bool) -> None:
        """Open a new recording folder on True (waiting briefly for fresh metadata if absent), or flush/close on False."""
        with self._lock:
            if msg.data:
                if self._active:
                    preserved_meta = dict(self._pending_meta) if self._has_fresh_meta else None
                    self._close_run_files_locked()
                    if preserved_meta is not None:
                        self._pending_meta = preserved_meta
                        self._has_fresh_meta = True
                if self._has_fresh_meta or bool(self._pending_meta):
                    self._open_run_files()
                else:
                    self._awaiting_metadata = True
                    self._cancel_meta_wait_timer_locked()
                    self._meta_wait_timer = self.create_timer(
                        self._metadata_wait_timeout_s, self._on_metadata_wait_timeout
                    )
                    self.get_logger().info(
                        "test_start=True received before hri_run_metadata; waiting briefly for fresh metadata..."
                    )
            else:
                self._close_run_files_locked()

    def _on_joint_states(self, msg: JointState) -> None:
        """Record actual /joint_states mapped by UR10e joint name."""
        if not msg.position:
            return
        with self._lock:
            if not self._active or "joint_states" not in self._writers:
                return
            t = self._stamp_sec(msg)

            # Match joints by name so driver joint ordering differences cannot scramble columns
            if msg.name:
                name_to_idx = {n: idx for idx, n in enumerate(msg.name)}
                indices = [name_to_idx.get(jn, None) for jn in self.joint_names]
                if any(idx is None for idx in indices):
                    return
                pos = [float(msg.position[idx]) for idx in indices]  # type: ignore[index]
                vel = [float(msg.velocity[idx]) if idx < len(msg.velocity) else 0.0 for idx in indices]  # type: ignore[index]
            else:
                if len(msg.position) < self.dof:
                    return
                pos = [float(msg.position[i]) for i in range(self.dof)]
                vel = [float(msg.velocity[i]) if i < len(msg.velocity) else 0.0 for i in range(self.dof)]

            # Compute finite-difference joint acceleration from consecutive timestamps
            if self._prev_js_vel is None or self._prev_js_t is None:
                acc = [0.0] * self.dof
            else:
                dt = t - self._prev_js_t
                acc = [
                    (vel[i] - self._prev_js_vel[i]) / dt if dt > 0.0 else 0.0
                    for i in range(self.dof)
                ]

            self._prev_js_vel = list(vel)
            self._prev_js_t = t

            row: List[Any] = [f"{t:.9f}"]
            for i in range(self.dof):
                row.extend([f"{pos[i]:.9f}", f"{vel[i]:.9f}", f"{acc[i]:.9f}"])
            self._writers["joint_states"].writerow(row)
            self._msg_counts["joint_states"] += 1

    def _write_joint_traj_msg(self, key: str, msg: JointState) -> None:
        """Write a JointState message (position, velocity, effort=acc) to a CSV writer."""
        if len(msg.position) < self.dof:
            return
        with self._lock:
            if not self._active or key not in self._writers:
                return
            t = self._stamp_sec(msg)
            row: List[Any] = [f"{t:.9f}"]
            for i in range(self.dof):
                p = float(msg.position[i])
                v = float(msg.velocity[i]) if i < len(msg.velocity) else 0.0
                e = float(msg.effort[i]) if i < len(msg.effort) else 0.0
                row.extend([f"{p:.9f}", f"{v:.9f}", f"{e:.9f}"])
            self._writers[key].writerow(row)
            self._msg_counts[key] += 1

    def _on_joint_target(self, msg: JointState) -> None:
        """Record nominal planner reference trajectory."""
        self._write_joint_traj_msg("reference_trajectory", msg)

    def _on_joint_command(self, msg: JointState) -> None:
        """Record CBF-filtered joint command."""
        self._write_joint_traj_msg("commanded_joints", msg)

    def _write_array_msg(self, key: str, msg: Float64MultiArray) -> None:
        """Write a Float64MultiArray telemetry packet verbatim as a CSV row."""
        if not msg.data:
            return
        with self._lock:
            if not self._active or key not in self._writers:
                return
            self._writers[key].writerow([f"{float(v):.9f}" for v in msg.data])
            self._msg_counts[key] += 1

    def _on_cbf_output(self, msg: Float64MultiArray) -> None:
        self._write_array_msg("cbf_results", msg)

    def _on_human_pos(self, msg: Float64MultiArray) -> None:
        self._write_array_msg("human_positions", msg)

    def _on_ctrl_status(self, msg: Float64MultiArray) -> None:
        self._write_array_msg("ctrl_status", msg)

    def _on_episode_summary(self, msg: String) -> None:
        """Append a completed or truncated episode summary row to episodes_summary CSV."""
        try:
            row = json.loads(msg.data)
        except Exception:
            return
        with self._lock:
            if not self._active or self._ep_writer is None:
                return
            filtered = {k: row.get(k, "") for k in EPISODE_CSV_HEADER}
            self._ep_writer.writerow(filtered)
            self._msg_counts["episodes_summary"] += 1

    def _on_event(self, msg: String) -> None:
        """Append a discrete experiment event marker row to events CSV."""
        try:
            row = json.loads(msg.data)
        except Exception:
            return
        with self._lock:
            if not self._active or self._event_writer is None:
                return
            filtered = {k: row.get(k, "") for k in EVENT_CSV_HEADER}
            self._event_writer.writerow(filtered)
            self._msg_counts["events"] += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone ROS 2 logger node for Sharework HRI experiments.")
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Root output directory for timestamped experiment folders.",
    )
    parser.add_argument("--n-human-keypoints", type=int, default=20, help="Number of human 3D keypoints to log.")
    parser.add_argument(
        "--joint-names",
        nargs="+",
        default=list(UR10E_JOINTS),
        help="Ordered robot joint names to extract from /joint_states.",
    )
    args = parser.parse_args()

    # Initialize ROS 2 and launch the standalone logger node
    rclpy.init()
    node = HriLoggerNode(
        output_dir=Path(args.output_dir),
        n_human_keypoints=args.n_human_keypoints,
        joint_names=args.joint_names,
    )

    def _sigint(_signum: int, _frame: Any) -> None:
        # Flush open CSVs immediately before interrupting rclpy.spin
        node.close_run_files()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close_run_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
