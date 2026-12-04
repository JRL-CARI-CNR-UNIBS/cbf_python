"""
Standalone ROS 2 data logger node for the Sharework HRI Validation Program.

Subscribes to robot state (/joint_states), controller outputs, and experiment
metadata/episodes, writing all 7 CSV files + run_metadata.yaml into a
timestamped directory whenever test_start=True is received and closing them
cleanly when test_start=False is received.

Files written per run (<output_dir>/<run_label>_<YYYYMMDD_HHMMSS>/):
  - run_metadata.yaml
  - joint_states_<ts>.csv         (real /joint_states by name, msg.header.stamp)
  - reference_trajectory_<ts>.csv (from joint_target)
  - commanded_joints_<ts>.csv     (from joint_command)
  - cbf_results_<ts>.csv          (from cbf_output)
  - human_positions_<ts>.csv      (from human_pos_keypoints)
  - ctrl_status_<ts>.csv          (from controller_status)
  - episodes_summary_<ts>.csv     (from hri_episode_summary)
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


class HriLoggerNode(Node):
    """Standalone ROS 2 node logging Sharework HRI experiment topics to CSV."""

    def __init__(
        self,
        *,
        output_dir: Path,
        n_human_keypoints: int = 20,
        joint_names: Sequence[str] = UR10E_JOINTS,
    ) -> None:
        super().__init__("hri_logger_node")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.n_human_keypoints = int(n_human_keypoints)
        self.joint_names = list(joint_names)
        self.dof = len(self.joint_names)

        self._lock = threading.Lock()
        self._active = False
        self._run_dir: Optional[Path] = None
        self._pending_meta: Dict[str, Any] = {}

        self._files: Dict[str, Any] = {}
        self._writers: Dict[str, Any] = {}
        self._ep_writer: Optional[csv.DictWriter] = None

        self._prev_js_vel: Optional[List[float]] = None
        self._prev_js_t: Optional[float] = None
        self._msg_counts: Dict[str, int] = {}

        # QoS profiles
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

        self.create_subscription(String, "hri_run_metadata", self._on_metadata, qos_meta)
        self.create_subscription(Bool, "test_start", self._on_test_start, qos_start)
        self.create_subscription(JointState, "joint_states", self._on_joint_states, qos_stream)
        self.create_subscription(JointState, "joint_target", self._on_joint_target, qos_stream)
        self.create_subscription(JointState, "joint_command", self._on_joint_command, qos_stream)
        self.create_subscription(Float64MultiArray, "cbf_output", self._on_cbf_output, qos_stream)
        self.create_subscription(Float64MultiArray, "human_pos_keypoints", self._on_human_pos, qos_stream)
        self.create_subscription(Float64MultiArray, "controller_status", self._on_ctrl_status, qos_stream)
        self.create_subscription(String, "hri_episode_summary", self._on_episode_summary, qos_ep)

        self.get_logger().info(
            f"HriLoggerNode ready. Output root: {self.output_dir} (waiting for test_start=True)"
        )

    @staticmethod
    def _stamp_sec(msg: JointState) -> float:
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9

    def _open_run_files(self) -> None:
        ts_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
        ts_file = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

        meta = dict(self._pending_meta)
        if "experiment" in meta:
            mode_tag = "live" if meta.get("use_bridge", False) else "sim"
            label = f"{meta['experiment']}_{meta.get('controller', 'ctrl')}_{mode_tag}"
        else:
            label = "run"

        run_dir = self.output_dir / f"{label}_{ts_dir}"
        run_dir.mkdir(parents=True, exist_ok=True)
        self._run_dir = run_dir

        meta_to_write = dict(meta)
        meta_to_write.setdefault("n_human_keypoints", self.n_human_keypoints)
        meta_to_write.setdefault("status_encoding", {k: int(v) for k, v in STATUS_ENCODING.items()})
        meta_to_write["logger_opened_at"] = ts_dir
        with open(run_dir / "run_metadata.yaml", "w", encoding="utf-8") as mf:
            yaml.safe_dump(meta_to_write, mf, sort_keys=False)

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

        ep_f = open(run_dir / f"episodes_summary_{ts_file}.csv", "w", newline="", encoding="utf-8")
        self._ep_writer = csv.DictWriter(ep_f, fieldnames=EPISODE_CSV_HEADER)
        self._ep_writer.writeheader()
        self._files["episodes_summary"] = ep_f

        self._prev_js_vel = None
        self._prev_js_t = None
        self._msg_counts = {k: 0 for k in list(schemas.keys()) + ["episodes_summary"]}
        self._active = True
        self.get_logger().info(f"Recording started -> {run_dir}")

    def close_run_files(self) -> None:
        """Flush and close any open CSV files."""
        with self._lock:
            self._close_run_files_locked()

    def _close_run_files_locked(self) -> None:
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
        if self._run_dir is not None:
            self.get_logger().info(f"Recording stopped ({self._run_dir}) | rows={self._msg_counts}")
            self._run_dir = None

    # ---- Callbacks ----
    def _on_metadata(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                with self._lock:
                    self._pending_meta = data
        except Exception as exc:
            self.get_logger().warn(f"Failed to parse hri_run_metadata: {exc}")

    def _on_test_start(self, msg: Bool) -> None:
        with self._lock:
            if msg.data:
                if self._active:
                    self._close_run_files_locked()
                self._open_run_files()
            else:
                self._close_run_files_locked()

    def _on_joint_states(self, msg: JointState) -> None:
        if not msg.position:
            return
        with self._lock:
            if not self._active or "joint_states" not in self._writers:
                return
            t = self._stamp_sec(msg)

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
        self._write_joint_traj_msg("reference_trajectory", msg)

    def _on_joint_command(self, msg: JointState) -> None:
        self._write_joint_traj_msg("commanded_joints", msg)

    def _write_array_msg(self, key: str, msg: Float64MultiArray) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone ROS 2 logger node for Sharework HRI experiments.")
    parser.add_argument(
        "--output-dir",
        default="results/hri_validation_program",
        help="Root output directory for timestamped test folders.",
    )
    parser.add_argument("--n-human-keypoints", type=int, default=20, help="Number of human 3D keypoints to log.")
    parser.add_argument(
        "--joint-names",
        nargs="+",
        default=list(UR10E_JOINTS),
        help="Ordered robot joint names to extract from /joint_states.",
    )
    args = parser.parse_args()

    rclpy.init()
    node = HriLoggerNode(
        output_dir=Path(args.output_dir),
        n_human_keypoints=args.n_human_keypoints,
        joint_names=args.joint_names,
    )

    def _sigint(_signum: int, _frame: Any) -> None:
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
