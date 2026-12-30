"""
ROS 2 Telemetry Publisher Bundle & Shared CSV Schemas for HRI Validation
=======================================================================

What this module does
---------------------
Provides the ROS 2 topic publisher (`HriTopicPublisher`) and shared CSV column
header definitions used by both `run_hri_validation.py` and the standalone
`hri_logger_node.py`. By publishing telemetry over ROS 2 topics rather than
writing files inside the control loop, the 500 Hz controller never blocks on
disk I/O.

How it works
------------
- Defines the exact CSV column schemas matching the legacy C++
  `TrajectoryLoggerNode` (`joint_states`, `reference_trajectory`, `cbf_results`,
  `human_positions`, `ctrl_status`) plus `commanded_joints`.
- Encodes controller status strings (`FEASIBLE`, `UNFEASIBLE`, `RECOVERING`) as
  numeric values (`0.0`, `1.0`, `2.0`) for `Float64MultiArray` logging.
- `HriTopicPublisher` wraps `TestStartPublisher`, `JointTargetPublisher`, and
  `DoubleArrayPublisher` (all running on the background `_AsyncPublishBus`) plus
  a reliable JSON node for `hri_run_metadata` and `hri_episode_summary`.
- When `publish_sim_joint_states=True` (offline `--sim` / `exp1` only), it also
  publishes simulated robot states on `/joint_states`; in live hardware runs,
  it leaves `/joint_states` untouched so the logger records the real UR10e driver.

How to use it
-------------
Used internally by `run_hri_validation.py` and `hri_logger_node.py`:

    from cbf_python.utils.hri_data_logger import HriTopicPublisher

    pub = HriTopicPublisher(
        joint_names=UR10E_JOINTS,
        n_human_keypoints=20,
        publish_sim_joint_states=(not use_bridge),
        enabled=True,
    )
    pub.start(run_metadata)
    # inside 500 Hz loop:
    pub.publish_step(...)
    # on episode completion & shutdown:
    pub.publish_episode(ep_row)
    pub.close()
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence
import uuid

import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from cbf_python.utils.publishers import (
    DoubleArrayPublisher,
    JointTargetPublisher,
    TestStartPublisher,
    get_global_bus,
)


# Numeric mapping stored in ctrl_status_<ts>.csv and run_metadata.yaml
STATUS_ENCODING: Dict[str, float] = {
    "FEASIBLE": 0.0,
    "UNFEASIBLE": 1.0,
    "RECOVERING": 2.0,
}


def encode_controller_status(status: str) -> float:
    """Encode controller feasibility status string into a numeric value."""
    return STATUS_ENCODING.get(str(status).upper(), 1.0)


def joint_states_header(dof: int) -> List[str]:
    """Column header for actual robot /joint_states (19 cols for 6-DoF)."""
    cols = ["time"]
    for i in range(dof):
        cols.extend([f"joint_{i}_pos", f"joint_{i}_vel", f"joint_{i}_acceleration"])
    return cols


def reference_trajectory_header(dof: int) -> List[str]:
    """Column header for nominal planner reference joint_target (19 cols)."""
    cols = ["time"]
    for i in range(dof):
        cols.extend([
            f"target_joint_{i}_pos",
            f"target_joint_{i}_vel",
            f"target_joint_{i}_acceleration",
        ])
    return cols


def commanded_joints_header(dof: int) -> List[str]:
    """Column header for CBF-filtered joint_command (19 cols)."""
    cols = ["time"]
    for i in range(dof):
        cols.extend([
            f"cmd_joint_{i}_pos",
            f"cmd_joint_{i}_vel",
            f"cmd_joint_{i}_acceleration",
        ])
    return cols


EVENT_CSV_HEADER: List[str] = [
    "time",
    "ros_time",
    "event_type",
    "r_start",
    "r_goal",
    "h_goal",
    "human_phase",
    "detail",
]


def cbf_results_header() -> List[str]:
    """Column header for cbf_results.csv with full barrier, uncertainty, and timing telemetry (28 cols)."""
    return [
        "time",
        "ros_time",
        "h_min",
        "d_min",
        "d_true_min",
        "robust_margin",
        "tau_star",
        "tau_branch_id",
        "trajectory_error",
        "cart_traj_error",
        "max_tube_ratio",
        "pos_ee_x",
        "pos_ee_y",
        "pos_ee_z",
        "vel_ee_x",
        "vel_ee_y",
        "vel_ee_z",
        "v_r_min",
        "v_h_min",
        "a_h_min",
        "scaling",
        "cbf_active",
        "cbf_dual_max",
        "crit_seg_idx",
        "crit_kp_idx",
        "qp_solve_ms",
        "loop_total_ms",
        "deadline_missed",
    ]


def human_positions_header(n_keypoints: int) -> List[str]:
    """Column header for 3D skeleton keypoints (62 cols for 20 keypoints: time, ros_time, xyz...)."""
    cols = ["time", "ros_time"]
    for i in range(n_keypoints):
        cols.extend([
            f"human_keypoint_{i}_x",
            f"human_keypoint_{i}_y",
            f"human_keypoint_{i}_z",
        ])
    return cols


def ctrl_status_header() -> List[str]:
    """Column header for numeric controller status (3 cols)."""
    return ["time", "ros_time", "status"]


class _JsonBridgePublisher(Node):
    """Lightweight ROS 2 node publishing JSON metadata and episode summaries."""

    def __init__(self, node_name: str = "hri_json_meta_pub") -> None:
        super().__init__(node_name)
        # TRANSIENT_LOCAL ensures metadata arrives even if logger matches slightly late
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
        self._pub_meta = self.create_publisher(String, "hri_run_metadata", qos_meta)
        self._pub_ep = self.create_publisher(String, "hri_episode_summary", qos_ep)
        self._pub_event = self.create_publisher(String, "hri_event", qos_ep)

    def has_metadata_subscriber(self) -> bool:
        return self._pub_meta.get_subscription_count() > 0

    def publish_metadata(self, meta: Dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(meta)
        self._pub_meta.publish(msg)

    def publish_episode(self, ep_row: Dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(ep_row)
        self._pub_ep.publish(msg)

    def publish_event(self, event_row: Dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(event_row)
        self._pub_event.publish(msg)


class HriTopicPublisher:
    """Publishes 500 Hz controller & experiment topics for the standalone hri_logger_node."""

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        n_human_keypoints: int = 20,
        publish_sim_joint_states: bool = False,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.joint_names = list(joint_names)
        self.n_human_keypoints = int(n_human_keypoints)
        self.publish_sim_joint_states = bool(publish_sim_joint_states)
        self._closed = False

        self._nodes: List[Any] = []
        self._pub_test_start: Optional[TestStartPublisher] = None
        self._pub_joint_target: Optional[JointTargetPublisher] = None
        self._pub_joint_command: Optional[JointTargetPublisher] = None
        self._pub_sim_joint_states: Optional[JointTargetPublisher] = None
        self._pub_cbf_out: Optional[DoubleArrayPublisher] = None
        self._pub_human_pos: Optional[DoubleArrayPublisher] = None
        self._pub_ctrl_status: Optional[DoubleArrayPublisher] = None
        self._pub_json: Optional[_JsonBridgePublisher] = None

        if self.enabled:
            self._pub_test_start = TestStartPublisher(
                topic="test_start", node_name="hri_test_start_pub"
            )
            self._pub_joint_target = JointTargetPublisher(
                topic="joint_target",
                joint_names=self.joint_names,
                node_name="hri_joint_target_pub",
            )
            self._pub_joint_command = JointTargetPublisher(
                topic="joint_command",
                joint_names=self.joint_names,
                node_name="hri_joint_command_pub",
            )
            self._pub_cbf_out = DoubleArrayPublisher(
                topic="cbf_output", node_name="hri_cbf_output_pub"
            )
            self._pub_human_pos = DoubleArrayPublisher(
                topic="human_pos_keypoints", node_name="hri_human_pos_pub"
            )
            self._pub_ctrl_status = DoubleArrayPublisher(
                topic="controller_status", node_name="hri_ctrl_status_pub"
            )
            self._pub_json = _JsonBridgePublisher()

            self._nodes = [
                self._pub_test_start,
                self._pub_joint_target,
                self._pub_joint_command,
                self._pub_cbf_out,
                self._pub_human_pos,
                self._pub_ctrl_status,
                self._pub_json,
            ]

            # Only publish /joint_states in offline simulation; live runs use real robot driver
            if self.publish_sim_joint_states:
                self._pub_sim_joint_states = JointTargetPublisher(
                    topic="joint_states",
                    joint_names=self.joint_names,
                    node_name="hri_sim_joint_states_pub",
                )
                self._nodes.append(self._pub_sim_joint_states)

    @staticmethod
    def _flush_bus() -> None:
        """Block briefly until the async publisher worker drains queued messages."""
        try:
            get_global_bus()._queue.join()
        except Exception:
            pass

    def start(self, metadata: Dict[str, Any]) -> None:
        """Broadcast run metadata and test_start=True so hri_logger_node opens CSVs."""
        if not self.enabled or self._closed:
            return
        meta_payload = dict(metadata)
        meta_payload.setdefault("run_id", f"{time.time_ns()}_{uuid.uuid4().hex[:8]}")
        if self._pub_json is not None:
            deadline = time.monotonic() + 0.5
            while not self._pub_json.has_metadata_subscriber() and time.monotonic() < deadline:
                time.sleep(0.02)
            self._pub_json.publish_metadata(meta_payload)
        # Allow reliable metadata to arrive before test_start=True triggers folder creation
        time.sleep(0.15)
        if self._pub_test_start is not None:
            self._pub_test_start.publish_once(True)
            self._flush_bus()
        time.sleep(0.15)

    def _format_human_keypoints(self, obs_pos: Optional[np.ndarray]) -> List[float]:
        """Pad or truncate obstacle keypoints to a fixed 3*n_human_keypoints list."""
        out: List[float] = []
        n_rows = 0 if obs_pos is None else int(obs_pos.shape[0]) if obs_pos.ndim == 2 else 0
        for i in range(self.n_human_keypoints):
            if i < n_rows:
                pt = obs_pos[i]
                out.extend([float(pt[0]), float(pt[1]), float(pt[2])])
            else:
                out.extend([math.nan, math.nan, math.nan])
        return out

    def publish_step(
        self,
        *,
        t: float,
        cmd_q: np.ndarray,
        cmd_dq: np.ndarray,
        cmd_ddq: np.ndarray,
        nom_q: np.ndarray,
        nom_dq: np.ndarray,
        nom_ddq: np.ndarray,
        h_min: float,
        d_min: float,
        trajectory_error: float,
        ee_pos: np.ndarray,
        ee_vel: np.ndarray,
        vr_min: float,
        vh_min: float,
        scaling: float,
        obs_pos: Optional[np.ndarray],
        status_str: str,
        ros_time: Optional[float] = None,
        d_true_min: float = 0.0,
        robust_margin: float = 0.0,
        tau_star: float = 0.0,
        tau_branch_id: int = -1,
        cart_traj_error: float = 0.0,
        max_tube_ratio: float = 0.0,
        ah_min: float = 0.0,
        cbf_active: float = 0.0,
        cbf_dual_max: float = 0.0,
        crit_seg_idx: int = -1,
        crit_kp_idx: int = -1,
        qp_solve_ms: float = 0.0,
        loop_total_ms: float = 0.0,
        deadline_missed: float = 0.0,
    ) -> None:
        """Publish one 500 Hz control-step telemetry packet over ROS 2 topics."""
        if not self.enabled or self._closed:
            return

        rt = float(t if ros_time is None else ros_time)

        # Stamp JointState topics with synchronized ROS clock time so real /joint_states aligns 1-to-1
        if self._pub_joint_target is not None:
            self._pub_joint_target.publish_once(rt, nom_q, nom_dq, nom_ddq)
        if self._pub_joint_command is not None:
            self._pub_joint_command.publish_once(rt, cmd_q, cmd_dq, cmd_ddq)
        if self._pub_sim_joint_states is not None:
            self._pub_sim_joint_states.publish_once(rt, cmd_q, cmd_dq, cmd_ddq)

        # DoubleArrayPublisher sends data verbatim, so prepend [time, ros_time] to each payload
        if self._pub_cbf_out is not None:
            cbf_payload = [
                float(t),
                rt,
                float(h_min),
                float(d_min),
                float(d_true_min),
                float(robust_margin),
                float(tau_star),
                float(tau_branch_id),
                float(trajectory_error),
                float(cart_traj_error),
                float(max_tube_ratio),
                float(ee_pos[0]),
                float(ee_pos[1]),
                float(ee_pos[2]),
                float(ee_vel[0]),
                float(ee_vel[1]),
                float(ee_vel[2]),
                float(vr_min),
                float(vh_min),
                float(ah_min),
                float(scaling),
                float(cbf_active),
                float(cbf_dual_max),
                float(crit_seg_idx),
                float(crit_kp_idx),
                float(qp_solve_ms),
                float(loop_total_ms),
                float(deadline_missed),
            ]
            self._pub_cbf_out.publish_once(rt, cbf_payload)

        if self._pub_human_pos is not None:
            kp_vals = self._format_human_keypoints(obs_pos)
            self._pub_human_pos.publish_once(rt, [float(t), rt] + kp_vals)

        if self._pub_ctrl_status is not None:
            status_code = encode_controller_status(status_str)
            self._pub_ctrl_status.publish_once(rt, [float(t), rt, float(status_code)])

    def publish_episode(self, ep_row: Optional[Dict[str, Any]]) -> None:
        """Publish a completed episode summary row as JSON."""
        if not self.enabled or self._closed or ep_row is None:
            return
        if self._pub_json is not None:
            self._pub_json.publish_episode(ep_row)

    def publish_event(self, event_row: Optional[Dict[str, Any]]) -> None:
        """Publish a discrete experiment event marker row as JSON."""
        if not self.enabled or self._closed or event_row is None:
            return
        if self._pub_json is not None:
            self._pub_json.publish_event(event_row)

    def close(self) -> None:
        """Flush bus, publish test_start=False, and destroy publisher nodes."""
        if self._closed:
            return
        self._closed = True
        if not self.enabled:
            return

        # Drain step/episode queues before emitting test_start=False so nothing is dropped
        self._flush_bus()
        time.sleep(0.05)
        if self._pub_test_start is not None:
            self._pub_test_start.publish_once(False)
            self._flush_bus()
        time.sleep(0.10)

        for node in self._nodes:
            try:
                node.destroy_node()
            except Exception:
                pass
        self._nodes.clear()
