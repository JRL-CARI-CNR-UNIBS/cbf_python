"""
ROS 2 topic publisher bundle and shared CSV schemas for the Sharework HRI Validation Program.

Decouples the 500 Hz control loop from disk I/O by publishing telemetry topics
consumed by the standalone hri_logger_node (or legacy C++ TrajectoryLoggerNode):
  - test_start            (std_msgs/Bool)
  - hri_run_metadata      (std_msgs/String JSON)
  - joint_target          (sensor_msgs/JointState)
  - joint_command         (sensor_msgs/JointState)
  - joint_states          (sensor_msgs/JointState, ONLY in offline sim when no robot driver runs)
  - cbf_output            (std_msgs/Float64MultiArray)
  - human_pos_keypoints   (std_msgs/Float64MultiArray)
  - controller_status     (std_msgs/Float64MultiArray)
  - hri_episode_summary   (std_msgs/String JSON)
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence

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


STATUS_ENCODING: Dict[str, float] = {
    "FEASIBLE": 0.0,
    "UNFEASIBLE": 1.0,
    "RECOVERING": 2.0,
}


def encode_controller_status(status: str) -> float:
    """Encode controller feasibility status string into a numeric value."""
    return STATUS_ENCODING.get(str(status).upper(), 1.0)


def joint_states_header(dof: int) -> List[str]:
    cols = ["time"]
    for i in range(dof):
        cols.extend([f"joint_{i}_pos", f"joint_{i}_vel", f"joint_{i}_acceleration"])
    return cols


def reference_trajectory_header(dof: int) -> List[str]:
    cols = ["time"]
    for i in range(dof):
        cols.extend([
            f"target_joint_{i}_pos",
            f"target_joint_{i}_vel",
            f"target_joint_{i}_acceleration",
        ])
    return cols


def commanded_joints_header(dof: int) -> List[str]:
    cols = ["time"]
    for i in range(dof):
        cols.extend([
            f"cmd_joint_{i}_pos",
            f"cmd_joint_{i}_vel",
            f"cmd_joint_{i}_acceleration",
        ])
    return cols


def cbf_results_header() -> List[str]:
    return [
        "time",
        "h_min",
        "d_min",
        "trajectory_error",
        "pos_ee_x",
        "pos_ee_y",
        "pos_ee_z",
        "vel_ee_x",
        "vel_ee_y",
        "vel_ee_z",
        "v_r_min",
        "v_h_min",
        "scaling",
    ]


def human_positions_header(n_keypoints: int) -> List[str]:
    cols = ["time"]
    for i in range(n_keypoints):
        cols.extend([
            f"human_keypoint_{i}_x",
            f"human_keypoint_{i}_y",
            f"human_keypoint_{i}_z",
        ])
    return cols


def ctrl_status_header() -> List[str]:
    return ["time", "status"]


class _JsonBridgePublisher(Node):
    """Lightweight ROS 2 node publishing JSON metadata and episode summaries."""

    def __init__(self, node_name: str = "hri_json_meta_pub") -> None:
        super().__init__(node_name)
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

    def publish_metadata(self, meta: Dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(meta)
        self._pub_meta.publish(msg)

    def publish_episode(self, ep_row: Dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(ep_row)
        self._pub_ep.publish(msg)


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

            if self.publish_sim_joint_states:
                self._pub_sim_joint_states = JointTargetPublisher(
                    topic="joint_states",
                    joint_names=self.joint_names,
                    node_name="hri_sim_joint_states_pub",
                )
                self._nodes.append(self._pub_sim_joint_states)

    @staticmethod
    def _flush_bus() -> None:
        try:
            get_global_bus()._queue.join()
        except Exception:
            pass

    def start(self, metadata: Dict[str, Any]) -> None:
        """Broadcast run metadata and test_start=True so hri_logger_node opens CSVs."""
        if not self.enabled or self._closed:
            return
        if self._pub_json is not None:
            self._pub_json.publish_metadata(metadata)
        time.sleep(0.05)
        if self._pub_test_start is not None:
            self._pub_test_start.publish_once(True)
            self._flush_bus()
        time.sleep(0.15)

    def _format_human_keypoints(self, obs_pos: Optional[np.ndarray]) -> List[float]:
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
    ) -> None:
        """Publish one 500 Hz control-step telemetry packet over ROS 2 topics."""
        if not self.enabled or self._closed:
            return

        if self._pub_joint_target is not None:
            self._pub_joint_target.publish_once(t, nom_q, nom_dq, nom_ddq)
        if self._pub_joint_command is not None:
            self._pub_joint_command.publish_once(t, cmd_q, cmd_dq, cmd_ddq)
        if self._pub_sim_joint_states is not None:
            self._pub_sim_joint_states.publish_once(t, cmd_q, cmd_dq, cmd_ddq)

        if self._pub_cbf_out is not None:
            cbf_payload = [
                float(t),
                float(h_min),
                float(d_min),
                float(trajectory_error),
                float(ee_pos[0]),
                float(ee_pos[1]),
                float(ee_pos[2]),
                float(ee_vel[0]),
                float(ee_vel[1]),
                float(ee_vel[2]),
                float(vr_min),
                float(vh_min),
                float(scaling),
            ]
            self._pub_cbf_out.publish_once(t, cbf_payload)

        if self._pub_human_pos is not None:
            kp_vals = self._format_human_keypoints(obs_pos)
            self._pub_human_pos.publish_once(t, [float(t)] + kp_vals)

        if self._pub_ctrl_status is not None:
            status_code = encode_controller_status(status_str)
            self._pub_ctrl_status.publish_once(t, [float(t), float(status_code)])

    def publish_episode(self, ep_row: Optional[Dict[str, Any]]) -> None:
        """Publish a completed episode summary row as JSON."""
        if not self.enabled or self._closed or ep_row is None:
            return
        if self._pub_json is not None:
            self._pub_json.publish_episode(ep_row)

    def close(self) -> None:
        """Flush bus, publish test_start=False, and destroy publisher nodes."""
        if self._closed:
            return
        self._closed = True
        if not self.enabled:
            return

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
