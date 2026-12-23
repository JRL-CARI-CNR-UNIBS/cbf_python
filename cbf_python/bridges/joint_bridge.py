"""
ROS 2 JointState and ForwardPosition command bridge with TF obstacle integration.
"""

from __future__ import annotations
import math
import threading
import time
from typing import Iterable, List, Optional, Dict, Tuple
from functools import partial

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseArray
from tf2_ros import Buffer, TransformListener

from controller_manager_msgs.srv import ListControllers, SwitchController
from builtin_interfaces.msg import Duration as MsgDuration

try:
    from zed_skeleton_kinematics_msgs.msg import ObjectsKinematicsStamped
    HAS_ZED_KINEMATICS = True
except ImportError:
    HAS_ZED_KINEMATICS = False

from cbf_python.bridges.base_bridge import BaseCommandBridgeABC


class JointStateCommandBridge(Node, BaseCommandBridgeABC):
    """Bridge node connecting ROS 2 joint states, controller commands, and TF obstacle tracking."""

    def __init__(
        self,
        ordered_joint_names: Iterable[str],
        *,
        threshold: float = 0.05,
        node_name: str = "joint_state_command_bridge",
        joint_states_topic: str = "/joint_states",
        command_topic: str = "/forward_position_controller/commands",
        obstacles_topics: Iterable[str] = ("/rs1/poses", "/rs2/poses"),
        kinematics_topics: Iterable[str] = ("/zed/zed_node/body_trk/skeletons_kinematics",),
        excluded_kp_indices: Iterable[int] = (8, 9, 10, 11, 12, 13),
        min_obstacle_z: Optional[float] = 0.85,
        start_executor: bool = True,
    ) -> None:
        try:
            rclpy.get_default_context()
            if not rclpy.ok():
                rclpy.init()
        except Exception:
            try:
                rclpy.init()
            except Exception:
                pass

        Node.__init__(self, node_name)
        BaseCommandBridgeABC.__init__(self, ordered_joint_names, threshold=threshold)

        self._pub = self.create_publisher(Float64MultiArray, command_topic, 10)
        self._sub = self.create_subscription(
            JointState, joint_states_topic, self._on_joint_state_ros, qos_profile_sensor_data
        )

        self._tf_buffer: Buffer = Buffer()
        self._tf_listener: TransformListener = TransformListener(self._tf_buffer, self, spin_thread=False)
        self._frame_to_world_cache: Dict[str, np.ndarray] = {}
        self._last_tf_warn_time: Dict[str, float] = {}

        self.obstacles_: Dict[str, List[np.ndarray]] = {}
        self._obstacles_last_recv_: Dict[str, rclpy.time.Time] = {}
        self._poses_lock = threading.Lock()

        self.kinematics_: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.kinematics_kp_indices_: Dict[str, np.ndarray] = {}
        self._kin_last_recv_: Dict[str, rclpy.time.Time] = {}
        self._excluded_kp_indices = frozenset(int(i) for i in excluded_kp_indices)
        self._min_obstacle_z: Optional[float] = float(min_obstacle_z) if min_obstacle_z is not None else None

        self._poses_subs = []
        for topic in obstacles_topics:
            topic = str(topic)
            cb = partial(self._on_pose_array, topic_name=topic)
            sub = self.create_subscription(PoseArray, topic, cb, qos_profile_sensor_data)
            self._poses_subs.append(sub)
            self.obstacles_[topic] = []
            try:
                self._obstacles_last_recv_[topic] = rclpy.time.Time(seconds=0, nanoseconds=0)
            except Exception:
                self._obstacles_last_recv_[topic] = rclpy.time.Time()

        self._kin_subs = []
        if HAS_ZED_KINEMATICS:
            for topic in kinematics_topics:
                topic = str(topic)
                cb = partial(self._on_objects_kinematics, topic_name=topic)
                sub = self.create_subscription(ObjectsKinematicsStamped, topic, cb, qos_profile_sensor_data)
                self._kin_subs.append(sub)
                self.kinematics_[topic] = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
                self.kinematics_kp_indices_[topic] = np.zeros((0,), dtype=int)
                try:
                    self._kin_last_recv_[topic] = rclpy.time.Time(seconds=0, nanoseconds=0)
                except Exception:
                    self._kin_last_recv_[topic] = rclpy.time.Time()

        self._kin_buffers: Dict[str, Dict[str, np.ndarray]] = {}
        for topic in kinematics_topics:
            topic = str(topic)
            self._kin_buffers[topic] = {
                "pos": np.empty((0, 3), dtype=float),
                "vel": np.empty((0, 3), dtype=float),
                "acc": np.empty((0, 3), dtype=float),
                "kp_idx": np.empty((0,), dtype=int),
            }

        self._executor: Optional[SingleThreadedExecutor] = None
        self._spin_thread: Optional[threading.Thread] = None
        if start_executor:
            self._executor = SingleThreadedExecutor()
            self._executor.add_node(self)
            self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
            self._spin_thread.start()

    def _do_publish(self, q: np.ndarray) -> None:
        msg = Float64MultiArray()
        msg.data = [float(x) for x in q]
        self._pub.publish(msg)

    def _on_joint_state_ros(self, msg: JointState) -> None:
        self.map_joint_state(
            msg.name,
            msg.position,
            msg.velocity if len(msg.velocity) else None,
            msg.effort if len(msg.effort) else None,
        )

    def _on_pose_array(self, msg: PoseArray, topic_name: str) -> None:
        frame_id = msg.header.frame_id or "world"
        stamp = msg.header.stamp
        T_fw = self._get_transform_matrix_to_world(frame_id, stamp)
        new_poses: List[np.ndarray] = []

        if T_fw is None:
            R = np.eye(3)
            p = np.zeros(3)
        else:
            R = T_fw[:3, :3]
            p = T_fw[:3, 3]

        for pose in msg.poses:
            p_local = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
            p_world = R @ p_local + p
            new_poses.append(p_world)

        with self._poses_lock:
            self.obstacles_[topic_name] = new_poses
            self._obstacles_last_recv_[topic_name] = self.get_clock().now()

    @staticmethod
    def _extract_xyz(elem: Any) -> Optional[Tuple[float, float, float]]:
        """Extract an (x, y, z) tuple from a Keypoint3D (.kp), Point (.x/.y/.z), or sequence."""
        if elem is None:
            return None
        if hasattr(elem, "kp"):
            kp = elem.kp
            if kp is not None and len(kp) >= 3:
                return (float(kp[0]), float(kp[1]), float(kp[2]))
            return None
        if hasattr(elem, "x") and hasattr(elem, "y") and hasattr(elem, "z"):
            return (float(elem.x), float(elem.y), float(elem.z))
        if isinstance(elem, (list, tuple, np.ndarray)) and len(elem) >= 3:
            return (float(elem[0]), float(elem[1]), float(elem[2]))
        return None

    def _on_objects_kinematics(self, msg: Any, topic_name: str) -> None:
        frame_id = msg.header.frame_id or "world"
        stamp = msg.header.stamp
        if frame_id == "world":
            R = np.eye(3)
            p = np.zeros(3)
        else:
            T_fw = self._get_transform_matrix_to_world(frame_id, stamp)
            if T_fw is None:
                R = np.eye(3)
                p = np.zeros(3)
            else:
                R = T_fw[:3, :3]
                p = T_fw[:3, 3]

        total_kps = 0
        for obj in msg.objects:
            inner = getattr(obj, "object", None)
            sk = getattr(inner, "skeleton_3d", None) if inner is not None else None
            sk_kps = getattr(sk, "keypoints", None) if sk is not None else None
            if sk_kps is not None and len(sk_kps) > 0:
                if getattr(inner, "skeleton_available", True):
                    total_kps += len(sk_kps)
            else:
                kps = getattr(obj, "keypoints_kinematics", None)
                if kps:
                    total_kps += len(kps)

        buf = self._kin_buffers.get(topic_name)
        if buf is None or buf["pos"].shape[0] < total_kps:
            buf = {
                "pos": np.empty((total_kps, 3), dtype=float),
                "vel": np.empty((total_kps, 3), dtype=float),
                "acc": np.empty((total_kps, 3), dtype=float),
                "kp_idx": np.empty((total_kps,), dtype=int),
            }
            self._kin_buffers[topic_name] = buf

        pos_buf = buf["pos"]
        vel_buf = buf["vel"]
        acc_buf = buf["acc"]
        kp_idx_buf = buf["kp_idx"]
        excluded_kps = getattr(self, "_excluded_kp_indices", frozenset((8, 9, 10, 11, 12, 13)))
        min_z = getattr(self, "_min_obstacle_z", 0.85)
        k_valid = 0

        for obj in msg.objects:
            inner = getattr(obj, "object", None)
            sk = getattr(inner, "skeleton_3d", None) if inner is not None else None
            sk_kps = getattr(sk, "keypoints", None) if sk is not None else None

            if sk_kps is not None and len(sk_kps) > 0:
                if not getattr(inner, "skeleton_available", True):
                    continue
                vel_list = getattr(obj, "keypoint_velocities", None)
                if vel_list is None:
                    vel_list = ()
                acc_list = getattr(obj, "keypoint_accelerations", None)
                if acc_list is None:
                    acc_list = ()

                for kp_idx, kp_pos in enumerate(sk_kps):
                    if kp_idx in excluded_kps:
                        continue
                    pos_xyz = self._extract_xyz(kp_pos)
                    if pos_xyz is None:
                        continue
                    px, py, pz = pos_xyz
                    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                        continue
                    if abs(px) < 1e-12 and abs(py) < 1e-12 and abs(pz) < 1e-12:
                        continue

                    pw = R @ np.array([px, py, pz]) + p
                    if min_z is not None and pw[2] < min_z:
                        continue

                    vel_xyz = self._extract_xyz(vel_list[kp_idx]) if kp_idx < len(vel_list) else None
                    if vel_xyz is not None:
                        vx, vy, vz = vel_xyz
                        vx = vx if math.isfinite(vx) else 0.0
                        vy = vy if math.isfinite(vy) else 0.0
                        vz = vz if math.isfinite(vz) else 0.0
                    else:
                        vx, vy, vz = 0.0, 0.0, 0.0

                    acc_xyz = self._extract_xyz(acc_list[kp_idx]) if kp_idx < len(acc_list) else None
                    if acc_xyz is not None:
                        ax, ay, az = acc_xyz
                        ax = ax if math.isfinite(ax) else 0.0
                        ay = ay if math.isfinite(ay) else 0.0
                        az = az if math.isfinite(az) else 0.0
                    else:
                        ax, ay, az = 0.0, 0.0, 0.0

                    pos_buf[k_valid] = pw
                    vel_buf[k_valid] = R @ np.array([vx, vy, vz])
                    acc_buf[k_valid] = R @ np.array([ax, ay, az])
                    kp_idx_buf[k_valid] = kp_idx
                    k_valid += 1
                continue

            # Legacy / mock schema: obj.keypoints_kinematics with .position/.velocity/.acceleration
            kps = getattr(obj, "keypoints_kinematics", None)
            if not kps:
                continue
            for kp_idx, kp in enumerate(kps):
                if kp_idx in excluded_kps:
                    continue
                pos_local = getattr(kp, "position", None)
                if pos_local is None:
                    continue
                px = float(getattr(pos_local, "x", 0.0))
                py = float(getattr(pos_local, "y", 0.0))
                pz = float(getattr(pos_local, "z", 0.0))
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                    continue
                if px == 0.0 and py == 0.0 and pz == 0.0:
                    continue

                pw = R @ np.array([px, py, pz]) + p
                if min_z is not None and pw[2] < min_z:
                    continue

                vel_local = getattr(kp, "velocity", None)
                vx = float(getattr(vel_local, "x", 0.0)) if vel_local is not None else 0.0
                vy = float(getattr(vel_local, "y", 0.0)) if vel_local is not None else 0.0
                vz = float(getattr(vel_local, "z", 0.0)) if vel_local is not None else 0.0

                acc_local = getattr(kp, "acceleration", None)
                ax = float(getattr(acc_local, "x", 0.0)) if acc_local is not None else 0.0
                ay = float(getattr(acc_local, "y", 0.0)) if acc_local is not None else 0.0
                az = float(getattr(acc_local, "z", 0.0)) if acc_local is not None else 0.0

                vw = R @ np.array([vx, vy, vz])
                aw = R @ np.array([ax, ay, az])

                pos_buf[k_valid] = pw
                vel_buf[k_valid] = vw
                acc_buf[k_valid] = aw
                kp_idx_buf[k_valid] = kp_idx
                k_valid += 1

        with self._poses_lock:
            if k_valid > 0:
                self.kinematics_[topic_name] = (
                    pos_buf[:k_valid].copy(),
                    vel_buf[:k_valid].copy(),
                    acc_buf[:k_valid].copy(),
                )
                self.kinematics_kp_indices_[topic_name] = kp_idx_buf[:k_valid].copy()
            else:
                z = np.zeros((0, 3), dtype=float)
                self.kinematics_[topic_name] = (z, z.copy(), z.copy())
                self.kinematics_kp_indices_[topic_name] = np.zeros((0,), dtype=int)
            self._kin_last_recv_[topic_name] = self.get_clock().now()

    def _get_transform_matrix_to_world(self, frame_id: str, stamp: Any) -> Optional[np.ndarray]:
        if frame_id in self._frame_to_world_cache:
            return self._frame_to_world_cache[frame_id]

        try:
            time_obj = rclpy.time.Time(
                seconds=getattr(stamp, "sec", 0), nanoseconds=getattr(stamp, "nanosec", 0)
            )
        except Exception:
            time_obj = rclpy.time.Time()

        try:
            ts = self._tf_buffer.lookup_transform("world", frame_id, time_obj)
        except Exception:
            last = self._last_tf_warn_time.get(frame_id, 0.0)
            now = time.monotonic()
            if now - last > 2.0:
                self.get_logger().warn(
                    f"TF world <- '{frame_id}' unavailable. Obstacles will stay in '{frame_id}'."
                )
                self._last_tf_warn_time[frame_id] = now
            return None

        tx = ts.transform.translation.x
        ty = ts.transform.translation.y
        tz = ts.transform.translation.z
        qx = ts.transform.rotation.x
        qy = ts.transform.rotation.y
        qz = ts.transform.rotation.z
        qw = ts.transform.rotation.w

        R = self._quat_to_rot(qx, qy, qz, qw)
        T = np.eye(4, dtype=float)
        T[:3, :3] = R
        T[:3, 3] = [tx, ty, tz]

        self._frame_to_world_cache[frame_id] = T
        return T

    @staticmethod
    def _quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
        q = np.array([x, y, z, w], dtype=float)
        n = float(np.linalg.norm(q))
        if n == 0.0:
            return np.eye(3, dtype=float)
        x, y, z, w = q / n
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return np.array(
            [
                [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
                [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
                [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
            ],
            dtype=float,
        )

    def getObstacles(self, elapsed: float = 0.0, max_age_sec: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aggregate obstacle kinematic positions, velocities, and accelerations within max_age_sec."""
        now = self.get_clock().now()
        pos_all, vel_all, acc_all = [], [], []

        with self._poses_lock:
            for topic, triple in self.kinematics_.items():
                last = self._kin_last_recv_.get(topic)
                if last is None:
                    continue
                try:
                    age_sec = float((now - last).nanoseconds) * 1e-9
                except Exception:
                    age_sec = float("inf")
                if age_sec <= float(max_age_sec):
                    p, v, a = triple
                    if p.size:
                        pos_all.append(p)
                        vel_all.append(v)
                        acc_all.append(a)

        if pos_all:
            return (np.vstack(pos_all), np.vstack(vel_all), np.vstack(acc_all))
        else:
            z = np.zeros((0, 3), dtype=float)
            return (z, z.copy(), z.copy())

    def getKeypointPositions(
        self,
        keypoint_index: int,
        elapsed: Optional[float] = None,
        max_age_sec: float = 0.5,
    ) -> np.ndarray:
        """Return finite (M, 3) world-frame positions for the exact skeleton keypoint slot."""
        target_idx = int(keypoint_index)
        if target_idx < 0:
            return np.zeros((0, 3), dtype=float)

        now = self.get_clock().now()
        matches: List[np.ndarray] = []

        with self._poses_lock:
            for topic, triple in self.kinematics_.items():
                last = self._kin_last_recv_.get(topic)
                if last is None:
                    continue
                try:
                    age_sec = float((now - last).nanoseconds) * 1e-9
                except Exception:
                    age_sec = float("inf")
                if age_sec > float(max_age_sec):
                    continue
                p = triple[0]
                kp_indices = self.kinematics_kp_indices_.get(topic)
                if p.size == 0 or kp_indices is None or kp_indices.shape[0] != p.shape[0]:
                    continue
                mask = (kp_indices == target_idx) & np.all(np.isfinite(p), axis=1)
                if np.any(mask):
                    matches.append(p[mask].copy())

        if matches:
            return np.vstack(matches)
        return np.zeros((0, 3), dtype=float)

    @staticmethod
    def _select_conflicting_controllers(
        controllers: Iterable[Any],
        target_controller: str,
        ordered_joint_names: Iterable[str],
    ) -> Tuple[bool, List[str]]:
        """Determine whether target_controller is already active and which active controllers conflict."""
        ctrl_list = list(controllers)
        target_state = None
        for c in ctrl_list:
            if getattr(c, "name", None) == target_controller:
                target_state = c
                break

        if target_state is None:
            raise RuntimeError(f"Controller '{target_controller}' is not loaded in controller_manager")

        if getattr(target_state, "state", "") == "active":
            return True, []

        joint_set = set(ordered_joint_names)
        target_ifaces = set(getattr(target_state, "required_command_interfaces", ()) or ())
        if not target_ifaces:
            target_ifaces = {f"{j}/position" for j in joint_set}
        target_joints = {
            iface.split("/", 1)[0] for iface in target_ifaces if "/" in iface
        } | joint_set

        to_stop: List[str] = []
        for c in ctrl_list:
            name = getattr(c, "name", "")
            if name == target_controller or getattr(c, "state", "") != "active":
                continue
            ctrl_ifaces = set(getattr(c, "claimed_interfaces", ()) or ()) | set(
                getattr(c, "required_command_interfaces", ()) or ()
            )
            ctrl_joints = {iface.split("/", 1)[0] for iface in ctrl_ifaces if "/" in iface}
            if (ctrl_ifaces & target_ifaces) or (ctrl_joints & target_joints):
                to_stop.append(str(name))

        return False, to_stop

    def switch_to_forward_position_controller_service(
        self,
        timeout_sec: float = 10.0,
        target_controller: str = "forward_position_controller",
    ) -> None:
        """Dynamically deactivate any conflicting active controller and activate target_controller."""

        def _wait_future(future: Any, wait_s: float) -> Any:
            if self._executor is None:
                rclpy.spin_until_future_complete(self, future, timeout_sec=wait_s)
            else:
                t0 = time.time()
                while not future.done():
                    if time.time() - t0 > wait_s:
                        raise TimeoutError("Timeout waiting for controller_manager service response")
                    time.sleep(0.01)
            return future.result()

        # 1. Discover which controller currently holds the UR10e command interfaces
        list_client = self.create_client(ListControllers, "/controller_manager/list_controllers")
        deactivate_list: List[str]
        strictness = SwitchController.Request.STRICT
        if list_client.wait_for_service(timeout_sec=min(timeout_sec, 5.0)):
            list_resp = _wait_future(list_client.call_async(ListControllers.Request()), timeout_sec)
            if list_resp is not None:
                already_active, deactivate_list = self._select_conflicting_controllers(
                    list_resp.controller, target_controller, self.ordered_joint_names_
                )
                if already_active:
                    self.get_logger().info(f"'{target_controller}' is already active; no switch needed.")
                    return
            else:
                deactivate_list = [
                    "scaled_fjt_controller",
                    "scaled_joint_trajectory_controller",
                    "joint_trajectory_controller",
                ]
                strictness = SwitchController.Request.BEST_EFFORT
        else:
            deactivate_list = [
                "scaled_fjt_controller",
                "scaled_joint_trajectory_controller",
                "joint_trajectory_controller",
            ]
            strictness = SwitchController.Request.BEST_EFFORT

        # 2. Switch controller using ROS 2 Humble activate/deactivate fields (fallback to start/stop)
        client = self.create_client(SwitchController, "/controller_manager/switch_controller")
        if not client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError("/controller_manager/switch_controller service not available")

        req = SwitchController.Request()
        if hasattr(req, "activate_controllers"):
            req.activate_controllers = [target_controller]
            req.deactivate_controllers = deactivate_list
        else:
            req.start_controllers = [target_controller]
            req.stop_controllers = deactivate_list

        if hasattr(req, "strictness"):
            req.strictness = strictness
        if hasattr(req, "activate_asap"):
            req.activate_asap = False
        elif hasattr(req, "start_asap"):
            req.start_asap = False
        if hasattr(req, "timeout"):
            req.timeout = MsgDuration(sec=0, nanosec=0)

        resp = _wait_future(client.call_async(req), timeout_sec)
        if resp is None:
            raise RuntimeError(
                f"switch_controller service call failed (no response) for "
                f"activate={[target_controller]}, deactivate={deactivate_list}"
            )
        ok = getattr(resp, "ok", True)
        if not ok:
            raise RuntimeError(
                f"switch_controller service returned ok=False for "
                f"activate={[target_controller]}, deactivate={deactivate_list}"
            )
        self.get_logger().info(
            f"Controller switch completed: deactivated={deactivate_list}, activated={[target_controller]}"
        )

    def shutdown(self) -> None:
        """Shut down background executor and destroy ROS node."""
        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception:
                pass
            if self._spin_thread and self._spin_thread.is_alive():
                try:
                    self._spin_thread.join(timeout=1.0)
                except Exception:
                    pass
            self._executor = None
        self.destroy_node()
