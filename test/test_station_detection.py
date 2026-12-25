"""Unit tests for left-hand-only station detection and keypoint index preservation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image

from cbf_python.bridges.fake_bridge import FakeCommandBridge
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.utils.operator_display import render_idle_screen_image
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS
from cbf_python.utils.waypoint_task_manager import (
    DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M,
    DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
    LeftHandStationTracker,
    Station,
    WaypointTaskManager,
    parse_human_arrival_tol_xyz,
)


def _make_stations() -> dict[str, Station]:
    return {
        "P1": Station(name="P1", q_rad=np.zeros(6), xyz=np.array([0.26, -0.72, 1.44]), zone="left"),
        "P2": Station(name="P2", q_rad=np.zeros(6), xyz=np.array([0.24, -0.45, 1.44]), zone="left"),
        "P3": Station(name="P3", q_rad=np.zeros(6), xyz=np.array([0.22, -0.15, 1.44]), zone="center"),
    }


def _make_kp(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(
        position=SimpleNamespace(x=x, y=y, z=z),
        velocity=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        acceleration=SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )


def _make_ros_bridge_stub() -> JointStateCommandBridge:
    """Create a JointStateCommandBridge instance without starting rclpy or background threads."""
    import threading

    class _FakeTime:
        def __init__(self, ns: int) -> None:
            self.nanoseconds = ns

        def __sub__(self, other: "_FakeTime") -> "_FakeTime":
            return _FakeTime(self.nanoseconds - other.nanoseconds)

    class _FakeClock:
        def now(self) -> _FakeTime:
            return _FakeTime(1_000_000_000)

    bridge = object.__new__(JointStateCommandBridge)
    bridge._poses_lock = threading.Lock()
    bridge._frame_to_world_cache = {"world": np.eye(4, dtype=float)}
    bridge._last_tf_warn_time = {}
    bridge.kinematics_ = {}
    bridge.kinematics_kp_indices_ = {}
    bridge._kin_last_recv_ = {}
    bridge._kin_buffers = {}
    bridge.get_clock = lambda: _FakeClock()  # type: ignore[method-assign]
    return bridge


def test_joint_bridge_preserves_exact_keypoint_index():
    """Missing/zero/NaN earlier keypoints must not shift index 7 (LEFT_WRIST); legs and sub-table points are filtered."""
    bridge = _make_ros_bridge_stub()
    topic = "/zed/zed_node/body_trk/skeletons_kinematics"

    # Indices 0..3 are (0,0,0), index 4 (RIGHT_WRIST) is valid above table,
    # index 5 is sub-table (z=0.50, filtered), index 6 is NaN, index 7 (LEFT_WRIST) is valid,
    # index 10 (leg) is valid position but excluded.
    kps = [_make_kp(0.0, 0.0, 0.0) for _ in range(4)]
    kps.append(_make_kp(0.22, -0.15, 1.44))  # index 4: RIGHT_WRIST (kept)
    kps.append(_make_kp(0.22, -0.15, 0.50))  # index 5: below min_obstacle_z=0.85 (filtered)
    kps.append(_make_kp(float("nan"), 0.0, 0.0))  # index 6: NaN (filtered)
    kps.append(_make_kp(0.26, -0.72, 1.44))  # index 7: LEFT_WRIST on P1 (kept)
    kps.extend([_make_kp(0.0, 0.0, 0.0) for _ in range(2)])
    kps.append(_make_kp(0.22, -0.15, 1.44))  # index 10: leg on P3 (excluded)

    msg = SimpleNamespace(
        header=SimpleNamespace(frame_id="world", stamp=SimpleNamespace(sec=0, nanosec=0)),
        objects=[SimpleNamespace(keypoints_kinematics=kps)],
    )
    bridge._on_objects_kinematics(msg, topic)

    obs_p, _, _ = bridge.getObstacles(max_age_sec=0.5)
    assert obs_p.shape == (2, 3)  # Only indices 4 and 7 kept (index 5 sub-table & index 10 leg filtered)

    hand_p = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, max_age_sec=0.5)
    assert hand_p.shape == (1, 3)
    np.testing.assert_allclose(hand_p[0], [0.26, -0.72, 1.44], atol=1e-9)
    assert bridge.getKeypointPositions(10, max_age_sec=0.5).shape == (0, 3)
    assert bridge.getKeypointPositions(5, max_age_sec=0.5).shape == (0, 3)

    # Now drop left hand (index 7) while keeping RIGHT_WRIST (index 4) and leg (index 10) -> index 7 empty!
    kps[7] = _make_kp(0.0, 0.0, 0.0)
    bridge._on_objects_kinematics(msg, topic)

    obs_p2, _, _ = bridge.getObstacles(max_age_sec=0.5)
    assert obs_p2.shape == (1, 3)
    np.testing.assert_allclose(obs_p2[0], [0.22, -0.15, 1.44], atol=1e-9)
    hand_p2 = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, max_age_sec=0.5)
    assert hand_p2.shape == (0, 3)


def test_joint_bridge_parses_zed_object_kinematics_schema():
    """Real zed_skeleton_kinematics_msgs/msg/ObjectKinematics layout is parsed, filtered, and transformed."""
    bridge = _make_ros_bridge_stub()
    topic = "/zed/zed_node/body_trk/skeletons_kinematics"

    # Non-identity transform (90 deg rotation around Z + translation)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    t = np.array([1.0, 2.0, 3.0], dtype=float)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    bridge._frame_to_world_cache["zed_left_camera_frame"] = T

    def _kp(x: float, y: float, z: float) -> SimpleNamespace:
        return SimpleNamespace(kp=[x, y, z])

    pos_kps = [_kp(0.0, 0.0, 0.0) for _ in range(4)]
    pos_kps.append(_kp(0.4, 0.5, 0.6))  # index 4: RIGHT_WRIST (world z = 3.6, kept)
    pos_kps.append(_kp(0.1, 0.1, -2.5))  # index 5: sub-table (world z = 0.50 < 0.85, filtered)
    pos_kps.append(_kp(float("nan"), 0.0, 0.0))  # index 6: NaN (filtered)
    pos_kps.append(_kp(0.1, 0.2, 0.3))  # index 7: LEFT_WRIST (world z = 3.3, kept)
    pos_kps.extend([_kp(0.0, 0.0, 0.0) for _ in range(2)])
    pos_kps.append(_kp(0.2, 0.3, 0.4))  # index 10: leg (excluded)

    vel_kps = [_kp(0.0, 0.0, 0.0) for _ in range(len(pos_kps))]
    acc_kps = [_kp(0.0, 0.0, 0.0) for _ in range(len(pos_kps))]
    vel_kps[7] = _kp(1.0, 0.0, -0.5)
    acc_kps[7] = _kp(0.0, 2.0, 0.25)

    valid_obj = SimpleNamespace(
        object=SimpleNamespace(
            skeleton_available=True,
            skeleton_3d=SimpleNamespace(keypoints=pos_kps),
        ),
        keypoint_velocities=vel_kps,
        keypoint_accelerations=acc_kps,
    )
    unavailable_obj = SimpleNamespace(
        object=SimpleNamespace(
            skeleton_available=False,
            skeleton_3d=SimpleNamespace(keypoints=[_kp(9.0, 9.0, 9.0)]),
        ),
        keypoint_velocities=[_kp(0.0, 0.0, 0.0)],
        keypoint_accelerations=[_kp(0.0, 0.0, 0.0)],
    )

    msg = SimpleNamespace(
        header=SimpleNamespace(frame_id="zed_left_camera_frame", stamp=SimpleNamespace(sec=0, nanosec=0)),
        objects=[unavailable_obj, valid_obj],
    )
    bridge._on_objects_kinematics(msg, topic)

    obs_p, obs_v, obs_a = bridge.getObstacles(max_age_sec=0.5)
    assert obs_p.shape == (2, 3)
    np.testing.assert_allclose(obs_p[0], R @ np.array([0.4, 0.5, 0.6]) + t, atol=1e-9)
    np.testing.assert_allclose(obs_p[1], R @ np.array([0.1, 0.2, 0.3]) + t, atol=1e-9)
    np.testing.assert_allclose(obs_v[1], R @ np.array([1.0, 0.0, -0.5]), atol=1e-9)
    np.testing.assert_allclose(obs_a[1], R @ np.array([0.0, 2.0, 0.25]), atol=1e-9)

    hand_p = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, max_age_sec=0.5)
    assert hand_p.shape == (1, 3)
    np.testing.assert_allclose(hand_p[0], R @ np.array([0.1, 0.2, 0.3]) + t, atol=1e-9)
    assert bridge.getKeypointPositions(10, max_age_sec=0.5).shape == (0, 3)
    assert bridge.getKeypointPositions(5, max_age_sec=0.5).shape == (0, 3)


def test_fake_bridge_get_keypoint_positions():
    """FakeCommandBridge.getKeypointPositions returns exact row or empty when out of bounds."""
    bridge = FakeCommandBridge(ordered_joint_names=UR10E_JOINTS)
    obs_p, _, _ = bridge.getObstacles(elapsed=0.0)
    hand_p = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, elapsed=0.0)
    assert hand_p.shape == (1, 3)
    np.testing.assert_allclose(hand_p[0], obs_p[DEFAULT_LEFT_HAND_KEYPOINT_INDEX], atol=1e-9)

    oob_p = bridge.getKeypointPositions(999, elapsed=0.0)
    assert oob_p.shape == (0, 3)
    neg_p = bridge.getKeypointPositions(-1, elapsed=0.0)
    assert neg_p.shape == (0, 3)
    bridge.shutdown()


def test_left_hand_station_tracker_dwell_jump_and_leave():
    """Tracker requires steady dwell, resets on jump spikes, and clears on leave/occlusion."""
    stations = _make_stations()
    tracker = LeftHandStationTracker(
        stations=stations,
        arrival_radius_m=0.15,
        arrival_dwell_s=0.30,
        max_jump_m=0.35,
    )

    p1 = stations["P1"].xyz.reshape(1, 3)
    p3 = stations["P3"].xyz.reshape(1, 3)
    away = np.array([[1.20, 0.00, 1.00]])

    # First sample enters P1 at dwell=0.0; next 5 steps reach 0.25 s < 0.30 s -> not active yet
    for _ in range(6):
        active, nearest, dist, dwell = tracker.update(0.05, p1)
        assert active is None
        assert nearest == "P1"
        assert dist < 1e-6

    # One more step reaches 0.30 s -> active P1
    active, nearest, _, dwell = tracker.update(0.05, p1)
    assert active == "P1"
    assert nearest == "P1"
    assert dwell >= 0.30 - 1e-9

    # Sudden teleport jump from P1 directly to P3 (> 0.35 m) resets dwell and clears active
    active, nearest, _, dwell = tracker.update(0.05, p3)
    assert active is None
    assert nearest == "P3"
    assert dwell == 0.0

    # Steady dwell at P3 for 0.30 s (6 more steps after jump reset) activates P3
    for _ in range(6):
        active, _, _, _ = tracker.update(0.05, p3)
    assert active == "P3"

    # Leaving station resets active to None
    active, _, _, dwell = tracker.update(0.05, away)
    assert active is None
    assert dwell == 0.0

    # Occlusion (empty array) resets cleanly
    active, nearest, dist, dwell = tracker.update(0.05, np.zeros((0, 3)))
    assert active is None
    assert nearest is None
    assert not np.isfinite(dist)
    assert dwell == 0.0


def test_task_manager_ignores_legs_and_requires_stable_left_hand():
    """WaypointTaskManager must not trigger REACH->RETREAT from leg/torso keypoints or jumps."""
    stations = _make_stations()
    exp_cfg = {
        "robot_cycle": ["P1", "P2"],
        "human_cycle": ["P3", "P2"],
    }
    tm_cfg = {
        "human_arrival_keypoint_index": DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
        "human_arrival_max_jump_m": 0.35,
        "human_arrival_radius_m": 0.15,
        "human_arrival_dwell_s": 0.20,
    }
    mgr = WaypointTaskManager(
        experiment_name="exp2a_disjoint",
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=np.ones(6),
        ddq_max=np.ones(6),
    )
    mgr.initialize_first_segment(HOME)
    assert mgr.h_goal == "P3"
    assert mgr.human_phase == "REACH"

    # Place legs (index 10) directly on P3 while left hand (index 7) is far away
    obs_legs_on_p3 = np.tile(np.array([[1.20, 0.50, 1.00]]), (18, 1))
    obs_legs_on_p3[10] = stations["P3"].xyz
    for _ in range(10):
        _, cue, _ = mgr.step_update(
            dt=0.05,
            q=HOME,
            dq=np.zeros(6),
            ee_pos=np.array([0.0, 0.0, 1.5]),
            obs_pos=obs_legs_on_p3,
            trajectory_time=0.0,
            scaling=1.0,
            h_min_step=1.0,
            slack=np.zeros(6),
            unfeasible_status="FEASIBLE",
        )
        assert cue is None
        assert mgr.human_phase == "REACH"

    # Also verify explicit empty human_hand_pos blocks trigger even if obs_pos has points on P3
    _, cue, _ = mgr.step_update(
        dt=0.50,
        q=HOME,
        dq=np.zeros(6),
        ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=np.tile(stations["P3"].xyz, (18, 1)),
        human_hand_pos=np.zeros((0, 3)),
        trajectory_time=0.0,
        scaling=1.0,
        h_min_step=1.0,
        slack=np.zeros(6),
        unfeasible_status="FEASIBLE",
    )
    assert cue is None
    assert mgr.human_phase == "REACH"

    # Now place left hand on P3 steadily -> first step jumps (> 0.35 m) and resets dwell,
    # subsequent steps accumulate dwell until RETREAT triggers.
    hand_p3 = stations["P3"].xyz.reshape(1, 3)
    hand_far = np.array([[1.20, 0.50, 1.00]])
    mgr.step_update(
        dt=0.05, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=obs_legs_on_p3, human_hand_pos=hand_far,
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    # Jump from far to P3 (> 0.35 m) -> dwell resets to 0 even with dt=0.25 > dwell
    mgr.step_update(
        dt=0.25, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=obs_legs_on_p3, human_hand_pos=hand_p3,
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    assert mgr.human_phase == "REACH"

    # Hold steady at P3 for 0.20 s -> transitions to RETREAT!
    _, cue, _ = mgr.step_update(
        dt=0.20, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=obs_legs_on_p3, human_hand_pos=hand_p3,
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    assert mgr.human_phase == "RETREAT"
    assert cue is not None and "RETREAT" in cue


def test_render_idle_screen_image():
    """render_idle_screen_image produces an RGB image of the requested dimensions."""
    img = render_idle_screen_image(640, 480)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (640, 480)


def test_visualizer_renders_station_targets_and_clears_stale_human_keypoints():
    """VisualizationDaemon renders 3D target spheres/boxes, skips goal when Tgoal=None, and deletes stale points."""
    import meshcat.geometry as g
    from cbf_python.utils.visualizer import VisualizationDaemon

    class _FakeNode:
        def __init__(self, path: str, registry: dict) -> None:
            self.path = path
            self.registry = registry
            self.obj = None
            self.mat = None
            self.transform = None
            self.deleted = False

        def set_object(self, obj, mat=None) -> None:
            self.obj = obj
            self.mat = mat
            self.deleted = False
            self.registry[self.path] = self

        def set_transform(self, transform) -> None:
            self.transform = transform

        def delete(self) -> None:
            self.deleted = True
            self.registry.pop(self.path, None)

    class _FakeViewer:
        def __init__(self) -> None:
            self.nodes: dict[str, _FakeNode] = {}
            self.all_nodes: dict[str, _FakeNode] = {}

        def __getitem__(self, path: str) -> _FakeNode:
            if path not in self.all_nodes:
                self.all_nodes[path] = _FakeNode(path, self.nodes)
            return self.all_nodes[path]

    class _FakeViz:
        def __init__(self) -> None:
            self.viewer = _FakeViewer()
            self.displayed_q: list[np.ndarray] = []

        def display(self, q: np.ndarray) -> None:
            self.displayed_q.append(q.copy())

    viz = _FakeViz()
    daemon = VisualizationDaemon(viz=viz, start_thread=False)
    stations = _make_stations()

    daemon.publish_stations(stations, target_radius=0.15)
    daemon.push_state(
        q=HOME,
        Tgoal=None,
        obstacles=[
            np.array([0.26, -0.72, 1.44]),
            np.array([float("nan"), 0.0, 0.0]),
            np.array([0.22, -0.15, 1.44]),
        ],
        highlight_points=[np.array([0.26, -0.72, 1.44])],
    )
    daemon._flush()

    assert len(viz.displayed_q) == 1
    np.testing.assert_allclose(viz.displayed_q[0], HOME)
    assert "goal" not in viz.viewer.nodes

    for name, st in stations.items():
        assert f"/stations/{name}/tile" in viz.viewer.nodes
        assert f"/stations/{name}/stem" in viz.viewer.nodes
        center = viz.viewer.nodes[f"/stations/{name}/target_center"]
        zone = viz.viewer.nodes[f"/stations/{name}/target_zone"]
        np.testing.assert_allclose(center.transform[:3, 3], st.xyz)
        np.testing.assert_allclose(zone.transform[:3, 3], st.xyz)
        assert isinstance(zone.obj, g.Sphere)
        assert abs(float(zone.obj.radius) - 0.15) < 1e-9
        assert zone.mat.transparent is True

    # Box target mode renders a Box with full extents [2*tx, 2*ty, 2*tz]
    daemon.publish_stations(stations, target_box_half_extents=(0.08, 0.08, 0.25))
    daemon._flush()
    for name, st in stations.items():
        zone = viz.viewer.nodes[f"/stations/{name}/target_zone"]
        assert isinstance(zone.obj, g.Box)
        np.testing.assert_allclose(zone.obj.lengths, [0.16, 0.16, 0.50], atol=1e-9)
        np.testing.assert_allclose(zone.transform[:3, 3], st.xyz)
        assert zone.mat.transparent is True

    # NaN obstacle must have been filtered out -> only obstacle_0 and obstacle_1 created
    assert "obstacle_0" in viz.viewer.nodes
    assert "obstacle_1" in viz.viewer.nodes
    assert "obstacle_2" not in viz.viewer.nodes
    assert "/tracked_hand/kp_0" in viz.viewer.nodes

    # Shrink to 1 obstacle and 0 highlight points -> stale nodes deleted
    daemon.push_state(
        q=HOME,
        Tgoal=None,
        obstacles=[np.array([0.24, -0.45, 1.44])],
        highlight_points=[],
    )
    daemon._flush()
    assert "obstacle_0" in viz.viewer.nodes
    assert "obstacle_1" not in viz.viewer.nodes
    assert "/tracked_hand/kp_0" not in viz.viewer.nodes

    # Empty obstacles list clears remaining obstacle_0
    daemon.push_state(q=HOME, Tgoal=None, obstacles=[], highlight_points=[])
    daemon._flush()
    assert "obstacle_0" not in viz.viewer.nodes


def test_station_detection_cli_supports_no_viz_flag():
    """test_station_detection imports cleanly and exposes --no-viz and --tol-x/y/z in its CLI help."""
    import subprocess
    import sys

    res = subprocess.run(
        [sys.executable, "-m", "cbf_python.experiments.test_station_detection", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--no-viz" in res.stdout
    assert "--tol-x" in res.stdout
    assert "--tol-y" in res.stdout
    assert "--tol-z" in res.stdout


def test_parse_human_arrival_tol_xyz():
    """parse_human_arrival_tol_xyz resolves per-axis, vector, legacy radius, and default configs."""
    np.testing.assert_allclose(
        parse_human_arrival_tol_xyz({}),
        DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        parse_human_arrival_tol_xyz({"human_arrival_radius_m": 0.12}),
        [0.12, 0.12, 0.12],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        parse_human_arrival_tol_xyz({"human_arrival_tol_xyz_m": [0.05, 0.06, 0.22]}),
        [0.05, 0.06, 0.22],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        parse_human_arrival_tol_xyz(
            {
                "human_arrival_tol_x_m": 0.07,
                "human_arrival_tol_y_m": 0.09,
                "human_arrival_tol_z_m": 0.30,
            }
        ),
        [0.07, 0.09, 0.30],
        atol=1e-9,
    )


def test_left_hand_station_tracker_anisotropic_box():
    """Tracker uses axis-aligned box tolerances (tight X/Y, taller Z) and prefers containing boxes."""
    stations = {
        "A": Station(name="A", q_rad=np.zeros(6), xyz=np.array([0.0, 0.0, 1.0]), zone="left"),
        "B": Station(name="B", q_rad=np.zeros(6), xyz=np.array([0.15, 0.0, 1.20]), zone="center"),
    }
    tracker = LeftHandStationTracker(
        stations=stations,
        arrival_tol_xyz_m=(0.08, 0.08, 0.25),
        arrival_dwell_s=0.10,
        max_jump_m=0.50,
    )

    # Large |dz|=0.20 with small dx=0.05, dy=0.05 is INSIDE A's box (even though Euclidean > 0.08)
    # and is closer in Euclidean distance to B (dist_B = 0.112) than A (dist_A = 0.212),
    # yet OUTSIDE B's box because |dx_B| = 0.10 > 0.08.
    pt_in_a = np.array([[0.05, 0.05, 1.20]])
    active, nearest, _, _ = tracker.update(0.05, pt_in_a)
    assert nearest == "A"
    assert active is None
    tracker.update(0.05, pt_in_a)
    active, nearest, _, _ = tracker.update(0.05, pt_in_a)
    assert nearest == "A"
    assert active == "A"

    # dx=-0.10 (|dx| > tol_x=0.08) is OUTSIDE both A's and B's boxes
    tracker.reset()
    pt_out_x = np.array([[-0.10, 0.0, 1.0]])
    for _ in range(5):
        active, _, _, dwell = tracker.update(0.05, pt_out_x)
        assert active is None
        assert dwell == 0.0

    # dy=0.10 > tol_y=0.08 is OUTSIDE A's box
    tracker.reset()
    pt_out_y = np.array([[0.0, 0.10, 1.0]])
    for _ in range(5):
        active, _, _, dwell = tracker.update(0.05, pt_out_y)
        assert active is None
        assert dwell == 0.0


def test_task_manager_box_human_arrival_and_spherical_robot_tol():
    """WaypointTaskManager uses box tolerances for human arrival while keeping robot tolerances spherical."""
    stations = _make_stations()
    exp_cfg = {
        "robot_cycle": ["P1", "P2"],
        "human_cycle": ["P3", "P2"],
    }
    tm_cfg = {
        "human_arrival_keypoint_index": DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
        "human_arrival_max_jump_m": 0.50,
        "human_arrival_tol_x_m": 0.08,
        "human_arrival_tol_y_m": 0.08,
        "human_arrival_tol_z_m": 0.25,
        "human_arrival_dwell_s": 0.10,
        "robot_goal_pos_tol_rad": 0.02,
        "shared_goal_radius_m": 0.30,
    }
    mgr = WaypointTaskManager(
        experiment_name="exp2a_disjoint",
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=np.ones(6),
        ddq_max=np.ones(6),
    )
    mgr.initialize_first_segment(HOME)
    assert mgr.robot_pos_tol == 0.02
    assert mgr.shared_goal_rad == 0.30
    np.testing.assert_allclose(mgr.human_arr_tol_xyz, [0.08, 0.08, 0.25], atol=1e-9)

    p3 = stations["P3"].xyz
    obs_far = np.tile(np.array([[1.20, 0.50, 1.00]]), (18, 1))

    # Outside X tolerance (dx=0.10 > 0.08) -> must NOT trigger RETREAT
    hand_out_x = (p3 + np.array([0.10, 0.0, 0.0])).reshape(1, 3)
    for _ in range(5):
        _, cue, _ = mgr.step_update(
            dt=0.05, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
            obs_pos=obs_far, human_hand_pos=hand_out_x,
            trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
        )
        assert cue is None
        assert mgr.human_phase == "REACH"

    # Inside box with tall Z offset (dx=0.04, dy=0.04, dz=0.22) -> dwell accumulates to 0.10 s over 2 steps
    hand_in_z = (p3 + np.array([0.04, 0.04, 0.22])).reshape(1, 3)
    _, cue1, _ = mgr.step_update(
        dt=0.05, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=obs_far, human_hand_pos=hand_in_z,
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    assert cue1 is None
    assert mgr.human_phase == "REACH"

    _, cue2, _ = mgr.step_update(
        dt=0.05, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, 0.0, 1.5]),
        obs_pos=obs_far, human_hand_pos=hand_in_z,
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    assert mgr.human_phase == "RETREAT"
    assert cue2 is not None and "RETREAT" in cue2


def test_blind_human_cue_controller_reach_retreat_cycle():
    """BlindHumanCueController cycles station -> RETREAT -> new station and exposes display CLI flags."""
    import subprocess
    import sys

    from cbf_python.experiments.record_blind_human import BlindHumanCueController

    stations = _make_stations()
    rng = np.random.default_rng(2026)
    ctrl = BlindHumanCueController(
        stations=stations,
        rng=rng,
        arrival_tol_xyz_m=np.array([0.08, 0.08, 0.25]),
        arrival_dwell_s=0.10,
        max_jump_m=0.50,
        retreat_x_m=0.60,
        retreat_dwell_s=0.10,
        reach_timeout_s=6.0,
        retreat_timeout_s=6.0,
    )

    first_target = ctrl.curr_target
    assert first_target in stations
    assert ctrl.current_cue() == first_target

    obs_in = np.tile(stations[first_target].xyz, (10, 1))
    hand_in = stations[first_target].xyz.reshape(1, 3)

    # First step reaches dwell=0.05 (< 0.10); second step reaches 0.10 -> triggers RETREAT
    assert ctrl.step(0.05, obs_in, hand_in) is None
    assert ctrl.current_cue() == first_target
    msg_ret = ctrl.step(0.05, obs_in, hand_in)
    assert msg_ret is not None and "RETREAT" in msg_ret
    assert ctrl.current_cue() == "RETREAT"

    # Staying inside workbench (x < 0.60) keeps RETREAT displayed
    for _ in range(4):
        assert ctrl.step(0.05, obs_in, hand_in) is None
        assert ctrl.current_cue() == "RETREAT"

    # Withdrawing behind x >= 0.60 for retreat_dwell_s advances to a different station
    obs_out = np.tile(np.array([[0.75, 0.0, 1.20]]), (10, 1))
    hand_out = np.array([[0.75, 0.0, 1.20]])
    assert ctrl.step(0.05, obs_out, hand_out) is None
    assert ctrl.current_cue() == "RETREAT"
    msg_next = ctrl.step(0.05, obs_out, hand_out)
    assert msg_next is not None and "REACH TO" in msg_next
    assert ctrl.current_cue() in stations
    assert ctrl.current_cue() != first_target

    # Verify CLI display flags exist on record_blind_human
    res = subprocess.run(
        [sys.executable, "-m", "cbf_python.experiments.record_blind_human", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--windowed-display" in res.stdout
    assert "--no-operator-display" in res.stdout


def test_all_live_experiments_emit_station_and_retreat_cues():
    """Every live experiment in hri_validation_program.yaml shows station -> RETREAT -> station cues."""
    from cbf_python.utils.config_loader import load_yaml
    from cbf_python.utils.waypoint_task_manager import load_stations

    prog_cfg = load_yaml("hri_validation_program.yaml")
    stations = load_stations(prog_cfg)
    tm_cfg = dict(prog_cfg["task_manager"])
    dwell_req = float(tm_cfg.get("human_arrival_dwell_s", 0.30))
    retreat_x = float(tm_cfg.get("human_retreat_x_m", 0.60))
    retreat_dwell = float(tm_cfg.get("human_retreat_dwell_s", 0.30))
    obs_retreated = np.tile(np.array([[retreat_x + 0.15, 0.0, 1.20]]), (18, 1))

    live_exps = [
        "exp2a_disjoint",
        "exp2b_crossing",
        "exp2c_intrusion",
        "exp2d_redirection",
        "exp3_stratified_live",
    ]
    for exp_name in live_exps:
        exp_cfg = dict(prog_cfg["experiments"][exp_name])
        assert exp_cfg.get("use_bridge", False) is True
        mgr = WaypointTaskManager(
            experiment_name=exp_name,
            stations=stations,
            exp_cfg=exp_cfg,
            tm_cfg=tm_cfg,
            dq_max=np.ones(6),
            ddq_max=np.ones(6),
            seed_override=2026,
        )
        mgr.initialize_first_segment(HOME)
        init_cue = mgr.current_display_cue()
        assert init_cue in stations, f"{exp_name} initial cue {init_cue!r} not in stations"

        target_xyz = stations[init_cue].xyz
        obs_at = np.tile(target_xyz, (18, 1))
        hand_at = target_xyz.reshape(1, 3)

        hold_req = float(exp_cfg.get("human_hold_s", 0.0)) if exp_name == "exp2c_intrusion" else 0.0
        total_req = dwell_req + hold_req

        # Step until REACH -> RETREAT transition
        dt = 0.05
        n_steps = int(np.ceil(total_req / dt)) + 3
        saw_retreat = False
        for _ in range(n_steps):
            mgr.step_update(
                dt=dt, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, -0.80, 1.40]),
                obs_pos=obs_at, human_hand_pos=hand_at,
                trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
            )
            if mgr.current_display_cue() == "RETREAT":
                saw_retreat = True
                break
        assert saw_retreat, f"{exp_name} never transitioned to RETREAT"

        # Step until RETREAT -> next station transition
        saw_next_station = False
        for _ in range(int(np.ceil(retreat_dwell / dt)) + 3):
            mgr.step_update(
                dt=dt, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.0, -0.80, 1.40]),
                obs_pos=obs_retreated, human_hand_pos=obs_retreated[:1],
                trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
            )
            if mgr.current_display_cue() in stations:
                saw_next_station = True
                break
        assert saw_next_station, f"{exp_name} never returned to a station cue after RETREAT"

    # Additionally verify exp2d_redirection immediately switches to P3 when robot crosses redirect_trigger_y
    exp2d_cfg = dict(prog_cfg["experiments"]["exp2d_redirection"])
    mgr2d = WaypointTaskManager(
        experiment_name="exp2d_redirection",
        stations=stations,
        exp_cfg=exp2d_cfg,
        tm_cfg=tm_cfg,
        dq_max=np.ones(6),
        ddq_max=np.ones(6),
    )
    mgr2d.initialize_first_segment(HOME)
    mgr2d.r_goal = "P6"
    trig_y = float(exp2d_cfg.get("redirect_trigger_y", -0.25))
    _, cue_redir, _ = mgr2d.step_update(
        dt=0.05, q=HOME, dq=np.zeros(6), ee_pos=np.array([0.25, trig_y + 0.05, 1.40]),
        obs_pos=obs_retreated, human_hand_pos=obs_retreated[:1],
        trajectory_time=0.0, scaling=1.0, h_min_step=1.0, slack=np.zeros(6), unfeasible_status="FEASIBLE",
    )
    assert cue_redir is not None and "REDIRECTION" in cue_redir
    assert mgr2d.current_display_cue() == str(exp2d_cfg.get("human_redirect", "P3"))


def test_select_conflicting_controllers_for_forward_position():
    """Controller switch helper detects whichever UR10e motion controller holds command interfaces."""
    ur_pos_ifaces = [f"{j}/position" for j in UR10E_JOINTS]

    def _ctrl(name: str, state: str, claimed=(), required=()):
        return SimpleNamespace(
            name=name,
            state=state,
            claimed_interfaces=list(claimed),
            required_command_interfaces=list(required),
        )

    # Live sharework_cembre layout: scaled_fjt_controller active, broadcasters + gripper active
    controllers_fjt = [
        _ctrl("forward_position_controller", "inactive", required=ur_pos_ifaces),
        _ctrl("joint_trajectory_controller", "inactive", required=ur_pos_ifaces),
        _ctrl("scaled_joint_trajectory_controller", "inactive", required=ur_pos_ifaces),
        _ctrl("scaled_fjt_controller", "active", claimed=ur_pos_ifaces, required=ur_pos_ifaces),
        _ctrl("joint_state_broadcaster", "active"),
        _ctrl("io_and_status_controller", "active"),
        _ctrl(
            "robotiq_action_controller",
            "active",
            claimed=["ur10e_robotiq_85_left_knuckle_joint/position"],
            required=["ur10e_robotiq_85_left_knuckle_joint/position"],
        ),
    ]
    already_active, to_stop = JointStateCommandBridge._select_conflicting_controllers(
        controllers_fjt, "forward_position_controller", UR10E_JOINTS
    )
    assert already_active is False
    assert to_stop == ["scaled_fjt_controller"]

    # Already active -> no switch needed
    controllers_active = [
        _ctrl("forward_position_controller", "active", claimed=ur_pos_ifaces, required=ur_pos_ifaces),
        _ctrl("scaled_fjt_controller", "inactive", required=ur_pos_ifaces),
    ]
    already_active, to_stop = JointStateCommandBridge._select_conflicting_controllers(
        controllers_active, "forward_position_controller", UR10E_JOINTS
    )
    assert already_active is True
    assert to_stop == []

    # Alternate trajectory controllers active -> detected correctly
    for alt in ("scaled_joint_trajectory_controller", "joint_trajectory_controller"):
        controllers_alt = [
            _ctrl("forward_position_controller", "inactive", required=ur_pos_ifaces),
            _ctrl(alt, "active", claimed=ur_pos_ifaces, required=ur_pos_ifaces),
        ]
        already_active, to_stop = JointStateCommandBridge._select_conflicting_controllers(
            controllers_alt, "forward_position_controller", UR10E_JOINTS
        )
        assert already_active is False
        assert to_stop == [alt]

    # Missing target controller -> RuntimeError
    raised = False
    try:
        JointStateCommandBridge._select_conflicting_controllers(
            [_ctrl("scaled_fjt_controller", "active", claimed=ur_pos_ifaces)],
            "forward_position_controller",
            UR10E_JOINTS,
        )
    except RuntimeError as exc:
        raised = "not loaded" in str(exc)
    assert raised


def test_closed_loop_tau_exact_inversion_and_overdamped_guarantee():
    """lambda_pos_from_tau_exact round-trips exactly and guarantees non-oscillatory response."""
    from cbf_python.utils.optimization_helpers import (
        compute_closed_loop_settling,
        lambda_pos_from_tau_exact,
        max_overdamped_lambda_acc,
    )

    tc = 0.002
    lv = 1.0
    for tau_target in (0.1, 0.25, 0.5, 1.0, 1.5, 2.5):
        c_max = max_overdamped_lambda_acc(tau_target, lv, Tc=tc)
        for acc_ratio in (1e-7, 1e-4, 0.05, 0.5, 0.95):
            la = acc_ratio * c_max
            lp = lambda_pos_from_tau_exact(tau_target, lv, la, Tc=tc)
            tau_got, is_osc, zeta = compute_closed_loop_settling(lp, lv, la, Tc=tc)
            assert abs(tau_got - tau_target) < 1e-9
            assert is_osc is False
            assert zeta == 1.0

    # Above c_max must raise ValueError
    c_max_1s = max_overdamped_lambda_acc(1.0, lv, Tc=tc)
    raised = False
    try:
        lambda_pos_from_tau_exact(1.0, lv, c_max_1s * 1.05, Tc=tc)
    except ValueError:
        raised = True
    assert raised


def test_exported_fast_settle_csv_sorted_by_tau_and_loadable():
    """best_trials_capsule_fast_settle.csv is sorted by tau, overdamped, contains #5170, and loads cleanly."""
    import pandas as pd
    from cbf_python.controllers.base_optimal_controller import ControllerConfig
    from cbf_python.utils.config_loader import load_controller_params_from_csv, resolve_path

    csv_path = resolve_path("params_csv/best_trials_capsule_fast_settle.csv")
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert not df.empty
    assert "tau_exact_s" in df.columns
    assert "is_oscillatory" in df.columns
    taus = df["tau_exact_s"].to_numpy(dtype=float)
    assert np.all(np.diff(taus) >= -1e-12)
    assert not bool(np.any(df["is_oscillatory"].to_numpy(dtype=bool)))
    assert 5170 in set(df["number"].astype(int).tolist())

    cfg = ControllerConfig()
    meta = load_controller_params_from_csv(cfg, "params_csv/best_trials_capsule_fast_settle.csv", rank=1, verbose=False)
    assert meta["rank"] == 1
    assert cfg.lambda_pos > 0.0
    assert cfg.lambda_vel > 0.0


def test_load_export_best_trials_config():
    """export_best_trials.yaml loads cleanly with expected defaults and --config CLI flag."""
    import subprocess
    import sys
    from cbf_python.scripts.export_best_trials import load_export_config

    cfg = load_export_config("export_best_trials.yaml")
    assert cfg["top_n"] == 15
    assert cfg["sort_by"] == "tau"
    assert cfg["no_osc"] is True
    assert cfg["max_tau"] == 6.0
    assert cfg["max_pen"] == 0.011
    assert cfg["max_unfeasible"] == 2500.0
    assert cfg["tc"] == 0.002
    assert cfg["weights"]["safety_penetration"] == 3.0

    res = subprocess.run(
        [sys.executable, "-m", "cbf_python.scripts.export_best_trials", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--config" in res.stdout
    assert "--allow-osc" in res.stdout


def test_export_best_trials_includes_tau_in_cost(tmp_path, capsys):
    """tau_exact_s is normalized as a minimization term in calculated_cost and utility_percentage."""
    import optuna
    import pandas as pd
    import pytest
    from cbf_python.scripts.export_best_trials import export_best_trials, resolve_tau_weight
    from cbf_python.utils.optimization_helpers import lambda_pos_from_tau_exact

    # 1. Alias matching and omitted-key default
    assert resolve_tau_weight({"tau_exact": 1.5}, 5) == pytest.approx(1.5)
    assert resolve_tau_weight({"tau_c": 2.0}, 5) == pytest.approx(2.0)
    assert resolve_tau_weight({"tau_exact_s": 0.7}, 5) == pytest.approx(0.7)
    assert resolve_tau_weight({"tau": 3.0}, 5) == pytest.approx(3.0)
    assert resolve_tau_weight({"safety_penetration": 3.0, "scaling": 1.5}, 5) == pytest.approx(0.0)
    assert resolve_tau_weight([3.0, 1.5, 1.0, 1.0, 3.0, 2.5], 5) == pytest.approx(2.5)
    assert resolve_tau_weight([3.0, 1.5, 1.0, 1.0, 3.0], 5) == pytest.approx(0.0)

    # 2. Build a synthetic Optuna SQLite study with identical objectives and distinct tau_exact
    db_file = tmp_path / "tau_cost_test.db"
    storage_url = f"sqlite:///{db_file}"
    study_name = "tau_cost_study"
    tc = 0.002
    lv = 1.0
    la = 1e-6
    values = [0.001, 0.9, 1.0, 0.01, 0.0]

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        directions=["minimize", "maximize", "minimize", "minimize", "minimize"],
    )
    study.set_metric_names([
        "safety_penetration_m",
        "mean_scaling",
        "normalized_jerk",
        "cartesian_error_m",
        "unfeasible_count",
    ])

    def _add_trial(tau_target: float) -> None:
        lp = lambda_pos_from_tau_exact(tau_target, lv, la, Tc=tc)
        ft = optuna.trial.create_trial(
            params={
                "gamma": 1.0,
                "lambda_pos": float(lp),
                "lambda_vel": float(lv),
                "lambda_acc": float(la),
                "lambda_scaling": 1.0,
            },
            distributions={
                "gamma": optuna.distributions.FloatDistribution(0.1, 10.0),
                "lambda_pos": optuna.distributions.FloatDistribution(1e-6, 1e12, log=True),
                "lambda_vel": optuna.distributions.FloatDistribution(0.1, 10.0),
                "lambda_acc": optuna.distributions.FloatDistribution(1e-9, 1.0, log=True),
                "lambda_scaling": optuna.distributions.FloatDistribution(0.1, 10.0),
            },
            values=values,
        )
        study.add_trial(ft)

    for tau_val in (0.2, 1.0, 2.0):
        _add_trial(tau_val)

    base_weights = {
        "safety_penetration": 3.0,
        "scaling": 1.5,
        "smoothness": 1.0,
        "trajectory_error": 1.0,
        "unfeasible_count": 3.0,
    }

    # 3. With tau_exact weight = 2.0, fastest tau ranks first and spans [0, 1]
    out_csv = tmp_path / "out_with_tau.csv"
    df_tau = export_best_trials(
        db_path=storage_url,
        study_name=study_name,
        output_csv=str(out_csv),
        top_n=10,
        weights={**base_weights, "tau_exact": 2.0},
        tc=tc,
        sort_by="utility",
    )
    saved_df = pd.read_csv(out_csv)
    assert "norm_tau_exact_s" in df_tau.columns
    assert "norm_tau_exact_s" in saved_df.columns
    assert len(df_tau) == 3
    # Note: constant objectives currently yield norm=1.0 for max and 0.0 for min in
    # export_best_trials.py, so the base score across all 3 trials is 1.5 (scaling only).
    base_score = 1.5
    total_w_with_tau = sum(base_weights.values()) + 2.0
    assert df_tau.iloc[0]["tau_exact_s"] == pytest.approx(0.2, rel=1e-2)
    assert df_tau.iloc[0]["norm_tau_exact_s"] == pytest.approx(1.0)
    assert df_tau.iloc[0]["calculated_cost"] == pytest.approx(base_score + 2.0)
    assert df_tau.iloc[0]["utility_percentage"] == pytest.approx((base_score + 2.0) / total_w_with_tau * 100.0)
    assert df_tau.iloc[-1]["tau_exact_s"] == pytest.approx(2.0, rel=1e-2)
    assert df_tau.iloc[-1]["norm_tau_exact_s"] == pytest.approx(0.0)
    assert df_tau.iloc[-1]["calculated_cost"] == pytest.approx(base_score)
    assert df_tau.iloc[-1]["calculated_cost"] < df_tau.iloc[0]["calculated_cost"]
    assert df_tau.iloc[-1]["utility_percentage"] < df_tau.iloc[0]["utility_percentage"]

    # 4. With tau_exact weight = 0.0, norm_tau_exact_s is omitted and all 3 trials tie
    out_csv_no_tau = tmp_path / "out_no_tau.csv"
    df_no_tau = export_best_trials(
        db_path=storage_url,
        study_name=study_name,
        output_csv=str(out_csv_no_tau),
        top_n=10,
        weights={**base_weights, "tau_exact": 0.0},
        tc=tc,
        sort_by="utility",
    )
    assert "norm_tau_exact_s" not in df_no_tau.columns
    expected_no_tau = base_score / sum(base_weights.values()) * 100.0
    assert df_no_tau["utility_percentage"].tolist() == pytest.approx([expected_no_tau] * 3)

    # 5. Outlier tau=50.0 with max_tau=3.0 must not compress surviving trials' norm_tau_exact_s
    _add_trial(50.0)
    capsys.readouterr()
    out_csv_bounded = tmp_path / "out_bounded_tau.csv"
    df_bounded = export_best_trials(
        db_path=storage_url,
        study_name=study_name,
        output_csv=str(out_csv_bounded),
        top_n=10,
        weights={**base_weights, "tau_exact": 2.0},
        tc=tc,
        max_tau=3.0,
        sort_by="utility",
    )
    out = capsys.readouterr().out
    assert "Fallback/Outlier Filters" in out
    assert "Post-Filters" in out
    assert "max_tau (tau_exact_s <= 3)" in out
    assert "excluded:      1 (total violating:      1) | remaining: 3" in out
    assert "Deduplication (rounded params): excluded 0 duplicate trials | remaining: 3" in out
    assert len(df_bounded) == 3
    assert df_bounded["norm_tau_exact_s"].max() == pytest.approx(1.0)
    assert df_bounded["norm_tau_exact_s"].min() == pytest.approx(0.0)


def test_rolling_lookahead_planner_continuous_and_no_settle_stall():
    """Rolling 2-leg planner transitions continuously with zero settling stall and exact motion-law continuity."""
    from cbf_python.utils.config_loader import load_yaml
    from cbf_python.utils.waypoint_task_manager import load_stations

    prog_cfg = load_yaml("hri_validation_program.yaml")
    stations = load_stations(prog_cfg)
    tm_cfg = dict(prog_cfg["task_manager"])
    obs_far = np.tile(np.array([[1.20, 0.50, 1.00]]), (18, 1))

    for exp_name in ("exp3_stratified_live", "exp2d_redirection"):
        exp_cfg = dict(prog_cfg["experiments"][exp_name])
        mgr = WaypointTaskManager(
            experiment_name=exp_name,
            stations=stations,
            exp_cfg=exp_cfg,
            tm_cfg=tm_cfg,
            dq_max=np.ones(6),
            ddq_max=np.ones(6),
            seed_override=2026,
        )
        mgr.initialize_first_segment(HOME)
        assert mgr.T_total > mgr.T_nom
        assert mgr.r_next != mgr.r_goal

        old_t_nom = mgr.T_nom
        old_goal = mgr.r_goal
        old_next = mgr.r_next
        delta_t = 0.001
        q_pre, dq_pre, ddq_pre = mgr.planner.getMotionLaw(old_t_nom + delta_t)

        # Intentionally deflect q by 0.06 rad (> 0.02 tol) and give nonzero dq (norm ~0.245 > 0.05)
        q_deflected = stations[old_goal].q_rad + 0.06 * np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        dq_moving = np.full(6, 0.10)
        switched, _, ep_row = mgr.step_update(
            dt=0.002,
            q=q_deflected,
            dq=dq_moving,
            ee_pos=np.array([0.25, 0.0, 1.40]),
            obs_pos=obs_far,
            human_hand_pos=obs_far[:1],
            trajectory_time=old_t_nom + delta_t,
            scaling=1.0,
            h_min_step=1.0,
            slack=np.zeros(6),
            unfeasible_status="FEASIBLE",
        )
        assert switched is True
        assert ep_row is not None and ep_row["outcome"] == "COMPLETED"
        assert mgr.last_switch_was_continuous is True
        assert abs(mgr.last_switch_time_shift - old_t_nom) < 1e-12
        assert mgr.r_start == old_goal
        assert mgr.r_goal == old_next
        assert mgr.r_next != mgr.r_goal

        # Verify bit-for-bit motion-law continuity across the rolling rebase
        q_post, dq_post, ddq_post = mgr.planner.getMotionLaw(delta_t)
        np.testing.assert_allclose(q_post, q_pre, atol=1e-12)
        np.testing.assert_allclose(dq_post, dq_pre, atol=1e-12)
        np.testing.assert_allclose(ddq_post, ddq_pre, atol=1e-12)

    # Verify stall/shared-goal yield BEFORE T_nom replans from actual robot q (non-continuous)
    exp_cfg = dict(prog_cfg["experiments"]["exp3_stratified_live"])
    mgr_s = WaypointTaskManager(
        experiment_name="exp3_stratified_live",
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=np.ones(6),
        ddq_max=np.ones(6),
        seed_override=2026,
    )
    mgr_s.initialize_first_segment(HOME)
    q_stuck = HOME + 0.05
    stall_steps = int(np.ceil(float(tm_cfg.get("stall_timeout_s", 3.0)) / 0.1)) + 1
    switched_s = False
    ep_s = None
    for _ in range(stall_steps):
        switched_s, _, ep_s = mgr_s.step_update(
            dt=0.1,
            q=q_stuck,
            dq=np.zeros(6),
            ee_pos=np.array([0.25, 0.0, 1.40]),
            obs_pos=obs_far,
            human_hand_pos=obs_far[:1],
            trajectory_time=0.2,
            scaling=0.0,
            h_min_step=0.5,
            slack=np.zeros(6),
            unfeasible_status="FEASIBLE",
        )
        if switched_s:
            break
    assert switched_s is True
    assert ep_s is not None and ep_s["outcome"] in ("SHARED_GOAL_YIELD", "DEADLOCK")
    assert mgr_s.last_switch_was_continuous is False
    np.testing.assert_allclose(mgr_s.planner.getMotionLaw(0.0)[0], q_stuck, atol=1e-12)
