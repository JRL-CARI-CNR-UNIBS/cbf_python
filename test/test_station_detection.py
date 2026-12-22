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
    DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
    LeftHandStationTracker,
    Station,
    WaypointTaskManager,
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
    """Missing/zero/NaN earlier keypoints must not shift index 7 (LEFT_WRIST)."""
    bridge = _make_ros_bridge_stub()
    topic = "/zed/zed_node/body_trk/skeletons_kinematics"

    # Indices 0..5 are (0,0,0), index 6 is NaN, index 7 (LEFT_WRIST) is valid, index 10 (leg) is valid.
    kps = [_make_kp(0.0, 0.0, 0.0) for _ in range(6)]
    kps.append(_make_kp(float("nan"), 0.0, 0.0))
    kps.append(_make_kp(0.26, -0.72, 1.44))  # index 7: left hand on P1
    kps.extend([_make_kp(0.0, 0.0, 0.0) for _ in range(2)])
    kps.append(_make_kp(0.22, -0.15, 1.44))  # index 10: leg on P3

    msg = SimpleNamespace(
        header=SimpleNamespace(frame_id="world", stamp=SimpleNamespace(sec=0, nanosec=0)),
        objects=[SimpleNamespace(keypoints_kinematics=kps)],
    )
    bridge._on_objects_kinematics(msg, topic)

    obs_p, _, _ = bridge.getObstacles(max_age_sec=0.5)
    assert obs_p.shape == (2, 3)  # Compact valid obstacles preserved for CBF controller

    hand_p = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, max_age_sec=0.5)
    assert hand_p.shape == (1, 3)
    np.testing.assert_allclose(hand_p[0], [0.26, -0.72, 1.44], atol=1e-9)

    # Now drop left hand (index 7) while keeping leg (index 10) on P3 -> must return empty!
    kps[7] = _make_kp(0.0, 0.0, 0.0)
    bridge._on_objects_kinematics(msg, topic)

    obs_p2, _, _ = bridge.getObstacles(max_age_sec=0.5)
    assert obs_p2.shape == (1, 3)
    hand_p2 = bridge.getKeypointPositions(DEFAULT_LEFT_HAND_KEYPOINT_INDEX, max_age_sec=0.5)
    assert hand_p2.shape == (0, 3)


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
