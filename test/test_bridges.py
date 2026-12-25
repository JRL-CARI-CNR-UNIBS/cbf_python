"""Unit tests for robot command bridges."""

import numpy as np
import pytest

from cbf_python.bridges.fake_bridge import FakeCommandBridge, MultiRegionGestureSequencer
from cbf_python.bridges.joint_bridge import JointStateCommandBridge
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS


def test_fake_command_bridge():
    """Verify FakeCommandBridge positions and obstacle outputs."""
    bridge = FakeCommandBridge(ordered_joint_names=UR10E_JOINTS)
    bridge.sendCommand(HOME)

    q = bridge.getPositions()
    np.testing.assert_allclose(q, HOME, atol=1e-6)

    dq = bridge.getVelocities()
    assert dq.shape == (6,)

    pos, vel, acc = bridge.getObstacles(elapsed=0.0)
    assert isinstance(pos, np.ndarray)
    assert isinstance(vel, np.ndarray)
    assert isinstance(acc, np.ndarray)

    bridge.shutdown()


def test_bridge_threshold_validation():
    """Verify threshold exceeding raises ValueError."""
    bridge = FakeCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=0.1)
    bridge.sendCommand(HOME)

    # Jump of 1.0 rad exceeds threshold 0.1
    jump_q = HOME + 1.0
    with pytest.raises(ValueError, match="exceeds configured threshold"):
        bridge.sendCommand(jump_q)


def test_multi_region_gesture_sequencer():
    """Verify predictive multi-region gesture sequencing advances correctly."""
    bridge = FakeCommandBridge(ordered_joint_names=UR10E_JOINTS)
    sequencer = MultiRegionGestureSequencer(bridge, T_total=10.0)

    assert len(sequencer.gestures) == 3

    # Step at t=0, robot at s=0 -> should be waiting at rest
    pos, vel, acc, ev = sequencer.step(t=0.0, trajectory_time=0.0, curr_scaling=1.0)
    assert pos.shape[1] == 3
    assert np.all(vel == 0.0)
    assert ev is None

    # Step when robot approaches target 0 (target_s = 4.75, lead_time = 2.30)
    # At curr_s = 2.50, t_eta = 2.25 <= 2.30 -> should trigger!
    pos, vel, acc, ev = sequencer.step(t=2.50, trajectory_time=2.50, curr_scaling=1.0)
    assert ev is not None
    assert "Center Workstation Reach" in ev
    assert sequencer.active_gesture is not None

    bridge.shutdown()


def test_pose_reader_parses_blind_human_vel_acc_columns():
    """Verify PoseReader parses blind_human_20261223_161954.csv as 18 keypoints with vel and acc."""
    from pathlib import Path
    from cbf_python.bridges.human_pose_reader import PoseReader

    csv_path = Path(__file__).resolve().parents[1] / "cbf_python" / "skeleton_vectors" / "blind_human_20261223_161954.csv"
    if not csv_path.exists():
        pytest.skip(f"Dataset not found: {csv_path}")

    pr = PoseReader(csv_path)
    assert pr.n_keypoints == 18
    assert pr._vel_world is not None
    assert pr._acc_world is not None

    pos, vel, acc = pr.getHumanPose(10.0)
    assert pos.shape == (18, 3)
    assert vel is not None and vel.shape == (18, 3)
    assert acc is not None and acc.shape == (18, 3)


def test_pose_reader_legacy_and_recorder_column_formats(tmp_path):
    """Verify both <base>_<axis>_{vel,acc} and <base>_{vel,acc}_<axis> parse identically."""
    import pinocchio as pin
    from cbf_python.bridges.human_pose_reader import PoseReader

    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "time,keypoint00_x,keypoint00_y,keypoint00_z,"
        "keypoint00_x_vel,keypoint00_y_vel,keypoint00_z_vel,"
        "keypoint00_x_acc,keypoint00_y_acc,keypoint00_z_acc\n"
        "0.0,1.0,2.0,3.0,0.1,0.2,0.3,1.1,1.2,1.3\n"
        "1.0,2.0,3.0,4.0,0.4,0.5,0.6,1.4,1.5,1.6\n"
    )
    rec_csv = tmp_path / "recorder.csv"
    rec_csv.write_text(
        "time,is_world_frame,keypoint00_x,keypoint00_y,keypoint00_z,"
        "keypoint00_vel_x,keypoint00_vel_y,keypoint00_vel_z,"
        "keypoint00_acc_x,keypoint00_acc_y,keypoint00_acc_z\n"
        "0.0,1,1.0,2.0,3.0,0.1,0.2,0.3,1.1,1.2,1.3\n"
        "1.0,1,2.0,3.0,4.0,0.4,0.5,0.6,1.4,1.5,1.6\n"
    )

    pr_leg = PoseReader(legacy_csv, Tworld_to_cam=pin.SE3.Identity())
    pr_rec = PoseReader(rec_csv, Tworld_to_cam=pin.SE3.Identity())

    assert pr_leg.n_keypoints == 1
    assert pr_rec.n_keypoints == 1
    p1, v1, a1 = pr_leg.getHumanPose(0.25)
    p2, v2, a2 = pr_rec.getHumanPose(0.25)
    np.testing.assert_allclose(p1, p2)
    np.testing.assert_allclose(v1, v2)
    np.testing.assert_allclose(a1, a2)
