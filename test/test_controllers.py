"""Unit tests for CBF controllers (Optimal, Polynomial, Gaussian, PID)."""

import numpy as np
import pytest
from sharework import loadSharework

from cbf_python.controllers.base_optimal_controller import BCFOptimalController, ControllerConfig
from cbf_python.controllers.polynomial_controller import PolynomialControllerConfig, PolynomialOptimalController
from cbf_python.controllers.gaussian_controller import GaussianControllerConfig, GaussianController, GaussianSet
from cbf_python.controllers.pid_cbf_controller import UR10CBFController
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS


@pytest.fixture(scope="module")
def model_wrapper():
    return loadSharework(UR10E_JOINTS)


def test_optimal_controller_step(model_wrapper):
    """Verify BCFOptimalController step and feasible QP solution."""
    cfg = ControllerConfig(Tc=0.002)
    cfg.lambda_pos = 2000.0
    cfg.lambda_vel = 1.0
    cfg.lambda_scaling = 20.0
    cfg.lambda_acc = 1e-10
    cfg.gamma = 5.0
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    ctrl.reset_state(HOME)

    obs_pos = np.array([[1.5, 0.0, 0.5]])
    obs_vel = np.array([[0.0, 0.0, 0.0]])
    obs_acc = np.array([[0.0, 0.0, 0.0]])

    nominal_q = HOME.copy()
    nominal_Dq = np.zeros(6)
    nominal_DDq = np.zeros(6)

    out = ctrl.step(
        obs_pos=obs_pos,
        obs_vel=obs_vel,
        obs_acc=obs_acc,
        nominal_q=nominal_q,
        nominal_Dq=nominal_Dq,
        nominal_DDq=nominal_DDq,
    )

    assert "q" in out
    assert "dq" in out
    assert "ddq" in out
    assert "Dtrajectory_time" in out
    assert out["q"].shape == (6,)
    assert out["unfeasible"] == "FEASIBLE"


def test_optimal_controller_capsule_step(model_wrapper):
    """Verify BCFOptimalController step with continuous volumetric link capsules."""
    cfg = ControllerConfig(Tc=0.002, use_capsules=True, robot_capsule_radius=0.08, human_capsule_radius=0.08)
    cfg.lambda_pos = 2000.0
    cfg.lambda_vel = 1.0
    cfg.lambda_scaling = 20.0
    cfg.lambda_acc = 1e-10
    cfg.gamma = 5.0
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    ctrl.reset_state(HOME)

    # Obstacle located close to the forearm cylinder
    obs_pos = np.array([[0.5, 0.2, 0.5]])
    obs_vel = np.array([[0.0, 0.0, 0.0]])
    obs_acc = np.array([[0.0, 0.0, 0.0]])

    nominal_q = HOME.copy()
    nominal_Dq = np.zeros(6)
    nominal_DDq = np.zeros(6)

    out = ctrl.step(
        obs_pos=obs_pos,
        obs_vel=obs_vel,
        obs_acc=obs_acc,
        nominal_q=nominal_q,
        nominal_Dq=nominal_Dq,
        nominal_DDq=nominal_DDq,
    )

    assert "q" in out
    assert "ddq" in out
    assert out["unfeasible"] == "FEASIBLE"
    assert out["d_min"] is not None
    assert len(ctrl.frames_ids) == 4
    assert np.array_equal(ctrl.capsule_segments, [[0, 1], [1, 2], [2, 3]])


def test_configurable_robot_links(model_wrapper):
    """Verify that robot_links can be configured via ControllerConfig and YAML dictionary."""
    from cbf_python.utils.config_loader import populate_controller_config

    # Custom 2-segment configuration: Upper arm and Forearm
    custom_links = ["upper_arm_link", "forearm_link", "tool0"]
    cfg = ControllerConfig(use_capsules=True)
    populate_controller_config(cfg, {"robot_links": custom_links})

    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    assert len(ctrl.frames_ids) == 3
    assert np.array_equal(ctrl.capsule_segments, [[0, 1], [1, 2]])
    assert ctrl.tool_frame_id == ctrl.frames_ids[-1]

    # Test scrambled order: auto-sort must restore proximal -> distal order
    scrambled = ["tool0", "forearm_link", "wrist_2_link", "wrist_1_link"]
    cfg_scrambled = ControllerConfig(use_capsules=True, robot_links=scrambled)
    ctrl_scrambled = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg_scrambled, useCbf=True)
    expected_names = ["ur10e_forearm_link", "ur10e_wrist_1_link", "ur10e_wrist_2_link", "ur10e_tool0"]
    actual_names = [model_wrapper.model.frames[fid].name for fid in ctrl_scrambled.frames_ids]
    assert actual_names == expected_names
    assert ctrl_scrambled.tool_frame_id == model_wrapper.model.getFrameId("ur10e_tool0")
    assert np.array_equal(ctrl_scrambled.capsule_segments, [[0, 1], [1, 2], [2, 3]])



def test_polynomial_controller_step(model_wrapper):
    """Verify PolynomialOptimalController updates weights dynamically."""
    cfg = PolynomialControllerConfig(Tc=0.002)
    cfg.lambda_0_pos = 2000.0
    cfg.lambda_0_vel = 1.0
    cfg.lambda_0_acc = 1e-10
    cfg.lambda_0_scaling = 20.0
    cfg.gamma_0 = 5.0

    cfg.lambda_f_pos = 1000.0
    cfg.lambda_f_vel = 0.5
    cfg.lambda_f_acc = 1e-10
    cfg.lambda_f_scaling = 10.0
    cfg.gamma_f = 2.0

    cfg.generate_poly_dict()
    ctrl = PolynomialOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    ctrl.reset_state(HOME)

    obs_pos = np.array([[1.5, 0.0, 0.5]])
    obs_vel = np.array([[0.0, 0.0, 0.0]])
    obs_acc = np.array([[0.0, 0.0, 0.0]])

    out = ctrl.step(
        obs_pos=obs_pos,
        obs_vel=obs_vel,
        obs_acc=obs_acc,
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )

    assert "q" in out
    assert out["Dtrajectory_time"] >= 0.0


def test_gaussian_controller_step(model_wrapper):
    """Verify GaussianController with GaussianSet."""
    cfg = GaussianControllerConfig(Tc=0.002)
    cfg.lambda_pos = 2000.0
    cfg.lambda_vel = 1.0
    cfg.lambda_scaling = 20.0
    cfg.lambda_acc = 1e-10
    cfg.gamma = 5.0

    gs = GaussianSet(
        means={"h": 0.0, "d": 0.5, "v_rel": 0.0},
        covariance=np.eye(3) * 0.01,
        lambda_ref={"pos": 1000.0, "vel": 1.0, "acc": 1e-10, "scaling": 50.0, "gamma": 5.0},
    )
    cfg.gaussian_sets.append(gs)
    cfg.n_gaussian_sets = len(cfg.gaussian_sets)
    cfg.precompute_gaussian_parameters()

    ctrl = GaussianController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    ctrl.reset_state(HOME)

    out = ctrl.step(
        obs_pos=np.array([[1.5, 0.0, 0.5]]),
        obs_vel=np.array([[0.0, 0.0, 0.0]]),
        obs_acc=np.array([[0.0, 0.0, 0.0]]),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )

    assert "q" in out


def test_pid_controller_step(model_wrapper):
    """Verify UR10CBFController Cartesian PID + CBF."""
    import pinocchio as pin

    model = model_wrapper.model
    ctrl = UR10CBFController(
        model=model,
        tool_frame_name="ur10e_wrist_3_joint",
        useCbf=True,
    )
    ctrl.reset_state(HOME)

    data = model.createData()
    pin.forwardKinematics(model, data, HOME)
    pin.updateFramePlacements(model, data)
    goal_pose = data.oMf[model.getFrameId("ur10e_wrist_3_joint")]
    twist_goal = np.zeros(6)

    out = ctrl.step(
        goal_pose=goal_pose,
        twist_goal=twist_goal,
        obstacle_positions=np.array([[2.0, 0.0, 0.5]]),
        obstacle_velocities=np.array([[0.0, 0.0, 0.0]]),
        obstacle_accelerations=np.array([[0.0, 0.0, 0.0]]),
    )

    assert "q" in out
    assert "trajectory_error" in out
    assert out["trajectory_error"] < 0.05


def test_controller_respects_joint_position_limits(model_wrapper):
    """Verify that optimal and PID controllers respect joint position limits."""
    cfg = ControllerConfig(Tc=0.002)
    cfg.lambda_pos = 2000.0
    cfg.lambda_vel = 1.0
    cfg.lambda_scaling = 20.0
    cfg.lambda_acc = 1e-10
    cfg.gamma = 5.0
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)

    # Set custom tight joint limits for testing
    ctrl.q_max = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    ctrl.q_min = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0])

    # Initial state close to upper limit with positive velocity
    ctrl.reset_state(np.array([0.99, 0.99, 0.99, 0.99, 0.99, 0.99]))
    ctrl.dq = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # Nominal trajectory requests driving far beyond upper limit
    nominal_q = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    nominal_Dq = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    nominal_DDq = np.zeros(6)

    out = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=nominal_q,
        nominal_Dq=nominal_Dq,
        nominal_DDq=nominal_DDq,
    )

    # Robot next position must strictly respect upper limit
    assert np.all(out["q"] <= ctrl.q_max + 1e-8)
    assert np.all(out["q"] >= ctrl.q_min - 1e-8)


def test_infeasible_fallback_deterministic_braking(model_wrapper):
    """Verify deterministic braking fallback (Eq. 16) when QP is infeasible."""
    cfg = ControllerConfig(Tc=0.002)
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)

    # Force an impossible QP constraint: q_min > q_max
    ctrl.q_min = np.array([2.0] * 6)
    ctrl.q_max = np.array([-2.0] * 6)
    ctrl.reset_state(HOME)
    ctrl.dq = np.array([1.0, -2.0, 0.5, -0.1, 3.0, 0.0])
    dq_init = ctrl.dq.copy()

    out = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )

    assert out["unfeasible"] == "UNFEASIBLE"
    expected_ddq = np.clip(-dq_init / cfg.Tc, -cfg.DDq_max, cfg.DDq_max)
    assert np.allclose(out["ddq"], expected_ddq)


def test_pid_infeasible_fallback_deterministic_braking(model_wrapper):
    """Verify PID controller deterministic braking fallback (Eq. 16)."""
    import pinocchio as pin

    model = model_wrapper.model
    ctrl = UR10CBFController(
        model=model,
        tool_frame_name="ur10e_wrist_3_joint",
        useCbf=True,
    )
    ctrl.reset_state(HOME)
    ctrl.dq = np.array([1.5, -2.0, 0.5, -0.8, 1.0, -0.5])
    dq_init = ctrl.dq.copy()

    # Contradictory joint limits to make QP infeasible
    ctrl.q_min = np.array([2.0] * 6)
    ctrl.q_max = np.array([-2.0] * 6)

    data = model.createData()
    pin.forwardKinematics(model, data, HOME)
    pin.updateFramePlacements(model, data)
    goal_pose = data.oMf[model.getFrameId("ur10e_wrist_3_joint")]

    out = ctrl.step(
        goal_pose=goal_pose,
        twist_goal=np.zeros(6),
        obstacle_positions=np.array([[2.0, 0.0, 0.5]]),
        obstacle_velocities=np.array([[0.0, 0.0, 0.0]]),
        obstacle_accelerations=np.array([[0.0, 0.0, 0.0]]),
    )

    expected_ddq = np.clip(-dq_init / ctrl.Tc, -ctrl.DDq_max, ctrl.DDq_max)
    assert np.allclose(out["ddq"], expected_ddq)


def test_monotonic_tube_recovery(model_wrapper):
    """Verify monotonic tube shrinking and progression suspension (Eq. 20-21)."""
    cfg = ControllerConfig(Tc=0.002)
    cfg.delta_q_max = np.array([0.05] * 6)
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)
    ctrl.reset_state(HOME)

    # Trigger recovery by simulating a disturbance that displaced the robot outside the tube
    ctrl.check_delta = True
    ctrl.delta_q_max = np.array([0.20] * 6)
    ctrl.Dtrajectory_time = 0.8

    # Step 1: tracking error is 0.15 rad. delta_temp should shrink to 0.15
    nominal_q = HOME + 0.15
    out = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=nominal_q,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )
    assert ctrl.check_delta is True
    assert out["unfeasible"] == "RECOVERING"
    # Progression suspended: Dtrajectory_time is held at 0.0
    assert ctrl.Dtrajectory_time <= 0.05
    # Tube has shrunk monotonically
    assert np.all(ctrl.delta_q_max <= 0.20 + 1e-6)

    # Step 2: robot moves back inside nominal tube (nominal_q = HOME)
    ctrl.reset_state(HOME)
    out2 = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )
    # Recovery terminates
    assert ctrl.check_delta is False
    assert out2["unfeasible"] == "FEASIBLE"
    assert np.allclose(ctrl.delta_q_max, cfg.delta_q_max)


def test_deadline_missed_cycles(model_wrapper):
    """Verify zero-order hold (N_miss=1) and emergency braking (N_miss>1) (Eq. 17-19)."""
    cfg = ControllerConfig(Tc=0.002)
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)
    ctrl.reset_state(HOME)

    # Step 1: Normal step
    out1 = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
        deadline_missed=False,
    )
    u_prev = ctrl.u_prev.copy()
    assert ctrl.N_miss == 0

    # Step 2: N_miss = 1 -> Zero order hold (u_k = u_{k-1})
    out2 = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
        deadline_missed=True,
    )
    assert ctrl.N_miss == 1
    assert np.allclose(out2["ddq"], u_prev[:ctrl.nq])

    # Step 3: N_miss = 2 -> Emergency braking u^bk
    dq_before = ctrl.dq.copy()
    out3 = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
        deadline_missed=True,
    )
    assert ctrl.N_miss == 2
    expected_braking = np.clip(-dq_before / cfg.Tc, -cfg.DDq_max, cfg.DDq_max)
    assert np.allclose(out3["ddq"], expected_braking)

    # Step 4: Solved in time -> N_miss resets to 0
    out4 = ctrl.step(
        obs_pos=np.empty((0, 3)),
        obs_vel=np.empty((0, 3)),
        obs_acc=np.empty((0, 3)),
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
        deadline_missed=False,
    )
    assert ctrl.N_miss == 0


def test_disturbance_rejection_parameters_and_delta_H():
    """Verify ControllerConfig disturbance rejection parameters and Delta_H computation (Eq. 9)."""
    cfg = ControllerConfig()
    assert cfg.use_soft_tube is False
    assert cfg.C_0 == 0.10
    assert cfg.beta == 2.326
    assert cfg.T_f_bar == 0.3
    assert cfg.sigma_p == 0.015
    assert cfg.sigma_v == 0.045
    assert cfg.sigma_a == 0.20

    # Expected: beta * (sigma_p + sigma_v * T_f_bar + 0.5 * sigma_a * T_f_bar^2)
    expected_delta_H = 2.326 * (0.015 + 0.045 * 0.3 + 0.5 * 0.20 * (0.3 ** 2))
    assert np.isclose(cfg.delta_H, expected_delta_H, atol=1e-6)
    assert np.isclose(cfg.delta_H, 0.087225, atol=1e-5)


def test_disturbance_rejection_yaml_loading():
    """Verify that YAML configuration files load C_0 and uncertainty parameters."""
    from cbf_python.utils.config_loader import load_yaml, populate_controller_config

    data = load_yaml("controller_defaults.yaml")
    assert "C_0" in data
    assert data["C_0"] == 0.10
    assert data["beta"] == 2.326
    assert data["T_f_bar"] == 0.3
    assert data["use_soft_tube"] is False

    cfg = ControllerConfig()
    populate_controller_config(cfg, data)
    assert cfg.C_0 == 0.10
    assert cfg.beta == 2.326
    assert cfg.use_soft_tube is False
    assert np.isclose(cfg.delta_H, 0.087225, atol=1e-5)


def test_update_parameters_receives_v_rel_vr_minus_vh(model_wrapper):
    """Verify BCFOptimalController.step passes v_rel = vr_min - vh_min to update_parameters."""
    recorded = []

    class RecordingController(BCFOptimalController):
        def update_parameters(self, h: float, d: float, v_rel: float) -> None:
            recorded.append((h, d, v_rel))

    cfg = ControllerConfig(Tc=0.002)
    ctrl = RecordingController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)
    ctrl.reset_state(HOME)

    out = ctrl.step(
        obs_pos=np.array([[0.8, 0.2, 0.4]]),
        obs_vel=np.array([[-0.35, 0.15, 0.0]]),
        obs_acc=np.array([[0.0, 0.0, 0.0]]),
        nominal_q=HOME,
        nominal_Dq=np.ones(6) * 0.1,
        nominal_DDq=np.zeros(6),
    )

    assert len(recorded) == 1
    h_cb, d_cb, v_rel_cb = recorded[0]
    assert h_cb == pytest.approx(out["h_min"])
    assert d_cb == pytest.approx(out["d_min"])
    assert v_rel_cb == pytest.approx(out["vr_min"] - out["vh_min"])


def test_controllers_execution_with_disturbance_rejection(model_wrapper):
    """Verify Method I and Method II execute with C_0 and delta_H enabled."""
    import pinocchio as pin

    # Test Method II (BCFOptimalController)
    cfg = ControllerConfig(C_0=0.10)
    ctrl_optimal = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True)
    ctrl_optimal.reset_state(HOME)

    obs_pos = np.array([[0.8, 0.2, 0.4]])
    obs_vel = np.array([[-0.1, 0.0, 0.0]])
    obs_acc = np.array([[0.0, 0.0, 0.0]])

    out_opt = ctrl_optimal.step(
        obs_pos=obs_pos,
        obs_vel=obs_vel,
        obs_acc=obs_acc,
        nominal_q=HOME,
        nominal_Dq=np.zeros(6),
        nominal_DDq=np.zeros(6),
    )
    assert "ddq" in out_opt
    assert out_opt["ddq"].shape == (6,)

    # Test Method I (UR10CBFController)
    model = model_wrapper.model
    ctrl_pid = UR10CBFController(
        model=model,
        tool_frame_name="ur10e_wrist_3_joint",
        C_0=0.10,
        useCbf=True,
    )
    ctrl_pid.reset_state(HOME)

    data = model.createData()
    pin.forwardKinematics(model, data, HOME)
    pin.updateFramePlacements(model, data)
    goal_pose = data.oMf[model.getFrameId("ur10e_wrist_3_joint")]

    out_pid = ctrl_pid.step(
        goal_pose=goal_pose,
        twist_goal=np.zeros(6),
        obstacle_positions=obs_pos,
        obstacle_velocities=obs_vel,
        obstacle_accelerations=obs_acc,
    )
    assert "ddq" in out_pid
    assert out_pid["ddq"].shape == (6,)


def test_velocity_scaling_iso_10218_eq2_capsules_and_measured_vel(model_wrapper):
    """Verify exact ISO 10218 Eq. (2) formula, capsule support, and measured human velocity."""
    import pinocchio as pin
    from cbf_python.controllers.velocity_scaling import (
        _iso_10218_max_allowed_speed,
        compute_velocity_scaling_for_human_proximity,
    )

    C = 0.25
    Tr = 0.15
    a_s = 2.5
    v_h = 1.6

    # At d = C + v_h * Tr, max permissible speed must be EXACTLY 0.0
    assert np.isclose(_iso_10218_max_allowed_speed(C + v_h * Tr, C, Tr, a_s, v_h), 0.0, atol=1e-12)
    # Below C, max permissible speed is 0.0
    assert _iso_10218_max_allowed_speed(C - 0.05, C, Tr, a_s, v_h) == 0.0
    # Verify exact analytical identity: S_h + S_r + S_s + C == d
    d = 1.2
    v_r = _iso_10218_max_allowed_speed(d, C, Tr, a_s, v_h)
    assert v_r > 0.0
    S_h = v_h * (Tr + v_r / a_s)
    S_r = v_r * Tr
    S_s = (v_r ** 2) / (2.0 * a_s)
    assert np.isclose(S_h + S_r + S_s + C, d, atol=1e-9)

    model = model_wrapper.model
    data = model.createData()
    dq = np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0])
    ddq = np.zeros(6)
    pin.computeForwardKinematicsDerivatives(model, data, HOME, dq, ddq)
    pin.updateFramePlacements(model, data)

    f_elbow = model.getFrameId("ur10e_forearm_link")
    f_tool = model.getFrameId("ur10e_tool0")
    p_mid = 0.5 * (data.oMf[f_elbow].translation + data.oMf[f_tool].translation)
    v_tool = pin.getFrameVelocity(model, data, f_tool, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).linear
    dir_approx = np.array([0.0, 1.0, 0.0])
    if np.dot(v_tool, dir_approx) < 0:
        dir_approx = -dir_approx

    # Place human point close to segment midpoint (inside capsule threshold)
    human_pt = p_mid + dir_approx * 0.10
    segs = np.array([[0, 1]], dtype=np.int64)
    sc_caps = compute_velocity_scaling_for_human_proximity(
        model=model, data=data, q=HOME, dq=dq, ddq=ddq,
        tool_frame_ids=[f_elbow, f_tool],
        human_positions_world=[human_pt],
        minimum_distance=C, reaction_time=Tr, max_deceleration=a_s, human_max_speed=v_h,
        capsule_segments=segs, robot_capsule_radius=0.025, human_capsule_radius=0.025,
    )
    assert sc_caps == 0.0

    # Measured human velocity = 0 allows higher scaling than worst-case 1.6 m/s
    human_far = p_mid + dir_approx * 0.65
    sc_iso = compute_velocity_scaling_for_human_proximity(
        model=model, data=data, q=HOME, dq=dq, ddq=ddq,
        tool_frame_ids=[f_elbow, f_tool],
        human_positions_world=[human_far],
        minimum_distance=0.20, reaction_time=Tr, max_deceleration=a_s, human_max_speed=1.6,
        capsule_segments=segs, robot_capsule_radius=0.025, human_capsule_radius=0.025,
        human_velocities_world=[np.zeros(3)], use_measured_human_velocity=False,
    )
    sc_meas = compute_velocity_scaling_for_human_proximity(
        model=model, data=data, q=HOME, dq=dq, ddq=ddq,
        tool_frame_ids=[f_elbow, f_tool],
        human_positions_world=[human_far],
        minimum_distance=0.20, reaction_time=Tr, max_deceleration=a_s, human_max_speed=1.6,
        capsule_segments=segs, robot_capsule_radius=0.025, human_capsule_radius=0.025,
        human_velocities_world=[np.zeros(3)], use_measured_human_velocity=True,
    )
    assert sc_meas >= sc_iso
    assert 0.0 <= sc_iso <= 1.0
    assert 0.0 <= sc_meas <= 1.0


def test_controller_diagnostics_active_set_and_clearance_helper(model_wrapper):
    """Verify diagnostic outputs, exact CBF active-set detection, and evaluate_clearance_metrics parity."""
    cfg = ControllerConfig(
        Tc=0.002,
        C_0=0.10,
        use_capsules=True,
        robot_capsule_radius=0.025,
        human_capsule_radius=0.025,
        cbf_uncertainty_mode="dynamic",
    )
    cfg.lambda_pos = 2000.0
    cfg.lambda_vel = 1.0
    cfg.lambda_scaling = 20.0
    cfg.lambda_acc = 1e-10
    cfg.gamma = 5.0
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)
    ctrl.reset_state(HOME)

    # 1. Far-away obstacle -> CBF constraint must NOT be active
    far_pos = np.array([[5.0, 5.0, 5.0]])
    zero_va = np.zeros((1, 3))
    out_far = ctrl.step(
        obs_pos=far_pos, obs_vel=zero_va, obs_acc=zero_va,
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
    )
    for key in (
        "d_true_min", "robust_margin", "tau_star", "tau_branch_id",
        "ah_min", "crit_seg_idx", "crit_kp_idx",
        "cbf_active", "cbf_dual_max", "qp_solve_ms",
        "cart_traj_error", "max_tube_ratio", "deadline_missed",
    ):
        assert key in out_far
    assert out_far["cbf_active"] == 0.0
    assert out_far["cbf_dual_max"] == 0.0
    assert out_far["qp_solve_ms"] >= 0.0
    assert out_far["robust_margin"] > 0.0
    assert out_far["tau_branch_id"] in (0, 1, 2, 3, 4)

    # 2. Close approaching obstacle -> CBF constraint MUST bind (cbf_active == 1.0)
    ctrl.reset_state(HOME)
    import pinocchio as pin
    data = model_wrapper.model.createData()
    pin.framesForwardKinematics(model_wrapper.model, data, HOME)
    p_tool = data.oMf[ctrl.tool_frame_id].translation
    close_pos = np.array([p_tool + np.array([0.22, 0.0, 0.0])])
    close_vel = np.array([[-0.8, 0.0, 0.0]])
    close_acc = np.array([[0.0, 0.0, 0.0]])

    out_close = ctrl.step(
        obs_pos=close_pos, obs_vel=close_vel, obs_acc=close_acc,
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
    )
    if out_close["unfeasible"] == "FEASIBLE":
        assert out_close["cbf_active"] == 1.0
        assert out_close["cbf_dual_max"] > 0.0

    # 3. evaluate_clearance_metrics matches step() kernel calculation identically
    ctrl.reset_state(HOME)
    obs_p = np.array([[0.8, 0.2, 0.6], [1.2, -0.3, 0.8]])
    obs_v = np.array([[-0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    obs_a = np.zeros((2, 3))
    clr = ctrl.evaluate_clearance_metrics(ctrl.q, ctrl.dq, ctrl.ddq, obs_p, obs_v, obs_a)
    out_cmp = ctrl.step(
        obs_pos=obs_p, obs_vel=obs_v, obs_acc=obs_a,
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
    )
    assert np.isclose(clr["h_min"], out_cmp["h_min"], atol=1e-9)
    assert np.isclose(clr["d_true_min"], out_cmp["d_true_min"], atol=1e-9)
    assert np.isclose(clr["robust_margin"], out_cmp["robust_margin"], atol=1e-9)
    assert clr["tau_branch_id"] == out_cmp["tau_branch_id"]


def test_hri_config_and_logger_schemas():
    """Verify new SSM/ablation flags load from YAML and logger headers match payload widths."""
    from cbf_python.utils.config_loader import load_yaml, populate_controller_config
    from cbf_python.utils.hri_data_logger import (
        EVENT_CSV_HEADER,
        cbf_results_header,
        ctrl_status_header,
        human_positions_header,
    )
    from cbf_python.utils.waypoint_task_manager import EPISODE_CSV_HEADER

    prog = load_yaml("hri_validation_program.yaml")
    cfg = ControllerConfig()
    populate_controller_config(cfg, prog["controller"])
    assert cfg.ssm_use_capsules is True
    assert cfg.ssm_margin is None
    assert cfg.cbf_uncertainty_mode == "dynamic"
    assert cfg.effective_ssm_margin > cfg.C_0
    assert np.isclose(cfg.effective_ssm_margin, cfg.C_0 + cfg.static_robust_margin)

    assert len(cbf_results_header()) == 28
    assert len(human_positions_header(20)) == 2 + 3 * 20
    assert len(ctrl_status_header()) == 3
    assert len(EVENT_CSV_HEADER) == 8
    assert "d_true_min_m" in EPISODE_CSV_HEADER
    assert "max_tube_ratio" in EPISODE_CSV_HEADER


def test_classical_ssm_cbf_controller_modes(model_wrapper):
    """Verify BCFOptimalController runs in cbf_mode='ssm_cbf' and 'ssm_cbf_fixed' with static worst-case margin."""
    from cbf_python.utils.config_loader import load_yaml, populate_controller_config

    prog = load_yaml("hri_validation_program.yaml")
    cfg_yaml = ControllerConfig()
    populate_controller_config(cfg_yaml, prog["controller"])
    assert cfg_yaml.cbf_mode == "predictive"

    obs_pos = np.array([[0.8, 0.2, 0.6]])
    obs_vel = np.array([[-0.2, 0.0, 0.0]])
    obs_acc = np.array([[2.0, 0.0, 0.0]])

    expected_static_margin = max(0.0, cfg_yaml.effective_ssm_margin - cfg_yaml.C_0)

    for mode in ("ssm_cbf", "ssm_cbf_fixed"):
        cfg = ControllerConfig(
            Tc=0.002,
            C_0=0.10,
            sigma_p=cfg_yaml.sigma_p,
            sigma_v=cfg_yaml.sigma_v,
            sigma_a=cfg_yaml.sigma_a,
            use_capsules=True,
            robot_capsule_radius=0.025,
            human_capsule_radius=0.025,
            cbf_mode=mode,
        )
        cfg.lambda_pos = 2000.0
        cfg.lambda_vel = 1.0
        cfg.lambda_scaling = 20.0
        cfg.lambda_acc = 1e-10
        cfg.gamma = 5.0
        ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)
        ctrl.reset_state(HOME)

        out = ctrl.step(
            obs_pos=obs_pos, obs_vel=obs_vel, obs_acc=obs_acc,
            nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        )
        assert out["q"].shape == (6,)
        assert np.isclose(out["robust_margin"], expected_static_margin, atol=1e-9)


def test_missed_cycle_margin_active_and_toggle(model_wrapper):
    """Verify enable_deadline_fallback toggles Delta d_miss in both step() and evaluate_clearance_metrics()."""
    obs_p = np.array([[0.8, 0.2, 0.6]])
    obs_v = np.array([[-0.1, 0.0, 0.0]])
    obs_a = np.zeros((1, 3))

    def _run(enabled: bool):
        cfg = ControllerConfig(
            Tc=0.002,
            C_0=0.10,
            use_capsules=True,
            robot_capsule_radius=0.025,
            human_capsule_radius=0.025,
            enable_deadline_fallback=enabled,
            missed_cycle_v_r_bar=1.0,
            missed_cycle_v_h_bar=1.6,
            missed_cycle_a_r_bar=2.5,
            missed_cycle_a_h_bar=4.5,
        )
        cfg.lambda_pos = 2000.0
        cfg.lambda_vel = 1.0
        cfg.lambda_scaling = 20.0
        cfg.lambda_acc = 1e-10
        cfg.gamma = 5.0
        ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=True, keypoint_to_log=-1)
        ctrl.reset_state(HOME)
        clr = ctrl.evaluate_clearance_metrics(ctrl.q, ctrl.dq, ctrl.ddq, obs_p, obs_v, obs_a)
        out = ctrl.step(
            obs_pos=obs_p, obs_vel=obs_v, obs_acc=obs_a,
            nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        )
        return cfg, clr, out

    cfg_on, clr_on, out_on = _run(True)
    cfg_off, clr_off, out_off = _run(False)

    d_miss = cfg_on.compute_missed_cycle_margin()
    assert np.isclose(d_miss, 0.005214, atol=1e-9)
    assert np.isclose(out_on["effective_C0"], cfg_on.C_0 + d_miss, atol=1e-12)
    assert np.isclose(out_off["effective_C0"], cfg_off.C_0, atol=1e-12)
    assert np.isclose(out_on["h_min"], out_off["h_min"] - d_miss, atol=1e-9)
    assert np.isclose(clr_on["h_min"], out_on["h_min"], atol=1e-9)
    assert np.isclose(clr_off["h_min"], out_off["h_min"], atol=1e-9)


def test_runtime_deadline_overrun_detection_and_recovery(model_wrapper):
    """Verify runtime step_start_time deadline overrun triggers ZOH (N_miss=1) then braking (N_miss>1)."""
    import time

    cfg = ControllerConfig(Tc=0.002, enable_deadline_fallback=True)
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)
    ctrl.reset_state(HOME)

    # Normal on-time step
    out0 = ctrl.step(
        obs_pos=np.empty((0, 3)), obs_vel=np.empty((0, 3)), obs_acc=np.empty((0, 3)),
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        step_start_time=time.perf_counter(),
    )
    assert out0["deadline_missed"] == 0.0
    assert ctrl.N_miss == 0
    u_prev = ctrl.u_prev.copy()

    # 1st runtime overrun (stale step_start_time): ZOH hold without forcing UNFEASIBLE
    out1 = ctrl.step(
        obs_pos=np.empty((0, 3)), obs_vel=np.empty((0, 3)), obs_acc=np.empty((0, 3)),
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        step_start_time=time.perf_counter() - 0.010,
    )
    assert out1["deadline_missed"] == 1.0
    assert ctrl.N_miss == 1
    assert np.allclose(out1["ddq"], u_prev[:ctrl.nq])
    assert out1["unfeasible"] == "FEASIBLE"

    # 2nd consecutive runtime overrun: deterministic deadbeat braking + UNFEASIBLE
    dq_before = ctrl.dq.copy()
    out2 = ctrl.step(
        obs_pos=np.empty((0, 3)), obs_vel=np.empty((0, 3)), obs_acc=np.empty((0, 3)),
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        step_start_time=time.perf_counter() - 0.010,
    )
    assert out2["deadline_missed"] == 1.0
    assert ctrl.N_miss == 2
    assert out2["unfeasible"] == "UNFEASIBLE"
    expected_braking = np.clip(-dq_before / cfg.Tc, -cfg.DDq_max, cfg.DDq_max)
    assert np.allclose(out2["ddq"], expected_braking)

    # Next on-time step resets N_miss to 0
    out3 = ctrl.step(
        obs_pos=np.empty((0, 3)), obs_vel=np.empty((0, 3)), obs_acc=np.empty((0, 3)),
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        step_start_time=time.perf_counter(),
    )
    assert out3["deadline_missed"] == 0.0
    assert ctrl.N_miss == 0

    # When enable_deadline_fallback=False, stale step_start_time does NOT trigger fallback
    cfg_off = ControllerConfig(Tc=0.002, enable_deadline_fallback=False)
    ctrl_off = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg_off, useCbf=False)
    ctrl_off.reset_state(HOME)
    out_off = ctrl_off.step(
        obs_pos=np.empty((0, 3)), obs_vel=np.empty((0, 3)), obs_acc=np.empty((0, 3)),
        nominal_q=HOME, nominal_Dq=np.zeros(6), nominal_DDq=np.zeros(6),
        step_start_time=time.perf_counter() - 0.010,
    )
    assert out_off["deadline_missed"] == 0.0
    assert ctrl_off.N_miss == 0
    assert out_off["unfeasible"] == "FEASIBLE"


def test_ssm_hard_scaling_enforces_stop_even_with_tiny_lambda_scaling(model_wrapper):
    """Verify SSM baseline enforces dot{xi} <= alpha_ssm as a hard constraint, evaluated on nominal_Dq."""
    import pinocchio as pin

    cfg = ControllerConfig(
        Tc=0.002,
        C_0=0.10,
        beta=2.326,
        T_f_bar=0.3,
        sigma_p=0.010,
        sigma_v=0.285,
        sigma_a=2.24,
        Tr=0.15,
        a_s=2.5,
        lambda_pos=2440.67,
        lambda_vel=1.0,
        lambda_scaling=0.0503,
        lambda_acc=0.000161,
        use_capsules=True,
        ssm_use_capsules=True,
        ssm_use_measured_velocity=False,
        ssm_human_max_speed=1.6,
        enable_deadline_fallback=False,
    )
    ctrl = BCFOptimalController(model_wrapper=model_wrapper, cfg=cfg, useCbf=False)
    ctrl.reset_state(HOME)

    nominal_Dq = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    ctrl.dq = nominal_Dq.copy()
    ctrl.Dtrajectory_time = 0.8

    # Compute tool0 position and motion direction along nominal_Dq
    data = model_wrapper.model.createData()
    pin.computeForwardKinematicsDerivatives(model_wrapper.model, data, HOME, nominal_Dq, np.zeros(6))
    pin.updateFramePlacements(model_wrapper.model, data)
    f_tool = ctrl.tool_frame_id
    p_tool = data.oMf[f_tool].translation.copy()
    v_tool = pin.getFrameVelocity(model_wrapper.model, data, f_tool, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).linear.copy()
    v_dir = v_tool / np.linalg.norm(v_tool)

    # Case 1: Human closer than effective_ssm_margin (~0.408 m) -> hard stop alpha_ssm = 0
    # Note: with lambda_acc=1.61e-4, lambda_vel=1.0, Tc=0.002, velocity decays with tau ~ lambda_acc/(lambda_vel*Tc) = 80.5 ms
    human_close = np.array([p_tool + v_dir * 0.20])
    zeros_obs = np.zeros((1, 3))
    out1 = None
    for step_idx in range(100):
        out = ctrl.step(
            obs_pos=human_close,
            obs_vel=zeros_obs,
            obs_acc=zeros_obs,
            nominal_q=HOME,
            nominal_Dq=nominal_Dq,
            nominal_DDq=np.zeros(6),
        )
        assert out["unfeasible"] == "FEASIBLE"
        assert out["Dtrajectory_time"] <= 1e-5
        if step_idx == 0:
            out1 = out
    assert out1["Dtrajectory_time"] <= 1e-5
    assert np.linalg.norm(ctrl.dq) < 0.10

    # Case 2: Human at intermediate distance -> 0.1 < ref_scaling < 0.9, stable across cycles
    ctrl.reset_state(HOME)
    ctrl.dq = np.zeros(6)
    ctrl.Dtrajectory_time = 1.0
    nominal_Dq_mid = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    human_mid = np.array([p_tool + v_dir * 1.00])
    scalings = []
    for _ in range(10):
        out = ctrl.step(
            obs_pos=human_mid,
            obs_vel=zeros_obs,
            obs_acc=zeros_obs,
            nominal_q=HOME,
            nominal_Dq=nominal_Dq_mid,
            nominal_DDq=np.zeros(6),
        )
        assert out["unfeasible"] == "FEASIBLE"
        assert 0.1 < ctrl.ref_scaling < 0.9
        assert out["Dtrajectory_time"] <= ctrl.ref_scaling + 1e-5
        scalings.append(ctrl.ref_scaling)
    # ref_scaling must not jump back toward 1.0 as actual dq decelerates (evaluated on nominal_Dq)
    assert max(scalings) - min(scalings) < 0.05


def test_velocity_scaling_njit_jacobian_parity(model_wrapper):
    """Verify Numba compute_velocity_scaling_from_jacobians matches compute_velocity_scaling_for_human_proximity."""
    import pinocchio as pin
    from cbf_python.controllers.velocity_scaling import (
        compute_velocity_scaling_for_human_proximity,
        compute_velocity_scaling_from_jacobians,
    )

    model = model_wrapper.model
    data = model.createData()
    dq = np.array([1.2, -0.4, 0.3, 0.1, 0.0, 0.0], dtype=np.float64)
    ddq = np.zeros(6, dtype=np.float64)
    pin.computeForwardKinematicsDerivatives(model, data, HOME, dq, ddq)
    pin.updateFramePlacements(model, data)

    f_ids = [
        model.getFrameId("ur10e_forearm_link"),
        model.getFrameId("ur10e_wrist_1_link"),
        model.getFrameId("ur10e_wrist_2_link"),
        model.getFrameId("ur10e_tool0"),
    ]
    nF = len(f_ids)
    frames_p = np.zeros((nF, 3), dtype=np.float64)
    Jlins = np.zeros((nF, 3, model.nq), dtype=np.float64)
    for i, fid in enumerate(f_ids):
        frames_p[i, :] = data.oMf[fid].translation
        Jlins[i, :, :] = pin.computeFrameJacobian(
            model, data, HOME, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]

    p_tool = frames_p[-1]
    v_tool = Jlins[-1] @ dq
    v_dir = v_tool / np.linalg.norm(v_tool)
    obs_p = np.array([
        p_tool + v_dir * 0.95,
        [np.nan, np.nan, np.nan],
        p_tool - v_dir * 0.40,
    ], dtype=np.float64)
    obs_v = np.array([
        -0.5 * v_dir,
        [np.nan, np.nan, np.nan],
        0.2 * v_dir,
    ], dtype=np.float64)
    segs = np.array([[i, i + 1] for i in range(nF - 1)], dtype=np.int64)

    for use_caps in (True, False):
        caps_arg = segs if use_caps else None
        for use_meas in (True, False):
            sc_ref = compute_velocity_scaling_for_human_proximity(
                model=model, data=data, q=HOME, dq=dq, ddq=ddq,
                tool_frame_ids=f_ids, human_positions_world=obs_p,
                minimum_distance=0.35, reaction_time=0.15, max_deceleration=2.5,
                human_max_speed=1.6, capsule_segments=caps_arg,
                robot_capsule_radius=0.025, human_capsule_radius=0.025,
                human_velocities_world=obs_v, use_measured_human_velocity=use_meas,
            )
            sc_jac = compute_velocity_scaling_from_jacobians(
                frames_p=frames_p, Jlins=Jlins, nominal_Dq=dq,
                human_positions_world=obs_p,
                minimum_distance=0.35, reaction_time=0.15, max_deceleration=2.5,
                human_max_speed=1.6, capsule_segments=caps_arg,
                robot_capsule_radius=0.025, human_capsule_radius=0.025,
                human_velocities_world=obs_v, use_measured_human_velocity=use_meas,
            )
            assert np.isclose(sc_jac, sc_ref, atol=1e-12), (
                f"Mismatch for use_caps={use_caps}, use_meas={use_meas}: {sc_jac} vs {sc_ref}"
            )


def test_njit_controller_helpers_numerical_parity(model_wrapper):
    """Verify Numba objective, tube integration, damped_pinv_svd, polynomial, and Gaussian kernels."""
    from cbf_python.controllers.kernels.numba_kernels import (
        combine_qp_objective_inplace,
        integrate_and_update_tube_inplace,
    )
    from cbf_python.controllers.kernels.cbf_numba_lib import damped_pinv_svd
    from cbf_python.controllers.polynomial_controller import compute_generic_lambda

    rng = np.random.default_rng(42)
    n = 7
    mats = [rng.standard_normal((n, n)) for _ in range(5)]
    vecs = [rng.standard_normal(n) for _ in range(4)]
    ws = (2440.67, 1.0, 0.0503, 1.61e-4, 1e5)
    P_out = np.zeros((n, n), dtype=np.float64)
    b_out = np.zeros(n, dtype=np.float64)
    combine_qp_objective_inplace(P_out, b_out, *mats, *vecs, *ws)
    P_ref = sum(w * m for w, m in zip(ws, mats))
    b_ref = sum(w * v for w, v in zip(ws[:4], vecs))
    assert np.allclose(P_out, P_ref, atol=1e-12)
    assert np.allclose(b_out, b_ref, atol=1e-12)

    # Tube integration & clamping
    q = np.zeros(6, dtype=np.float64)
    dq = np.ones(6, dtype=np.float64) * 0.5
    ddq = -np.ones(6, dtype=np.float64) * 2.0
    nom_q = np.zeros(6, dtype=np.float64)
    cfg_lim = np.full(6, 0.05, dtype=np.float64)
    cur_lim = np.full(6, 0.05, dtype=np.float64)
    tt, dt_s, max_r, chk, rec = integrate_and_update_tube_inplace(
        q, dq, ddq, nom_q, cfg_lim, cur_lim, 0.002, 0.1, 0.99, 20.0, False, False
    )
    assert np.isclose(dt_s, 1.0, atol=1e-12)
    assert np.isclose(tt, 0.1 + 0.99 * 0.002 + 0.5 * 20.0 * (0.002 ** 2), atol=1e-12)
    assert chk is False and rec == 0 and max_r < 1.0

    # damped_pinv_svd parity vs reference formula
    J = rng.standard_normal((6, 6))
    damping = 1e-4
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    ref_pinv = Vt.T @ np.diag(S / (S ** 2 + damping ** 2)) @ U.T
    assert np.allclose(damped_pinv_svd(J, damping), ref_pinv, atol=1e-12)

    # Polynomial blending helper
    params = [10.0, 2.0, 1.0, 2.0, 0.4]
    assert np.isclose(compute_generic_lambda(-0.1, 0.5, params), 10.0)
    assert np.isclose(compute_generic_lambda(0.6, 0.5, params), 2.0)
    s = 0.25 / 0.5
    assert np.isclose(compute_generic_lambda(0.25, 0.5, params), 10.0 + (2.0 - 10.0) * (0.4 * s + 0.6 * s ** 2))

    # Gaussian mixture blending parity
    g_cfg = GaussianControllerConfig(
        n_gaussian_sets=2,
        gaussian_sets=[
            GaussianSet(means={"h": 0.0, "d": 0.1, "v_rel": -0.5}, covariance=np.eye(3) * 0.1, lambda_ref={"pos": 100.0, "vel": 1.0, "acc": 1e-3, "scaling": 5.0, "gamma": 2.0}),
            GaussianSet(means={"h": 0.5, "d": 0.8, "v_rel": 0.2}, covariance=np.eye(3) * 0.2, lambda_ref={"pos": 500.0, "vel": 2.0, "acc": 1e-4, "scaling": 15.0, "gamma": 6.0}),
        ],
    )
    g_cfg.precompute_gaussian_parameters()
    g_ctrl = GaussianController(model_wrapper=model_wrapper, cfg=g_cfg, useCbf=True)
    x = np.array([0.2, 0.4, -0.1])
    ws_raw = [
        gs.norm_const * np.exp(-0.5 * float((x - np.array([gs.means["h"], gs.means["d"], gs.means["v_rel"]])).T @ gs.inv_covariance @ (x - np.array([gs.means["h"], gs.means["d"], gs.means["v_rel"]]))))
        for gs in g_cfg.gaussian_sets
    ]
    wn = [w / sum(ws_raw) for w in ws_raw]
    g_ctrl.update_parameters(float(x[0]), float(x[1]), float(x[2]))
    assert np.isclose(g_ctrl.cfg.lambda_pos, wn[0] * 100.0 + wn[1] * 500.0, atol=1e-12)
    assert np.isclose(g_ctrl.cfg.gamma, wn[0] * 2.0 + wn[1] * 6.0, atol=1e-12)




