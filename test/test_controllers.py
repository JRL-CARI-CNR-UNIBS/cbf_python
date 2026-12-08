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


