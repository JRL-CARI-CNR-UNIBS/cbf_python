# CBF Python: Control Barrier Functions & Safe Motion Planning for Manipulators

A modular, high-performance library and ROS 2 package implementing **Control Barrier Functions (CBF)**, **Speed and Separation Monitoring (SSM)**, **Piecewise Polynomial Dynamic Adaptation**, and **Stochastic/Gaussian Process Parameter Modulation** for industrial robot manipulators (Universal Robots UR10/UR10e).

---

## 1. Overview & Architecture

The repository is organized by strict separation of concerns into isolated modular packages:

```
cbf_python/
├── assets/
│   └── station_markers/     # Printable P1-P6 PNG markers & 6-page A4 PDF
├── config/                  # YAML configurations (CLI flags override defaults on HRI/GPR scripts)
│   ├── bridges.yaml
│   ├── controller_defaults.yaml
│   ├── dataset_builder.yaml
│   ├── hri_validation_program.yaml
│   ├── optimization.yaml
│   ├── optimization_gpr.yaml
│   └── run.yaml
├── dbs/                     # Local Optuna SQLite databases
├── cbf_python/
│   ├── bridges/             # Abstract & concrete robot command bridges (Hardware / Simulation)
│   ├── controllers/         # Real-time CBF task controllers & Numba computational kernels
│   │   └── kernels/         # Numba accelerated distance, Jacobian, and QP builders
│   ├── examples/            # Controller initialization and execution examples
│   ├── experiments/         # Experimental validation, preliminary tests, and logger node
│   ├── optimization/        # Optuna parameter optimization runners
│   ├── scripts/             # Dataset builders, GPR training, markers, plotting, diagnostics, and bridge tests
│   ├── params_csv/          # Pre-computed parameter sets and Optuna trial logs
│   ├── skeleton_vectors/    # Human motion capture / skeleton pose sequences
│   ├── trajectory/          # Multi-joint & SE3 trapezoidal interpolation planners
│   └── utils/               # Configuration loaders, metrics, cue display, logger, visualizers
├── launch/                  # ROS 2 launch files
├── test/                    # Pytest verification test suite
├── package.xml              # ROS 2 package manifest
├── setup.py                 # Setuptools entry points and data file mappings
├── README_HRI_VALIDATION.md # Sharework HRI validation protocol & preliminary test guide
└── README.md
```

---

## 2. Environment Setup & Prerequisites

Before running any script or tests, activate the virtual environment and ensure the CMEEL Pinocchio libraries are resolved in `LD_LIBRARY_PATH`:

```bash
# 1. Activate Python virtual environment
source /home/galileo/projects/python_venv/galileo_venv/bin/activate

# 2. Export CMEEL shared libraries path
export LD_LIBRARY_PATH=/home/galileo/projects/python_venv/galileo_venv/lib/python3.12/site-packages/cmeel.prefix/lib:$LD_LIBRARY_PATH

# 3. Source ROS 2 Jazzy workspace
source /opt/ros/jazzy/setup.bash
source /home/galileo/projects/cbf_ws/install/setup.bash
```

> **Note**: `cbf_python/__init__.py` also automatically prioritizes the CMEEL virtualenv paths upon import.

---

## 3. Configuration & Parameterization

All controllers, experiments, and pipelines are parameterized via YAML configuration files located in `config/`. Core example runners (`examples/`, `run_obstructive_test.py`) read `config/run.yaml` directly with no CLI arguments. Newer workflows — the HRI validation suite (`experiments/`), the GPR pipeline (`run_optimization_gpr.py`, `build_gpr_dataset.py`, `train_gpr_model.py`), and utility scripts (`export_best_trials.py`, `export_trials_to_sqlite.py`, `generate_station_markers.py`) — support optional `argparse` CLI flags that override YAML defaults.

To modify core simulation/controller behavior (duration, hardware bridge vs. simulation, visualization, weight multipliers, obstacle parameters):
1. Open the relevant file in `config/` (e.g. `config/run.yaml`).
2. Adjust the desired parameter or flag.
3. Run the script.

### Configuration Files Summary:
- `config/run.yaml`: **Unified execution configuration file** containing shared `common` defaults (including capsule geometry and robust covariance parameters) plus overrides for `cbf_optimal`, `cbf_pid`, `dynamic_polynomial`, `gaussian_control`, and `obstructive_test`.
- `config/controller_defaults.yaml`: Fundamental controller properties ($T_c$, reaction time $T_r$, deceleration $a_s$, barrier margins $C, C_0$, robust covariance $\beta, \sigma_p, \sigma_v, \sigma_a, \bar{T}_f$, capsule geometry, gain $\gamma$, soft-tube flag, tube limits, joint limits).
- `config/bridges.yaml`: Hardware joint bridge parameters and fake simulation bridge skeleton file paths / camera transformations.
- `config/optimization.yaml`: Optuna multi-objective study settings, hyperparameter ranges, and scenario weights for baseline optimization.
- `config/optimization_gpr.yaml`: Optuna 2D $(h, v_{\text{rel}})$ grid optimization settings (`NSGAIIISampler`, fixed canonical $\lambda_{\text{scaling}} = 1.0$, capsule geometry, and scenario slices).
- `config/dataset_builder.yaml`: GPR dataset selection configuration (`coherent` Pareto + lookahead + ICM grid regularization, plus legacy `smooth` and `hard` modes) and output CSV/diagnostics settings.
- `config/hri_validation_program.yaml`: Sharework HRI validation stations (`P1`–`P6`), controller parameter CSV selection (`best_trials_capsule_no_tube.csv`, `rank: 10`), `task_manager` tolerances (left-hand arrival keypoint `7`, radius, dwell, jump guard, guardrails), and experiment definitions.

---

## 4. Running Experiments and Scripts

All scripts can be executed either directly with Python or via `ros2 run`:

```bash
# 1. Baseline Optimal CBF Controller
python3 -m cbf_python.examples.run_cbf_optimal
# or
ros2 run cbf_python run_cbf_optimal

# 2. Dynamic Polynomial Adaptation Controller
python3 -m cbf_python.examples.run_dynamic_polynomial

# 3. Gaussian / Stochastic Process Controller
python3 -m cbf_python.examples.run_gaussian_control

# 4. Obstructive Dynamic Obstacle Test
python3 -m cbf_python.experiments.run_obstructive_test

# 5. Cartesian PID + CBF Controller
python3 -m cbf_python.examples.run_cbf_pid

# 6. Sequential Multi-scenario Benchmark
python3 -m cbf_python.experiments.run_dynamic_pol_subsequent

# 7. Parameter Optimization (Optuna)
python3 -m cbf_python.optimization.run_optimization
python3 -m cbf_python.optimization.run_optimization_poly
python3 -m cbf_python.optimization.run_optimization_gpr
# Note: console script `run_optimization_obstructive` aliases `run_obstructive_test`
ros2 run cbf_python run_optimization_obstructive

# 8. Interactive Plotting & Diagnostics
python3 -m cbf_python.scripts.plot_metrics
python3 -m cbf_python.scripts.debug_cost

# 9. Hardware Bridge Sine Wave Verification
python3 -m cbf_python.scripts.bridge_sine_test
```

### Sharework HRI Validation & Preliminary Tests
Full protocol and instructions are documented in [README_HRI_VALIDATION.md](README_HRI_VALIDATION.md).

```bash
# Printable P1-P6 station markers (PNGs + 6-page A4 PDF)
python3 -m cbf_python.scripts.generate_station_markers

# 1. Offline kinematics & 42-trajectory collision check (+ optional read-only ROS stream check)
python3 -m cbf_python.experiments.verify_hri_preflight
python3 -m cbf_python.experiments.verify_hri_preflight --check-ros

# 2. Preliminary fullscreen station-detection test (no robot motion, no recording, left hand keypoint 7 only)
python3 -m cbf_python.experiments.test_station_detection
python3 -m cbf_python.experiments.test_station_detection --windowed --radius 0.15 --dwell 0.30 --max-jump 0.35

# 3. Record blind-human CSV for Experiment 1 (UR10e parked/off)
python3 -m cbf_python.experiments.record_blind_human --duration 180 --seed 2026

# 4. Standalone ROS 2 telemetry logger (Terminal 1) & main experiment runner (Terminal 2)
python3 -m cbf_python.experiments.hri_logger_node --output-dir results/hri_validation_program
python3 -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller optimal --duration 240 --seed 2026
```

### GPR Dataset & Training Pipeline
```bash
# 1. Run 2D (h, v_rel) grid optimization in Optuna
python3 -m cbf_python.optimization.run_optimization_gpr

# 2. Optional: snapshot PostgreSQL Optuna DB to local SQLite
python3 -m cbf_python.scripts.export_trials_to_sqlite

# 3. Select one coherent trial per grid cell (default strategy: coherent)
python3 -m cbf_python.scripts.build_gpr_dataset

# 4. Train ARD Gaussian Process models (NumPy/SciPy -> .npz + diagnostic plots)
python3 -m cbf_python.scripts.train_gpr_model
```

### ROS 2 Launch Files:
```bash
# Launch Optimal CBF controller with ZED tracking
ros2 launch cbf_python example_with_logging.launch.py

# Launch Cartesian PID + CBF controller with logging
ros2 launch cbf_python example_with_logging_PID.launch.py
```

---

## 5. Running the Test Suite

The package includes a comprehensive unit test suite covering kinematics, numerical gradients, Lie derivatives, QP assembly, controllers, bridges, trajectories, config loading, the GPR dataset/training pipeline (`test_gpr_dataset_pipeline.py`, `test_train_gpr_model.py`), and left-hand-only station detection / keypoint index preservation (`test_station_detection.py`):

```bash
cd /home/galileo/projects/cbf_ws/cbf_python
pytest test/ -v
```

---

## 6. Comprehensive Map of All Files, Classes, and Functions

### A. Controllers & Kernels (`cbf_python/controllers/`)

#### `cbf_python/controllers/base_optimal_controller.py`
- `class ControllerConfig`: Dataclass holding control cycle $T_c$, barrier distance constants $C, C_0, T_r, a_s$, robust covariance uncertainty parameters ($\beta, \sigma_p, \sigma_v, \sigma_a, \bar{T}_f$), volumetric capsule collision checking (`use_capsules`, `robot_capsule_radius`, `human_capsule_radius`, `robot_links`), CBF gain $\gamma$, weights ($\lambda_{pos}, \lambda_{vel}, \lambda_{acc}, \lambda_{scaling}$), soft-tube toggle (`use_soft_tube`, `lambda_tube`), and joint/tube limits.
- `class BCFOptimalController`:
  - `__init__(model_wrapper, cfg, useCbf, keypoint_to_log)`: Initializes Pinocchio model, Numba integrator blocks, and QP matrices.
  - `reset_state(q0, dq0, trajectory_time, Dtrajectory_time)`: Resets controller state and buffers.
  - `step(obs_pos, obs_vel, obs_acc, nominal_q, nominal_Dq, nominal_DDq, ref_scaling)`: Assembles QP with CBF constraints, solves with Quadprog, applies unfeasible fallback damping, and integrates dynamics.
  - `update_parameters(h, d, v_rel)`: Virtual hook for derived adaptive controllers.

#### `cbf_python/controllers/polynomial_controller.py`
- `compute_generic_lambda(h, ht, params)`: Evaluates the piecewise polynomial transition function $\lambda(h)$.
- `class PolynomialControllerConfig(ControllerConfig)`: Holds boundary parameters ($\lambda_0, \lambda_f$) and shape exponents ($n, m, w$) for each category (`pos`, `vel`, `acc`, `scaling`, `gamma`).
  - `generate_poly_dict()`: Packages parameters into structured lookup arrays.
  - `check_config_integrity()`: Validates mathematical non-negativity and absence of discontinuous jumps.
  - `normalize_parameters()`: Ensures exponent ordering $n \le m$.
- `class PolynomialOptimalController(BCFOptimalController)`:
  - `update_parameters(h, d, v_rel)`: Continuously modulates QP cost weights according to safety margin $h$.

#### `cbf_python/controllers/gaussian_controller.py`
- `class GaussianSet`: Encapsulates a reference state Gaussian distribution (means, covariance, reference $\lambda$ parameters).
- `class GaussianControllerConfig(ControllerConfig)`: Manages multiple Gaussian evaluation sets.
  - `precompute_gaussian_parameters()`: Precomputes inverse covariances and normalization factors.
- `class GaussianController(BCFOptimalController)`:
  - `update_parameters(h, d, v_rel)`: Modulates QP cost weights via multivariate Mahalanobis distance weighting across Gaussian sets.

#### `cbf_python/controllers/pid_cbf_controller.py`
- `class UR10CBFController`:
  - `__init__(model, tool_frame_name, frames_ids, Tc, Kp_tra, Kd_tra, Kp_rot, Kd_rot, gamma, useCbf, ...)`: Cartesian PID + CBF QP controller.
  - `reset_state(q0, dq0)`: Resets state.
  - `matrix_ensemble(J, dJ, dq, dtwist_tool)`: Assembles Cartesian tracking quadratic cost $P, b$.
  - `step(goal_pose, twist_goal, obstacle_positions, obstacle_velocities, obstacle_accelerations, ...)`: Computes Cartesian PID acceleration, assembles CBF constraints, solves QP for $\ddot{q}$, and integrates.

#### `cbf_python/controllers/velocity_scaling.py`
- `compute_velocity_scaling_for_human_proximity(...)`: Computes speed and separation monitoring (SSM) trajectory scaling factor based on ISO/TS 15066 standards.

#### `cbf_python/controllers/kernels/ssm_cbf_acc.py` (Numba Accelerated)
- `dmin_and_jacobian_numba(d, v_r, v_h, a_h, tr, a_max, atol)`: Analytic minimum braking distance and partial derivatives w.r.t. $[d, v_r, v_h, a_h]$.
- `h_and_jacobian_numba(...)`: Barrier function $h$ and gradient $\nabla_\psi h$.
- `jacobian_psi_times_fg_fast_numba(...)`: Computes state-space drift and input mapping Lie products $J_\psi f$ and $J_\psi g$.
- `compute_h_and_lie_numba(...)`: Evaluates $h$, Lie derivative $L_f h$, and input Lie vector $L_g h$.
- `compute_h_and_constraints_numba(...)`: Fully assembles CBF linear inequality row and upper bound.

#### `cbf_python/controllers/kernels/numba_kernels.py` (Numba Accelerated)
- `build_free_forced_one_step(Tc, nq)`: Discretized single-step linear state transition matrices.
- `fill_scaling_rows(A, c, row, nq, Tc, Dtraj, DDtraj_max)`: Trajectory scaling limits.
- `fill_tube_rows(...)`: Invariant tube position deviation constraints.
- `fill_vel_rows(...)`: Joint velocity limits.
- `fill_acc_rows(...)`: Joint acceleration limits.
- `append_cbf_rows_loop(...)`: Loops over all robot frames and obstacles to append active CBF constraints.
- `assemble_objective_parts_inplace(...)`: Assembles tracking and scaling quadratic cost terms.
- `assemble_qp_inplace(...)`: Complete QP matrix and constraint assembly kernel.

#### `cbf_python/controllers/kernels/cbf_numba_lib.py` (Numba Accelerated)
- `assemble_qp_PID_problem(...)`: Assembles joint limits, acceleration limits, and CBF constraints for Cartesian PID controller.
- `compute_q_ref_from_goal(...)`: Inverse kinematics solver for Cartesian reference pose.
- `damped_pinv_svd(J, damping)`: SVD-based damped pseudo-inverse for singularity handling.

---

### B. Robot Command Bridges (`cbf_python/bridges/`)

#### `cbf_python/bridges/base_bridge.py`
- `class BaseCommandBridgeABC(ABC)`: Abstract base class for all hardware and simulation bridges.
  - `sendCommand(q)`: Validates safety threshold jump limits before transmission.
  - `getPositions()`, `getVelocities()`, `getEfforts()`: Thread-safe joint state getters.
  - `getObstacles(elapsed)`: Abstract method for obstacle positions, velocities, accelerations.
  - `getKeypointPositions(keypoint_index, elapsed, max_age_sec)`: Returns finite `(M, 3)` world-frame positions for an exact skeleton keypoint slot index.
  - `shutdown()`: Closes communication channels.

#### `cbf_python/bridges/fake_bridge.py`
- `class FakeCommandBridge(BaseCommandBridgeABC)`: Simulated bridge replaying recorded human mo-cap skeleton CSV data.
  - `sendCommand(q)`: Updates internal simulated joint state.
  - `getObstacles(elapsed)`: Interpolates human obstacle keypoints at time `elapsed`.
  - `getKeypointPositions(keypoint_index, elapsed, max_age_sec)`: Returns the finite `(1, 3)` position for `keypoint_index` (or empty `(0, 3)` when missing/out of bounds).
- `class MultiRegionGestureSequencer`: Launches predictive multi-region recorded human reaches synchronized to robot trajectory progress.

#### `cbf_python/bridges/human_pose_reader.py`
- `class PoseReader`: Loads, transforms, and interpolates human keypoint trajectories from CSV files.
  - `getTotalTime()`: Returns total duration of the recorded trajectory.
  - `getHumanPose(t, slowdown_factor)`: Returns interpolated keypoint `(pos, vel, acc)` arrays at time `t` in camera/world frame.

#### `cbf_python/bridges/joint_bridge.py`
- `class JointStateCommandBridge(BaseCommandBridgeABC)`: ROS 2 Humble/Jazzy bridge communicating with UR robot driver and ZED/RealSense camera tracking.
  - `wait_for_first_state(target_name, timeout)`: Blocks until valid robot joint telemetry is received.
  - `switch_to_forward_position_controller_service()`: Calls ROS 2 controller manager to activate forward position control.
  - `getKeypointPositions(keypoint_index, elapsed, max_age_sec)`: Returns exact-index finite world-frame positions using `kinematics_kp_indices_` so dropped/`NaN` keypoints never shift limb indices (while `getObstacles()` remains compact for the CBF controller).
  - `_on_joint_state_ros(msg)`: Subscriber for robot joint states.
  - `_on_objects_kinematics(msg, topic_name)`: Subscriber for ZED `ObjectsKinematicsStamped` skeleton tracking (preserves per-keypoint slot index and filters non-finite coordinates).
  - `_on_pose_array(msg, topic_name)`: Subscriber for RealSense `PoseArray` obstacle messages.

---

### C. Trajectory Planning (`cbf_python/trajectory/`)

#### `cbf_python/trajectory/trapezoid.py`
- `trapezoid_coeffs(dist, vmax, amax)`: Computes acceleration, constant-velocity, peak velocity, and total time for 1-D trapezoids.
- `scalar_trap_unit_progress(t, t_acc, t_const, v_peak, amax, t_target)`: Evaluates normalized unit progress $s(t) \in [0, 1]$, $\dot{s}(t)$, $\ddot{s}(t)$.

#### `cbf_python/trajectory/joint_interpolator.py`
- `class SegmentedJointTrap`: Multi-joint piecewise trapezoidal trajectory generator.
  - `addWayPoint(q)`: Adds a multi-joint configuration waypoint.
  - `computeTime()`: Calculates total execution time across all joints.
  - `getMotionLaw(t)`: Returns $(q(t), \dot{q}(t), \ddot{q}(t))$ at time $t$.

#### `cbf_python/trajectory/se3_interpolator.py`
- `class SegmentedSE3Trap`: Cartesian SE3 waypoint trajectory generator with analytic spatial twist and acceleration.
  - `addWayPoint(T)`: Adds an SE3 pose waypoint.
  - `computeTime()`: Computes total trajectory time.
  - `getMotionLaw(t)`: Returns $(T(t), \mathcal{V}(t), \dot{\mathcal{V}}(t))$ (pose, spatial twist, spatial acceleration).

---

### D. Utilities (`cbf_python/utils/`)

#### `cbf_python/utils/config_loader.py`
- `get_package_root()`, `get_config_path(name)`: Resolves filesystem locations.
- `resolve_path(relative_or_absolute_path)`: Robustly resolves relative data/config paths.
- `deep_merge_dicts(base, override)`: Recursively merges configuration dictionaries.
- `load_yaml(config_file, section=None)`: Parses YAML files into dictionaries with optional section filtering.
- `load_run_config(experiment_name, config_file='run.yaml')`: Loads experiment-specific settings from unified `run.yaml`.
- `populate_controller_config(cfg, data)`: Populates `ControllerConfig`, `PolynomialControllerConfig`, or `GaussianControllerConfig`.
- `load_controller_params_from_csv(...)`, `populate_controller_from_params_config(cfg, ctrl_cfg, verbose)`: Loads Optuna-tuned QP weights by rank or `trial_number` from CSV.

#### `cbf_python/utils/simulation_helpers.py`
- `UR10E_JOINTS`, `HOME`, `Q10..Q40`, `WAYPOINTS`: Standard kinematic waypoints for UR10e.
- `compute_ee_pose(q, model, data, ee_frame_id)`: Forward kinematics for end-effector.
- `compute_cartesian_poses(q, model)`: End-effector poses for all standard waypoints.
- `plan_path(planner, q_start)`: Plans standard 10-waypoint cyclical trajectory.
- `bring_robot_home(cfg, q_start, home, bridge, ctrl)`: Smoothly homes the robot using trapezoidal interpolation.

#### `cbf_python/utils/metrics.py`
- `class StatisticsCalculator`: Accumulates cycle computation times, timeouts, QP infeasibility, safety violations ($h < 0$), time scaling factor, trajectory tracking error, and Cartesian Total Variation (TV).
  - `update(...)`: Per-cycle metric accumulation.
  - `calculate_stats()`: Computes summary statistics dictionary.
- `compute_dynamic_risk_index(...)`: Evaluates dynamic risk index $S_{index}$ taking into account robot reaction time and human acceleration.
- `print_stats_table(stats)`: Formats and displays timing percentiles (mean, 50%, 90%, 95%, 99%).

#### `cbf_python/utils/obstacle_generators.py`
- `generate_velocity(...)`: Calculates 3D velocity vector towards a target.
- `generate_pos_sphere(...)`: Generates random obstacle coordinates within the lower hemisphere cone of motion.
- `generate_obs_state_h_fixed(...)`: Generates synthetic dynamic obstacles that challenge the barrier boundary.

#### `cbf_python/utils/publishers.py`
- `JointTargetPublisher`, `DoubleArrayPublisher`, `TestStartPublisher`: Thread-safe ROS 2 topic publishers.
- `JointTargetCsvPublisher`, `DoubleArrayCsvPublisher`, `TestStartCsvPublisher`: Asynchronous background CSV loggers.
- `swap_csv(csv_in, csv_out, ...)`: Modifies skeleton vector CSV streams.

#### `cbf_python/utils/optimization_helpers.py`
- `save_data(study, filename)`: Saves best Optuna trials.
- `save_data_multiobj(study, filename, weights)`: Multi-objective Min-Max normalized cost ranking and logging.
- `save_data_multitrial(study, filename, weights, scenarios)`: Multi-scenario Euclidean cost ranking.
- `run_episode_with_timeout(fn, timeout, ...)`: Subprocess wrapper with hard timeout killing divergent trials.
- `import_optuna_csv(...)`, `read_config_data_from_csv(...)`, `read_poly_config_data_from_csv(...)`: Parses stored trial parameters into controller configurations.

#### `cbf_python/utils/visualizer.py`
- `STATION_COLORS_HEX`: Shared color palette for workbench station markers (`P1`–`P6`).
- `class VisualizationDaemon`: Background 60 Hz thread rendering robot pose, colored station markers (`publish_stations(...)`), moving obstacle spheres, velocity vectors, HUD metrics, and trajectories in Meshcat.
- `class StochasticCBFVisualizer`: Collects stochastic barrier state vectors and computes empirical mean and covariance matrices.
- `make_summary_figure(times, h, err, scale)`: Generates interactive 4-panel Plotly diagnostic figure.
- `plot_lambdas(t, gamma, l_pos, l_vel, l_acc, l_scale)`: 5-panel Matplotlib plot of parameter evolution.
- `launch_interactive_polynomial_viewer()`: GUI with sliders for tuning polynomial adaptation curves.

#### `cbf_python/utils/waypoint_task_manager.py`
- `DEFAULT_LEFT_HAND_KEYPOINT_INDEX = 7`: ZED `BODY_18` `LEFT_WRIST` index for strict left-hand arrival detection.
- `class Station`, `load_stations(cfg_dict)`: Loads `P1`–`P6` workbench station coordinates, joint targets, and zones from YAML.
- `plan_station_segment(...)`: Builds `SegmentedJointTrap` trajectories with tucked center via-point routing on wide cross-table sweeps.
- `extract_keypoint_positions(obs_pos, keypoint_index)`: Extracts finite `(1, 3)` position for an exact keypoint index.
- `class LeftHandStationTracker`: Tracks active workbench station using strictly left-hand points, continuous dwell, and single-step jump reset (`max_jump_m`).
- `class WaypointTaskManager`: Coordinates scripted/stratified HRI schedules, left-hand arrival + `RETREAT` cueing, stall/shared-goal detection, and episode KPI summaries.

#### `cbf_python/utils/operator_display.py`
- `render_station_marker_image(...)`, `render_station_fullscreen_image(...)`, `render_retreat_screen_image(...)`, `render_idle_screen_image(...)`: PIL renderers for `P1`–`P6` markers, `RETREAT`, and dark `NO STATION` idle screens.
- `generate_printable_station_markers(...)`: Exports print-ready `P1.png`–`P6.png` (`300 DPI`) and `stations_print_A4.pdf`.
- `class OperatorCueDisplay`: Spawn-isolated Tkinter fullscreen display process (`show_station`, `show_retreat`, `show_none`, `is_closed`) keeping the 500 Hz control loop unblocked.

#### `cbf_python/utils/hri_data_logger.py`
- `STATUS_ENCODING`, `encode_controller_status(status)`: Maps feasibility status strings (`FEASIBLE`, `UNFEASIBLE`, `RECOVERING`) to numeric CSV values.
- `joint_states_header`, `reference_trajectory_header`, `commanded_joints_header`, `cbf_results_header`, `human_positions_header`, `ctrl_status_header`: Canonical CSV column definitions.
- `class HriTopicPublisher`: Publishes run metadata, `test_start`, step telemetry, and episode JSON summaries to standalone `hri_logger_node`.

#### `cbf_python/utils/limits.py`
- `make_joint_limits(nv)`: Standard joint velocity and acceleration bounds.
- `cartesian_limits_at_q(model, data, q, frame_id, Dq_max, DDq_max)`: Cartesian velocity and acceleration norms at configuration $q$.
- `sample_cartesian_limits(model, frame_id, n_samples)`: Monte Carlo sampling of maximum operational Cartesian limits.

---

### E. Executable Scripts (`examples/`, `experiments/`, `optimization/`, `scripts/`)

**Controller Examples (`cbf_python/examples/`):**
- `run_cbf_optimal.py`: Main executable for the baseline optimal CBF QP controller.
- `run_dynamic_polynomial.py`: Main executable for continuous polynomial weight adaptation.
- `run_gaussian_control.py`: Main executable for stochastic / Gaussian Process CBF control.
- `run_cbf_pid.py`: Main executable for Cartesian PID + CBF control.

**Experiments (`cbf_python/experiments/`):**
- `run_obstructive_test.py`: Main executable for dynamic obstacle injection and evasion testing.
- `run_dynamic_pol_subsequent.py`: Benchmarks multiple controller types in sequence.
- `verify_hri_preflight.py`: Offline joint-limit / 42-trajectory collision check and optional read-only ROS 2 stream check.
- `test_station_detection.py`: Read-only fullscreen station-detection preliminary test (no robot motion, no recording; strictly left-hand keypoint `7` with dwell + jump filtering).
- `record_blind_human.py`, `run_hri_validation.py`, `hri_logger_node.py`: Sharework HRI validation program (see [README_HRI_VALIDATION.md](README_HRI_VALIDATION.md)).

**Optimization (`cbf_python/optimization/`):**
- `run_optimization.py`: Optuna multi-objective optimization for baseline controller parameters.
- `run_optimization_poly.py`: Optuna optimization for polynomial parameters ($l_0, l_f, n, m, w$).
- `run_optimization_gpr.py`: Optuna 2D $(h, v_{\text{rel}})$ grid optimization (`NSGAIIISampler`, canonical $\lambda_{\text{scaling}} = 1.0$) for GPR parameter tuning.

**Utility & Diagnostic Scripts (`cbf_python/scripts/`):**
- `build_gpr_dataset.py`: Builds GPR training dataset from Optuna grid studies (default `coherent` strategy: unified feasibility band, Pareto filtering, lookahead $(h, v_{\text{rel}})$ utility, log-ratio gauge invariance, and ICM 2D spatial regularization; plus legacy `smooth` and `hard` modes).
- `train_gpr_model.py`: Trains pure NumPy/SciPy ARD Gaussian Process Regression models (`matern32`, `matern52`, `rbf`) for the 4 log-parameter surfaces, saves a portable `.npz` bundle, and plots curves with 95% confidence bands.
- `generate_station_markers.py`: Generates print-ready `P1`–`P6` square PNGs (`300 DPI`) and `stations_print_A4.pdf` in `assets/station_markers/`.
- `export_best_trials.py`: Extracts, normalizes, and ranks top Optuna trials from SQLite/RDB.
- `export_trials_to_sqlite.py`: Exports Optuna trials from PostgreSQL into SQLite.
- `plot_metrics.py`: Visualizes comparative controller metrics from CSV datasets.
- `rebuild_dataset.py`: Re-evaluates and exports best trials from Optuna PostgreSQL/SQLite database.
- `debug_cost.py`: Interactive script for fine-tuning multi-objective cost weight formulations.
- `bridge_sine_test.py`: Hardware bridge verification script driving wrist 3 with a sinusoidal motion.

---

### F. Distributed Optimization with Optuna & PostgreSQL

To run multi-threaded or distributed Optuna parameter studies, launch a local PostgreSQL container:

```bash
docker run --name optuna-postgres \
  -e POSTGRES_USER=optuna \
  -e POSTGRES_PASSWORD=optuna_pw \
  -e POSTGRES_DB=optuna_db \
  -v optuna_postgres_data:/var/lib/postgresql \
  -p 5432:5432 \
  -d postgres
```

To restart the container:

```bash
docker start optuna-postgres
```

The studies in `run_optimization.py`, `run_optimization_poly.py`, and `run_optimization_gpr.py` will automatically connect to `postgresql+psycopg2://optuna:optuna_pw@localhost:5432/optuna_db` (or fall back to SQLite if offline).

---

## 7. License & Citation

This software is distributed under the Apache-2.0 License.
