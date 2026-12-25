# Sharework Cell — HRI Safety & Performance Validation Program

This guide provides step-by-step instructions to prepare, verify, and execute the three-part Human–Robot Interaction (HRI) validation program on the **Sharework Collaborative Cell** (ceiling-mounted UR10e + ZED 2 / RealSense skeleton tracking) using `BCFOptimalController`.

---

## 1. Overview of the Validation Program

The program evaluates two competing goals:
1. **Physical Safety:** Keeping the UR10e links (`forearm_link`, `wrist_1_link`, `wrist_2_link`, `tool0`) separated from the human operator under real sensing latency (`Tr = 0.15 s`) and uncooperative human motion.
2. **Nominal Productivity:** Avoiding unnecessary slowdowns when the operator works outside the robot's path.

It is organized into three experiments:
- **Experiment 1 — Offline "Blind Human" Replay (`exp1_blind_replay`):** Replays authentic human reaches (recorded while the robot was parked) against `optimal` (CBF-QP ON), `ssm` (ISO/TS 15066 velocity scaling only), and `nominal` (unfiltered baseline, offline only) controllers. Eliminates human dodging bias and provides exact A/B repeatability.
- **Experiment 2 — Controlled Live Stress Tests (`exp2a`–`exp2d`):** Four scripted live scenarios isolating disjoint tracking, sweep-versus-reach crossings, shared-target intrusion, and sudden mid-reach redirection.
- **Experiment 3 — Continuous 6-Station Asynchronous Collaboration (`exp3_stratified_live`):** A 4-minute continuous task where human and robot move asynchronously across six workbench stations (`P1`–`P6`) under a balanced, fixed-seed schedule (`30%` disjoint, `35%` crossing, `20%` opposing, `15%` shared target).

---

## 2. Files Added

| File | Purpose |
| --- | --- |
| [config/hri_validation_program.yaml](config/hri_validation_program.yaml) | Station coordinates (`P1`–`P6`), controller overrides, tolerances, and experiment definitions. |
| [cbf_python/utils/waypoint_task_manager.py](cbf_python/utils/waypoint_task_manager.py) | Stratified/scripted schedule generator, tucked center via-point routing (`plan_station_segment`), strict left-hand arrival tracker (`LeftHandStationTracker`) with dwell and jump filtering, and CSV summary writer. |
| [cbf_python/utils/hri_data_logger.py](cbf_python/utils/hri_data_logger.py) | `HriTopicPublisher` broadcasting `test_start`, `joint_target`, `joint_command`, `cbf_output`, `human_pos_keypoints`, `controller_status`, and episode/metadata JSON topics. |
| [cbf_python/utils/operator_display.py](cbf_python/utils/operator_display.py) | Fullscreen operator cue display (`P1`–`P6` markers, black-on-white `RETREAT`, and dark `NO STATION` idle screen) + printable marker generator. |
| [cbf_python/scripts/generate_station_markers.py](cbf_python/scripts/generate_station_markers.py) | Generates print-ready `P1`–`P6` PNGs (`16 cm x 16 cm`, 300 DPI) and a 6-page A4 PDF. |
| [cbf_python/experiments/hri_logger_node.py](cbf_python/experiments/hri_logger_node.py) | Standalone ROS 2 logger node subscribing to `/joint_states` and controller telemetry topics to write all CSV files. |
| [cbf_python/experiments/verify_hri_preflight.py](cbf_python/experiments/verify_hri_preflight.py) | Pre-flight joint-limit, Pinocchio 3D collision check (42 trajectories), and optional read-only ROS 2 topic check. |
| [cbf_python/experiments/test_station_detection.py](cbf_python/experiments/test_station_detection.py) | Read-only fullscreen station-detection test (no robot motion, no recording; strictly left-hand keypoint `index 7` with dwell + jump filtering). |
| [cbf_python/experiments/record_blind_human.py](cbf_python/experiments/record_blind_human.py) | Records a non-yielding 6-station human skeleton CSV while the UR10e is parked/off, with fullscreen `P1`–`P6` ↔ `RETREAT` operator cueing. |
| [cbf_python/experiments/run_hri_validation.py](cbf_python/experiments/run_hri_validation.py) | Main runner for Experiments 1, 2A–2D, and 3 (both `--sim` offline and live hardware). |

---

## 3. Environment Setup

Run all commands from the repository root with your ROS 2 environment and Python virtualenv sourced:

```bash
cd <path/to/cbf_python>
source /opt/ros/<ros_distro>/setup.bash
source <path/to/venv>/bin/activate
```

*(If running via `ros2 run` or installed console scripts after pulling changes, rebuild/install the editable package first: `pip install -e . --no-deps` or `colcon build --packages-select cbf_python`.)*

---

## 4. Physical Workbench Setup (`P1`–`P6`) & Fullscreen Operator Cueing

### Printable Station Markers
Ready-to-print square markers (`P1`–`P6`, `16 cm × 16 cm` at 300 DPI, matching the exact Meshcat colors and numerals) are available in `assets/station_markers/` (`P1.png`–`P6.png` and the combined 6-page `stations_print_A4.pdf`). Regenerate them anytime with:

```bash
python -m cbf_python.scripts.generate_station_markers
```

Tape `P1`–`P6` along the Sharework workbench (`table_0` / `rail_0`) facing the operator standing area (`x >= 0.60 m`):

| Station | Zone | World `(x, y, z)` [m] | Robot Joint Target `[deg]` |
| --- | --- | --- | --- |
| **P1** | Left (`-y`) | `(0.26, -0.72, 1.44)` | `[136.01, -64.24, 87.12, -109.03, 91.04, -137.22]` |
| **P2** | Left (`-y`) | `(0.24, -0.45, 1.44)` | `[121.79, -84.01, 113.27, -115.29, 90.02, -122.73]` |
| **P3** | Center | `(0.22, -0.15, 1.44)` | `[94.02, -103.57, 131.37, -114.26, 88.15, -95.04]` |
| **P4** | Center | `(0.22, +0.15, 1.44)` | `[57.41, -107.55, 134.49, -115.16, 86.40, -58.41]` |
| **P5** | Right (`+y`) | `(0.25, +0.40, 1.44)` | `[38.75, -93.11, 123.50, -119.85, 86.03, -39.76]` |
| **P6** | Right (`+y`) | `(0.27, +0.60, 1.44)` | `[30.27, -79.39, 108.81, -119.47, 86.00, -31.28]` |

### Fullscreen Operator Cue Monitor & `RETREAT` Phase
When `run_hri_validation.py` runs (and `DISPLAY` is set), it opens an isolated fullscreen window showing **only** the operator's current cue:
1. **Reach phase:** Displays the colored square marker image (`1`–`6`) matching the physical marker on the table.
2. **Retreat phase:** Once the operator's **left hand keypoint** (`LEFT_WRIST`, ZED `BODY_18` index `7`) dwells inside the axis-aligned box around the target (`±human_arrival_tol_x_m = ±0.08 m`, `±human_arrival_tol_y_m = ±0.08 m`, `±human_arrival_tol_z_m = ±0.25 m` — tight horizontally, taller vertically) for `human_arrival_dwell_s` (`0.30 s`, plus `2.5 s` in `exp2c_intrusion`) without single-step tracking jumps exceeding `human_arrival_max_jump_m` (`0.35 m`), the monitor switches to a bold black-on-white **`RETREAT`** screen until all tracked keypoints withdraw behind the workbench (`x >= human_retreat_x_m = 0.60 m` for `human_retreat_dwell_s = 0.30 s`), then immediately cues the next station.
   - *Safety controller note:* Only **station-arrival detection** is restricted to keypoint `7` (`LEFT_WRIST`). At the controller level, `BCFOptimalController` (`optimal`) and ISO/TS 15066 velocity scaling (`ssm`) continue to use **all** valid tracked human keypoints returned by `bridge.getObstacles()`, and robot goal / shared-goal tolerances remain spherical.
   - Configure these thresholds under `task_manager:` in [config/hri_validation_program.yaml](config/hri_validation_program.yaml) (`human_arrival_keypoint_index: 7`, `human_arrival_tol_x_m: 0.08`, `human_arrival_tol_y_m: 0.08`, `human_arrival_tol_z_m: 0.25`, `human_arrival_dwell_s: 0.30`, `human_arrival_max_jump_m: 0.35`).

Useful display flags on `run_hri_validation.py`:
- `--windowed-display`: Show the cue window in a `960×720` window instead of fullscreen.
- `--no-operator-display`: Disable the operator cue window entirely (e.g. headless SSH tests).
- Press **`Esc`** or **`q`** inside the cue window to close it manually without stopping the controller.

---

## 5. Mandatory Pre-Flight & Preliminary Tests

Run these checks in order before moving the physical UR10e.

### Step 5.1 — Offline Kinematics & Collision Check
Verify all joint limits and all 42 `SegmentedJointTrap` transitions (`30` station pairs + `12` `HOME` transitions, including tucked center via-point routing on wide cross-table sweeps) clear `rail_0` (`z = 1.015 m`), portal columns, and the operator-side guardrail (`max_x_guardrail_m = 0.45 m`):

```bash
python -m cbf_python.experiments.verify_hri_preflight
```

Expected output: `PRE-FLIGHT RESULT: PASS` with exit code `0`.

### Step 5.2 — Live ROS 2 Topic Check (Before Hardware Runs)
With the UR10e driver, `forward_position_controller`, ZED 2, and RealSense nodes running (the script does **not** send any robot motion commands):

```bash
python -m cbf_python.experiments.verify_hri_preflight --check-ros
```

Verify both `/joint_states` and live human keypoints report `[PASS]`.

### Step 5.3 — Preliminary Fullscreen Station-Detection Test (No Robot Motion, No Recording)
Use `test_station_detection.py` to verify physical station placement and ZED left-hand (`index 7`, `LEFT_WRIST`) tracking before running any robot experiment. It is strictly read-only:
- **No robot motion:** never switches controllers, never calls `sendCommand()`, and never waits for `/joint_states` (the UR10e can stay parked or powered off).
- **No recording:** never instantiates `HriTopicPublisher` and writes no CSV or log files to disk.
- **Left-hand-only triggering:** monitors only keypoint `7` (`LEFT_WRIST`, preserving exact slot indices across dropped/NaN keypoints) so swinging legs, torso motion, or tracking blurs cannot fake-trigger a station. The display stays on a neutral **`NO STATION`** dark screen until the left hand dwells steadily inside the axis-aligned box (`±human_arrival_tol_x_m = ±0.08 m`, `±human_arrival_tol_y_m = ±0.08 m`, `±human_arrival_tol_z_m = ±0.25 m`) for `human_arrival_dwell_s` (`0.30 s`) without single-step jumps above `human_arrival_max_jump_m` (`0.35 m`), then shows that station's marker image (`1`–`6`) fullscreen. Robot goal and shared-goal tolerances remain spherical.
- **Meshcat 3D digital twin (on by default):** opens the Sharework cell in Meshcat showing the live/parked UR10e pose, all `P1`–`P6` station markers with 3D target centers and translucent detection boxes (`2*tol_x × 2*tol_y × 2*tol_z`), all tracked human skeleton keypoints, and a cyan highlight sphere on the tracked left-hand keypoint. Pass `--no-viz` to disable it.

```bash
# Fullscreen live preliminary test (Ctrl+C or Esc/q in display window to exit)
python -m cbf_python.experiments.test_station_detection

# Windowed preview with custom box tolerances and dwell/jump thresholds
python -m cbf_python.experiments.test_station_detection --windowed --tol-x 0.08 --tol-y 0.08 --tol-z 0.25 --dwell 0.30 --max-jump 0.35

# Offline dry-run against a skeleton CSV (no ROS required)
python -m cbf_python.experiments.test_station_detection --sim --no-display --duration 2.0
```

Available flags: `--config`, `--hz`, `--tol-x`, `--tol-y`, `--tol-z`, `--radius`, `--dwell`, `--max-jump`, `--keypoint-index`, `--windowed`, `--no-display`, `--no-viz`, `--sim`, `--csv`, `--world-frame`, and `--duration` (`0` = run until quit).

> **Note:** If your live ZED node publishes `BODY_34`/`BODY_38` instead of `BODY_18`, override the left-hand index via `--keypoint-index <idx>` (or `task_manager.human_arrival_keypoint_index` in `config/hri_validation_program.yaml`).

### Step 5.4 — Offline Dry-Run (`--sim`)
Before moving the physical robot, verify any live experiment safely in Meshcat using `FakeCommandBridge`:

```bash
python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing --sim --duration 20
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --sim --duration 30
```

---

## 6. Executing the Experiments (2-Terminal Workflow)

Data logging is handled by the standalone `hri_logger_node` so the 500 Hz controller loop performs zero disk I/O and `joint_states` are recorded directly from the `/joint_states` ROS 2 callback.

### Terminal 1 — Start the Standalone Logger Node (Keep Running)

```bash
cd <path/to/cbf_python>
source /opt/ros/<ros_distro>/setup.bash
source <path/to/venv>/bin/activate
python -m cbf_python.experiments.hri_logger_node --output-dir results/hri_validation_program
```

Leave Terminal 1 running across all experiments. Each time Terminal 2 starts a test (`test_start=True`), `hri_logger_node` automatically creates a new timestamped folder and opens all CSV files; when the test finishes (`test_start=False`), it flushes and closes them.

---

### Terminal 2 — Run Experiments

#### Experiment 1 — Blind-Human Replay (Offline)

1. **Park / power off the UR10e.** Start only the ZED 2 / RealSense tracking nodes.
2. **Record non-yielding human motion (3 min):** Opens the fullscreen operator cue monitor (`P1`–`P6` colored square markers ↔ black-on-white `RETREAT`, matching Experiments 2A–2D and 3; use `--windowed-display` or `--no-operator-display` if needed). The operator stands in front of the workbench, reaches smoothly to the displayed station, and withdraws behind `human_retreat_x_m` (`0.60 m`) when `RETREAT` appears (cues advance strictly when the **left hand keypoint**, index `7`, dwells steadily inside the station's box without jumping `> 0.35 m`, with a `6.0 s` timeout fallback per phase):
   ```bash
   python -m cbf_python.experiments.record_blind_human --duration 180 --seed 2026
   ```
   Note the printed output path (e.g. `cbf_python/skeleton_vectors/blind_human_<timestamp>.csv`).
3. **Replay against all controller modes (world-frame auto-detected):**
   ```bash
   python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller optimal --csv cbf_python/skeleton_vectors/blind_human_<timestamp>.csv --no-viz
   python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller ssm --csv cbf_python/skeleton_vectors/blind_human_<timestamp>.csv --no-viz
   python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller nominal --csv cbf_python/skeleton_vectors/blind_human_<timestamp>.csv --no-viz
   ```
   - `--controller optimal`: Full CBF-QP controller (`useCbf=True`).
   - `--controller ssm`: Standard ISO/TS 15066 Speed and Separation Monitoring velocity scaling without CBF constraints (`useCbf=False`, allowed both offline and on live hardware).
   - `--controller nominal`: Unfiltered nominal tracking without CBF or SSM (offline only).
   *(If you omit `--csv`, it replays the default `skeleton_vectors/skeleton_vectors_23.csv` using the camera extrinsics in `config/bridges.yaml`.)*

---

### Experiment 2 — Controlled Live Stress Tests (`2A`–`2D`)

**Safety Requirements:**
- Keep the physical **E-Stop** in the test supervisor's hand at all times.
- Confirm UR10e Polyscope safety planes are active around `table_0` (`z = 0.895 m`), `rail_0` (`z = 1.015 m`), and columns (`y = ±1.06 m`), as `BCFOptimalController` currently enforces human CBFs and joint bounds without static table/column CBF planes. `run_hri_validation.py` also monitors and warns if `tool0` approaches the static envelope guardrails (`z >= 1.15 m`, `x <= 0.45 m`, `|y| <= 0.90 m`).
- Never run `--controller nominal` on real hardware (the runner explicitly blocks it).

Run each scenario (5 repeats ≈ 75–100 s):

1. **Exp 2A — Disjoint Nominal Baseline (`75 s`):**
   ```bash
   python -m cbf_python.experiments.run_hri_validation --exp exp2a_disjoint
   ```
   *Operator task:* Stand at the `+y` end of the table and reach smoothly between `P5` and `P6` (robot cycles `P1 ↔ P2` at `-y`).

2. **Exp 2B — Lateral Sweep × Reach-In Crossing (`75 s`):**
   ```bash
   python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing
   ```
   *Operator task:* Stand near center and reach straight inward (`-x`) toward `P3` or `P4` as cued while the robot sweeps `P1 ↔ P6`.

3. **Exp 2C — Shared-Target Intrusion (`100 s`):**
   ```bash
   python -m cbf_python.experiments.run_hri_validation --exp exp2c_intrusion
   ```
   *Operator task:* Reach to `P3` when cued, hold your hand steady at `P3` for `2.5 s` while the robot attempts to reach `P3`, then withdraw when cued to `P6`.

4. **Exp 2D — Sudden Mid-Reach Redirection (`75 s`):**
   ```bash
   python -m cbf_python.experiments.run_hri_validation --exp exp2d_redirection
   ```
   *Operator task:* Start reaching toward `P6`; the moment the terminal prints `[REDIRECTION TRIGGER]` (as the robot crosses `y = -0.25 m`), immediately redirect your hand to `P3`.

---

### Experiment 3 — Continuous 6-Station Collaboration (`240 s`)

Position the operator monitor (`--windowed-display` or default fullscreen) so the operator sees **only** the fullscreen target tile (`1`–`6`) / `RETREAT` cue and **cannot** see the robot's target station.

```bash
# Optimal CBF (default)
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --duration 240 --seed 2026

# Standard SSM baseline (same seed for direct A/B comparison)
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller ssm --duration 240 --seed 2026
```

- Every time the operator's **left hand keypoint** (`index 7`, `LEFT_WRIST`) dwells steadily within `0.15 m` of the cued station for `0.30 s` (with tracking jumps `> 0.35 m` resetting dwell), the screen turns to **`RETREAT`**; once all tracked keypoints withdraw behind the workbench (`x >= 0.60 m` for `0.30 s`), the next station marker appears immediately.
- If you compare multiple parameter sets, keep `--seed 2026` identical across runs.

---

### Changing Controller Parameter File & Rank

By default, `config/hri_validation_program.yaml` loads **`params_csv/best_trials_capsule_no_tube.csv`** with **`rank: 10`**. You can switch parameter files, ranks, or Optuna trial numbers in two ways:

1. **Via CLI flags (recommended during a test session — no YAML edits required):**
   ```bash
   # Use the default file (best_trials_capsule_no_tube.csv) with rank 2 instead of rank 10
   python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --rank 2

   # Switch to a different parameter CSV file and pick rank 3
   python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live \
     --params-file params_csv/best_10_trials_v2.csv --rank 3

   # Select a specific Optuna trial number directly (overrides rank)
   python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live \
     --params-file params_csv/best_trials_capsule_no_tube.csv --trial-number 2025
   ```

2. **Via `config/hri_validation_program.yaml` (persistent default):**
   Edit the `controller:` section:
   ```yaml
   controller:
     load_from_csv: true
     params_filename: "params_csv/best_trials_capsule_no_tube.csv"
     rank: 10
     # Or comment out `rank` and select by Optuna trial number:
     # trial_number: 8375
   ```
   *(The selected `params_filename`, `rank`, and `trial_number` are automatically recorded in each run's `run_metadata.yaml`.)*

---

## 7. Output Files & Interpretation

For each test run, `hri_logger_node` creates a timestamped directory under `results/hri_validation_program/<exp>_<controller>_<mode>_<timestamp>/` containing **7 CSV files + `run_metadata.yaml`**:

- `run_metadata.yaml`: Exact parameters, seed, controller mode, `n_human_keypoints`, and `status_encoding`.
- `joint_states_<ts>.csv`: **Real** robot state recorded directly from the `/joint_states` ROS 2 callback with `msg.header.stamp` (`time, joint_i_pos, joint_i_vel, joint_i_acceleration` for `i = 0..5`; 19 columns). *(In `--sim` / `exp1` offline mode where no UR10e driver runs, `run_hri_validation` publishes simulated `joint_states`.)*
- `reference_trajectory_<ts>.csv`: Nominal trajectory reference from `joint_target` (`time, target_joint_i_pos, target_joint_i_vel, target_joint_i_acceleration` for `i = 0..5`; 19 columns).
- `commanded_joints_<ts>.csv`: CBF-filtered joint command sent to the controller from `joint_command` (`time, cmd_joint_i_pos, cmd_joint_i_vel, cmd_joint_i_acceleration` for `i = 0..5`; 19 columns).
- `cbf_results_<ts>.csv`: CBF and end-effector telemetry from `cbf_output` (`time, h_min, d_min, trajectory_error, pos_ee_x..z, vel_ee_x..z, v_r_min, v_h_min, scaling`; 13 columns).
- `human_positions_<ts>.csv`: 3D human skeleton keypoints from `human_pos_keypoints` (`time, human_keypoint_0_x..z, ..., human_keypoint_19_z`; 61 columns, `NaN`-padded when fewer keypoints are present).
- `ctrl_status_<ts>.csv`: Numeric controller feasibility status from `controller_status` (`time, status`; `0.0 = FEASIBLE`, `1.0 = UNFEASIBLE`, `2.0 = RECOVERING`).
- `episodes_summary_<ts>.csv`: One row per completed robot transition from `hri_episode_summary`:
  - `scenario_class`: `disjoint`, `crossing`, `opposing`, or `shared`
  - `time_ratio`: `T_actual_s / T_nom_s` (expected `≈ 1.00` on `disjoint` episodes)
  - `h_min_m`: Minimum barrier margin during the episode (must be `>= 0.0` for safety)
  - `max_eps_rad`: Peak soft-tube retreat norm
  - `unfeasible_steps`: Count of QP fallback steps (expected `0`)
  - `outcome`: `COMPLETED`, `SHARED_GOAL_YIELD`, `DEADLOCK`, or `TRUNCATED`

*(Pass `--no-ros-logs` to `run_hri_validation.py` if you ever want to run without publishing logging topics.)*
