# Sharework Cell — HRI Safety & Performance Validation Program

This guide is a complete, step-by-step manual to prepare, verify, execute, and analyze the full Human–Robot Interaction (HRI) experimental campaign for **IEEE T-ASE** on the **Sharework Collaborative Cell** (ceiling-mounted UR10e + ZED 2 / RealSense skeleton tracking) using `BCFOptimalController`. It is written so someone unfamiliar with the codebase can run every experiment and generate all paper figures and LaTeX tables.

---

## 1. Overview of the Validation Program

The campaign evaluates two competing objectives on the UR10e manipulator at **500 Hz** (`Tc = 0.002 s`):
1. **Physical Safety:** Keeping the full 4-link volumetric capsule chain (`forearm_link → wrist_1_link → wrist_2_link → tool0`, radius `0.025 m`) separated from all tracked human keypoints (sphere radius `0.025 m`) above the static clearance threshold `C_0 = 0.10 m` under real sensing latency (`Tr = 0.15 s`), braking capability (`a_s = 2.5 m/s²`), and uncooperative human motion.
2. **Nominal Productivity & Motion Quality:** Minimizing unnecessary slowdowns, path deviations, and actuator acceleration spikes—especially when the operator works outside the robot's path or decelerates/retreats mid-approach.

### Evaluated Controllers & Ablations

All safety controllers share the **same capsule geometry, `C_0`, `Tr`, `a_s`, and nominal trajectory planner** for a fair apples-to-apples comparison:

| Method Label (Paper) | CLI Flags | Description | Offline (`exp1`) | Real UR10e (`exp2` & `exp3`) |
| --- | --- | --- | :---: | :---: |
| **`Proposed`** | `--controller optimal` (`--uncertainty-mode dynamic`) | Task-scaling QP with predictive Robust CBF (estimated `a_h`, interior `τ*`, dynamic margin `β σ_eff(τ*)`). | Yes | Yes |
| **`SSM-CBF`** | `--controller ssm_cbf` | Classical ISO 10218-2 barrier (`a_h ≡ 0`, monitored `v_h∥`, constant worst-case margin `C_ssm`) inside the same task-scaling QP. | Yes | Yes |
| **`SSM-MeasVel`** | `--controller ssm_meas_vel` | Classical ISO 10218-2 Eq. (2) velocity scaling with monitored `v_h∥` and constant worst-case margin `C_ssm`. | Yes | Yes |
| **`SSM-Fixed`** | `--controller ssm` | Legacy ISO 10218-2 Eq. (2) velocity scaling assuming constant `v̂_h = 1.6 m/s` and constant `C_ssm`. | Yes (ref row) | Optional |
| **`Pred-CBF (β=0)`** | `--controller optimal --uncertainty-mode none` | Ablation A: predictive CBF with uncertainty tightening removed. | Yes | **Blocked (unsafe)** |
| **`Pred-CBF (Static Δ)`** | `--controller optimal --uncertainty-mode static` | Ablation B: predictive CBF with constant worst-case margin `β σ_eff(T̄_f)`. | Yes | Optional |
| **`Nominal`** | `--controller nominal` | Unfiltered reference trajectory (no human awareness). Used solely as a 1-sentence dataset hazard check. | Yes (check only) | **Blocked (unsafe)** |

### Experiment Descriptions (Robot Trajectory, Operator Motion, and Purpose)

- **Uncertainty Calibration & Experiment 1 — Offline "Blind Human" Replay (`exp1_blind_replay`, `180 s`):**
  - *Recording phase (UR10e parked/off):* The operator stands in front of the workbench following fullscreen cues (`P1`–`P6` colored square markers ↔ black-on-white `RETREAT`), reaching naturally with their **left hand** to each cued station and withdrawing behind `x ≥ 0.60 m` on `RETREAT`, without ever dodging a moving robot.
  - *Offline replay phase:* The UR10e simulation executes continuous, fixed-seed (`--seed 2026`) stratified 6-station trajectories (`30% disjoint`, `35% crossing`, `20% opposing`, `15% shared`), replaying the exact recorded human skeleton CSV against every controller and ablation listed above.
  - *What it proves:* Eliminates human-adaptation/dodging bias, enables bit-exact A/B comparison across all 7 modes (including unsafe ablations), verifies that the recorded dataset genuinely produces collisions under `Nominal`, and provides real human tracking residuals for calibrating `(σ_p, σ_v, σ_a)` in `Σ_ψ`.

- **Experiment 2A — Live Disjoint Baseline (`exp2a_disjoint`, `75 s` × 3–5 repeats):**
  - *Robot trajectory:* Continuously cycles back and forth between the left-side stations **`P1 ↔ P2`** (`y ≈ -0.71` to `-0.44 m`).
  - *Intended operator movement:* Stand at the right (`+y`) end of the workbench and alternate reaching smoothly to **`P5`** and **`P6`** (`y ≈ +0.48` to `+0.71 m`) as cued, withdrawing behind `x ≥ 0.60 m` on each `RETREAT` cue.
  - *What it proves:* Measures false-positive conservatism—confirming `Proposed` runs near nominal speed (`time_ratio ≈ 1.00`, `~0%` CBF activation) when the operator shares the cell but stays outside the robot's swept volume.

- **Experiment 2B — Live Lateral Sweep × Reach-In Crossing (`exp2b_crossing`, `75 s` × 3–5 repeats):**
  - *Robot trajectory:* Repeatedly sweeps across the entire workbench **`P1 ↔ P6`** (automatically routed through the tucked `P3`/`P4` midpoint via-point over the rail).
  - *Intended operator movement:* Stand centered in front of the workbench and reach straight inward (`-x`) toward **`P3`** or **`P4`** as cued, then withdraw straight back on `RETREAT`.
  - *What it proves:* Validates whole-body **capsule protection** (showing forearm/wrist link activations, not just `tool0`), smooth non-monotonic crossing clearance, and bounded joint-space path fidelity.

- **Experiment 2C — Live Shared-Target Intrusion (`exp2c_intrusion`, `100 s` × 3–5 repeats):**
  - *Robot trajectory:* Cycles **`P1 ↔ P3`**, repeatedly attempting to reach the contested station **`P3`**.
  - *Intended operator movement:* Reach to **`P3`** when cued and **hold your left hand steady at `P3` for `2.5 s`** while the robot attempts to reach it; once `RETREAT` appears, withdraw behind `x ≥ 0.60 m`, then reach to **`P6`**, retreat, and repeat.
  - *What it proves:* Validates safe boundary holding (`h → 0`, `d⁰_true > C_0`) and clean, deadlock-free `SHARED_GOAL_YIELD` handling without erratic evasive excursions or oscillations.

- **Experiment 2D — Live Sudden Mid-Reach Redirection (`exp2d_redirection`, `75 s` × 3–5 repeats):**
  - *Robot trajectory:* Sweeps **`P1 ↔ P6`**.
  - *Intended operator movement:* Begin reaching toward **`P6`**; the moment the terminal prints `[REDIRECTION TRIGGER]` (and the fullscreen cue flips to **`P3`** as the robot crosses `y = -0.25 m`), **immediately redirect your left hand toward `P3`** across the robot's path. After dwelling at `P3` and seeing `RETREAT`, withdraw and repeat.
  - *What it proves:* Stress-tests **unmodeled human jerk absorption** via the dynamic `β σ_eff(τ*)` envelope, exact QP active-set engagement (`cbf_active == 1`), and deterministic braking fallback + monotonic tube recovery (`status = UNFEASIBLE → RECOVERING → FEASIBLE`) if an infeasible spike occurs.

- **Experiment 3 — Live Continuous 6-Station Asynchronous Collaboration (`exp3_stratified_live`, `240 s` × 3–5 repeats):**
  - *Robot trajectory:* Continuously transitions between stations **`P1`–`P6`** using a rolling lookahead planner and fixed-seed (`--seed 2026`) stratified draws (`30% disjoint`, `35% crossing`, `20% opposing`, `15% shared`).
  - *Intended operator movement:* Watch **only** the fullscreen cue monitor (blind to the robot's target). Reach naturally with your left hand to whichever colored station marker (`1`–`6`) appears, withdraw behind `x ≥ 0.60 m` when `RETREAT` appears, and immediately proceed to the next station cue.
  - *What it proves:* Demonstrates sustained industrial throughput, safety across all four interaction classes, motion smoothness, and strict 500 Hz (`< 2.0 ms`) real-time feasibility under realistic continuous collaboration.

---

## 2. Files & Scripts Reference

| File | Purpose |
| --- | --- |
| [config/hri_validation_program.yaml](config/hri_validation_program.yaml) | Station coordinates (`P1`–`P6`), controller/SSM/uncertainty flags, arrival tolerances, and experiment definitions. |
| [cbf_python/utils/waypoint_task_manager.py](cbf_python/utils/waypoint_task_manager.py) | Stratified/scripted schedule generator, tucked center via-point routing, rolling lookahead planner, strict left-hand box arrival tracker, and episode KPI accumulator. |
| [cbf_python/utils/hri_data_logger.py](cbf_python/utils/hri_data_logger.py) | `HriTopicPublisher` broadcasting synchronized `ros_time` telemetry (`test_start`, `joint_target`, `joint_command`, `cbf_output`, `human_pos_keypoints`, `controller_status`, `hri_run_metadata`, `hri_episode_summary`, `hri_event`). |
| [cbf_python/utils/operator_display.py](cbf_python/utils/operator_display.py) | Fullscreen operator cue display (`P1`–`P6` markers, black-on-white `RETREAT`, and dark `NO STATION` idle screen). |
| [cbf_python/scripts/generate_station_markers.py](cbf_python/scripts/generate_station_markers.py) | Generates print-ready `P1`–`P6` PNGs (`16 cm × 16 cm`, 300 DPI) and a 6-page A4 PDF. |
| [cbf_python/experiments/hri_logger_node.py](cbf_python/experiments/hri_logger_node.py) | Standalone ROS 2 logger node subscribing to real `/joint_states` and all telemetry topics to write all 8 CSV files + `run_metadata.yaml`. |
| [cbf_python/experiments/verify_hri_preflight.py](cbf_python/experiments/verify_hri_preflight.py) | Pre-flight joint-limit, Pinocchio 3D collision check (42 trajectories), and optional read-only ROS 2 topic check. |
| [cbf_python/experiments/test_station_detection.py](cbf_python/experiments/test_station_detection.py) | Read-only fullscreen station-detection test (no robot motion, no recording; strictly left-hand keypoint `index 7`). |
| [cbf_python/experiments/record_blind_human.py](cbf_python/experiments/record_blind_human.py) | Records a non-yielding 6-station human skeleton CSV while the UR10e is parked/off, with fullscreen `P1`–`P6` ↔ `RETREAT` cueing. |
| [cbf_python/experiments/run_hri_validation.py](cbf_python/experiments/run_hri_validation.py) | Main runner for Experiments 1, 2A–2D, and 3 (both `--sim` offline and live hardware) across all controller/ablation modes. |
| [cbf_python/scripts/generate_paper_plots_and_tables.py](cbf_python/scripts/generate_paper_plots_and_tables.py) | Generates standalone IEEE T-ASE PDF figures (one plot per PDF, no subplots) and per-section LaTeX `table_*.txt` files under `images/Section_V-A/` .. `images/Section_V-F/`. |

---

## 3. Environment Setup

Run all commands from the repository root with your ROS 2 environment and Python virtualenv sourced:

```bash
cd <path/to/cbf_python>
source /opt/ros/<ros_distro>/setup.bash
source <path/to/venv>/bin/activate
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

> **Important:** If your ROS workspace `install/` directory contains an older build of `cbf_python`, keep `export PYTHONPATH="$(pwd):${PYTHONPATH}"` set (or rebuild with `colcon build --packages-select cbf_python` / `pip install -e . --no-deps`) so Python always imports the latest source tree.

---

## 4. Physical Workbench Setup (`P1`–`P6`) & Fullscreen Operator Cueing

### Printable Station Markers
Ready-to-print square markers (`P1`–`P6`, `16 cm × 16 cm` at 300 DPI) are stored in `assets/station_markers/` (`P1.png`–`P6.png` and `stations_print_A4.pdf`). Regenerate anytime with:

```bash
python -m cbf_python.scripts.generate_station_markers
```

Tape `P1`–`P6` along the Sharework workbench (`table_0` / `rail_0`) matching the exact coordinates in [config/hri_validation_program.yaml](config/hri_validation_program.yaml):

| Station | Zone | World `(x, y, z)` [m] | Robot Joint Target `[deg]` |
| --- | --- | --- | --- |
| **P1** | Left (`-y`) | `(0.302, -0.708, 1.33)` | `[134, -65, 78, -104, 90, -45]` |
| **P2** | Left (`-y`) | `(0.297, -0.442, 1.33)` | `[119, -84.01, 102, -109, 91, -30]` |
| **P3** | Center | `(0.313, -0.127, 1.33)` | `[92, -98, 117, -109.26, 91, -3]` |
| **P4** | Center | `(0.313, +0.170, 1.34)` | `[62, -100.55, 118, -109, 91, 28.41]` |
| **P5** | Right (`+y`) | `(0.314, +0.477, 1.33)` | `[40, -88, 107, -109.85, 91, 50.76]` |
| **P6** | Right (`+y`) | `(0.313, +0.714, 1.34)` | `[30.27, -73, 89, -106.47, 91.00, 60]` |

### Fullscreen Operator Cue Monitor & `RETREAT` Phase
When `run_hri_validation.py` or `record_blind_human.py` runs (and `DISPLAY` is set), it opens an isolated fullscreen window showing **only** the operator's current cue:
1. **Reach phase:** Displays the colored square marker image (`1`–`6`) matching the physical marker on the table.
2. **Retreat phase:** Once the operator's **left hand keypoint** (`LEFT_WRIST`, ZED `BODY_18` index `7`) dwells inside the axis-aligned detection box (`±human_arrival_tol_x_m = ±0.20 m`, `±human_arrival_tol_y_m = ±0.08 m`, `±human_arrival_tol_z_m = ±0.25 m`) for `human_arrival_dwell_s = 0.10 s` (plus `2.5 s` hold in `exp2c_intrusion`) without single-step tracking jumps above `human_arrival_max_jump_m = 0.35 m`, the monitor switches to a bold black-on-white **`RETREAT`** screen until all tracked keypoints withdraw behind the workbench (`x >= human_retreat_x_m = 0.60 m` for `human_retreat_dwell_s = 0.30 s`), then immediately cues the next station.
   - *Safety controller note:* Only **station-arrival detection** is restricted to keypoint `7` (`LEFT_WRIST`). All safety controllers (`optimal`, `ssm_cbf`, `ssm_meas_vel`, `ssm`) monitor **all** valid tracked human keypoints returned by `bridge.getObstacles()`, and robot goal / shared-goal tolerances remain spherical.

Display flags:
- `--windowed-display`: Show the cue window in a `960×720` window instead of fullscreen.
- `--no-operator-display`: Disable the operator cue window (e.g., headless SSH).
- Press **`Esc`** or **`q`** inside the cue window to close it manually without stopping the controller.

---

## 5. Mandatory Pre-Flight & Preliminary Tests

Run these checks in order before moving the physical UR10e.

### Step 5.1 — Offline Kinematics & Collision Check
Verifies joint limits and all 42 `SegmentedJointTrap` transitions clear `rail_0`, portal columns, and the operator-side guardrail (`max_x_guardrail_m = 0.45 m`):

```bash
python -m cbf_python.experiments.verify_hri_preflight
```

Expected output: `PRE-FLIGHT RESULT: PASS` with exit code `0`.

### Step 5.2 — Live ROS 2 Topic Check (Before Hardware Runs)
With the UR10e driver, `forward_position_controller`, and ZED 2 / RealSense nodes running (sends **no** robot motion commands):

```bash
python -m cbf_python.experiments.verify_hri_preflight --check-ros
```

Verify both `/joint_states` and live human keypoints report `[PASS]`.

### Step 5.3 — Preliminary Fullscreen Station-Detection Test (No Robot Motion, No Recording)
Verifies physical station placement and ZED left-hand (`index 7`) tracking in real time (with Meshcat 3D digital twin showing the translucent detection boxes):

```bash
# Fullscreen live preliminary test (Ctrl+C or Esc/q to exit)
python -m cbf_python.experiments.test_station_detection

# Windowed preview without Meshcat
python -m cbf_python.experiments.test_station_detection --windowed --no-viz

# Offline dry-run against a recorded skeleton CSV
python -m cbf_python.experiments.test_station_detection --sim --no-display --duration 2.0
```

> If your ZED node publishes `BODY_34`/`BODY_38` instead of `BODY_18`, override via `--keypoint-index <idx>` or `task_manager.human_arrival_keypoint_index` in `config/hri_validation_program.yaml`.

### Step 5.4 — Offline Dry-Run (`--sim`)
Verify any live experiment safely in Meshcat using `FakeCommandBridge` before running on hardware:

```bash
python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing --sim --duration 20
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --sim --duration 30
```

---

## 6. Executing the Full Experimental Campaign (2-Terminal Workflow)

Data logging runs in a separate process (`hri_logger_node`) so the 500 Hz control loop performs zero disk I/O and `/joint_states` is recorded directly from the real UR10e driver callback.

### Terminal 1 — Start the Standalone Logger Node (Keep Running)

```bash
cd <path/to/cbf_python>
source /opt/ros/<ros_distro>/setup.bash
source <path/to/venv>/bin/activate
export PYTHONPATH="$(pwd):${PYTHONPATH}"
python -m cbf_python.experiments.hri_logger_node --output-dir results
```

Leave Terminal 1 running across the entire session. Each time Terminal 2 starts a run (`test_start=True`), `hri_logger_node` creates a new timestamped folder and opens all 8 CSV files + `run_metadata.yaml`; on completion or `Ctrl+C` (`test_start=False`), it flushes and closes them cleanly.

---

### Terminal 2 — Step-by-Step Test Campaign

#### 6.1 — Record Blind-Human CSV (for Calibration & Experiment 1)
1. **Park or power off the UR10e.** Start only the ZED 2 / RealSense skeleton tracking nodes.
2. Record 3 minutes of natural, non-yielding human reaches following the fullscreen cue monitor (pass `--hz 30` if your ZED runs at 30 FPS to avoid duplicate rows):
   ```bash
   python -m cbf_python.experiments.record_blind_human --duration 180 --seed 2026 --hz 30
   ```
3. Note the saved path (referred to below as `$CSV`), e.g.:
   ```bash
   export CSV="cbf_python/skeleton_vectors/blind_human_<timestamp>.csv"
   ```

#### 6.2 — Experiment 1: Offline Blind-Human Replay (All 7 Modes)
Runs safely offline with zero hardware risk and exact repeatability across all methods and ablations:

```bash
# 1. Proposed (predictive Robust CBF, dynamic beta*sigma_eff(tau*))
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller optimal --uncertainty-mode dynamic --csv "$CSV" --no-viz

# 2. Classical ISO 10218 SSM-CBF (monitored v_h, a_h=0, static margin, same QP)
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller ssm_cbf --csv "$CSV" --no-viz

# 3. Classical ISO 10218-2 SSM velocity scaling (monitored v_h, static margin)
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller ssm_meas_vel --csv "$CSV" --no-viz

# 4. Legacy ISO 10218-2 SSM velocity scaling (constant v_h = 1.6 m/s, static margin)
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller ssm --csv "$CSV" --no-viz

# 5. Ablation A: Predictive CBF with NO uncertainty tightening (beta = 0, offline only)
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller optimal --uncertainty-mode none --csv "$CSV" --no-viz

# 6. Ablation B: Predictive CBF with constant worst-case margin (static beta*sigma_eff(T_f_bar))
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller optimal --uncertainty-mode static --csv "$CSV" --no-viz

# 7. Dataset sanity check: Unfiltered Nominal (offline only, NOT a competing method)
python -m cbf_python.experiments.run_hri_validation --exp exp1_blind_replay --controller nominal --csv "$CSV" --no-viz
```

*(Optional: you can also run `--controller ssm_cbf_fixed` for constant-`v_h` SSM-CBF inside the QP.)*

#### 6.3 — Experiment 2A–2D: Real-Robot Controlled Stress Tests

**Safety Checklist (Before Every Live Run):**
- Test supervisor holds the physical **E-Stop** at all times.
- UR10e Polyscope safety planes are active around `table_0`, `rail_0`, and portal columns (`run_hri_validation.py` warns if `tool0` approaches `z < 1.15 m`, `x > 0.45 m`, or `|y| > 0.90 m`, but Polyscope planes are the hard physical boundary).
- Unsafe modes (`--controller nominal` and `--controller optimal --uncertainty-mode none`) are automatically blocked on real hardware.

Run **3–5 repetitions per controller** (`optimal`, `ssm_cbf`, `ssm_meas_vel`) for each scenario:

```bash
# --- Exp 2A: Disjoint Baseline (75 s) — Robot P1<->P2, Operator P5<->P6 ---
python -m cbf_python.experiments.run_hri_validation --exp exp2a_disjoint --controller optimal
python -m cbf_python.experiments.run_hri_validation --exp exp2a_disjoint --controller ssm_cbf
python -m cbf_python.experiments.run_hri_validation --exp exp2a_disjoint --controller ssm_meas_vel

# --- Exp 2B: Lateral Sweep x Reach-In Crossing (75 s) — Robot P1<->P6, Operator P3/P4 ---
python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing --controller optimal
python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing --controller ssm_cbf
python -m cbf_python.experiments.run_hri_validation --exp exp2b_crossing --controller ssm_meas_vel

# --- Exp 2C: Shared-Target Intrusion (100 s) — Robot P1<->P3, Operator holds P3 for 2.5 s then P6 ---
python -m cbf_python.experiments.run_hri_validation --exp exp2c_intrusion --controller optimal
python -m cbf_python.experiments.run_hri_validation --exp exp2c_intrusion --controller ssm_cbf
python -m cbf_python.experiments.run_hri_validation --exp exp2c_intrusion --controller ssm_meas_vel

# --- Exp 2D: Sudden Mid-Reach Redirection (75 s) — Robot P1<->P6, Operator P6 -> P3 at trigger ---
python -m cbf_python.experiments.run_hri_validation --exp exp2d_redirection --controller optimal
python -m cbf_python.experiments.run_hri_validation --exp exp2d_redirection --controller ssm_cbf
python -m cbf_python.experiments.run_hri_validation --exp exp2d_redirection --controller ssm_meas_vel
```

#### 6.4 — Experiment 3: Real-Robot Continuous 6-Station Collaboration (`240 s`)
Position the fullscreen monitor so the operator sees **only** their cue (`1`–`6` or `RETREAT`) and **cannot** see the robot's target station. Keep `--seed 2026` identical across every run (**3–5 repeats per controller**):

```bash
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller optimal --duration 240 --seed 2026
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller ssm_cbf --duration 240 --seed 2026
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live --controller ssm_meas_vel --duration 240 --seed 2026
```

*(Tip: pass `--no-viz` during live hardware runs if Meshcat competes for CPU/UI attention.)*

---

#### 6.5 — Switching Methods, Config Flags & Optuna Parameter Files

You can switch controllers and settings either via **CLI flags** (preferred during experiments—overrides YAML without editing files) or persistently in [config/hri_validation_program.yaml](config/hri_validation_program.yaml) under `controller:`:

| Config Key (`controller:`) | Valid Values | Purpose / Equivalent CLI Flag |
| --- | --- | --- |
| `cbf_mode` | `"predictive"`, `"ssm_cbf"`, `"ssm_cbf_fixed"` | Selects CBF formulation (`--controller optimal / ssm_cbf / ssm_cbf_fixed`). |
| `enable_deadline_fallback` | `true`, `false` | Activates $\Delta d_{\mathrm{miss}}$ in the barrier threshold (`C_0 + Δd_miss`) and runtime deadline-overrun fallback (`N_miss=1` ZOH hold, `N_miss>1` deadbeat braking). |
| `missed_cycle_v_r_bar` | float `[m/s]` (default `1.0`) | Conservative robot-point speed bound $\bar{v}_r$ used in $\Delta d_{\mathrm{miss}}$. |
| `missed_cycle_v_h_bar` | float `[m/s]` (default `1.6`) | Conservative human-point speed bound $\bar{v}_h$ used in $\Delta d_{\mathrm{miss}}$. |
| `missed_cycle_a_r_bar` | float `[m/s²]` (default `2.5`) | Conservative robot-point acceleration bound $\bar{a}_r$ used in $\Delta d_{\mathrm{miss}}$. |
| `missed_cycle_a_h_bar` | float `[m/s²]` (default `4.5`) | Conservative human-point acceleration bound $\bar{a}_h$ used in $\Delta d_{\mathrm{miss}}$. |
| `qp_deadline_s` | `null` or float `[s]` | Real-time cycle budget for deadline-overrun detection (`null` uses `Tc`). |
| `cbf_uncertainty_mode` | `"dynamic"`, `"none"`, `"static"` | Selects predictive barrier tightening (`--uncertainty-mode dynamic / none / static`). `none` is blocked on real hardware. |
| `ssm_use_capsules` | `true`, `false`, `null` | Aligns SSM baseline geometry with the capsule chain (`null` inherits `use_capsules`). |
| `ssm_margin` | `null` or float `[m]` | Constant SSM separation margin (`null` computes worst-case `C_0 + β σ_eff(T̄_f)`). |
| `ssm_human_max_speed` | float `[m/s]` (default `1.6`) | Worst-case human speed used by `ssm` and `ssm_cbf_fixed`. |
| `ssm_use_measured_velocity` | `true`, `false` | Uses monitored human closing velocity (`--controller ssm_meas_vel` forces `true`; `--controller ssm` forces `false`). |
| `use_capsules` | `true`, `false` | Enables volumetric link-capsule distance checking in the CBF-QP. |
| `load_from_csv` | `true`, `false` | Loads Optuna QP weights from `params_filename` (otherwise uses inline fallback values). |
| `params_filename` | relative CSV path | Optuna CSV file (override with `--params-file <path>`). |
| `rank` | 1-indexed int | Picks row rank from Optuna CSV (override with `--rank <n>`). |
| `trial_number` | int (comment out `rank`) | Picks a specific Optuna trial ID (override with `--trial-number <id>`). |

Example parameter override:
```bash
python -m cbf_python.experiments.run_hri_validation --exp exp3_stratified_live \
  --params-file params_csv/best_trials_tau_low_smoothness.csv --rank 1 --duration 240 --seed 2026
```

---

## 7. Output Files & Telemetry Schema

For each run, `hri_logger_node` creates `results/experiment_<1|2a-d|3>_<method_name>_<YYYYMMDD_HHMMSS>/` (for example, `results/experiment_1_proposed_20261225_143012/` or `results/experiment_2d_ssm_cbf_20261225_150500/`) containing **8 CSV files + `run_metadata.yaml`**. All timestamps are synchronized via `ros_time` (`bridge.get_clock().now()` on live hardware, `t0_ros + t` in `--sim`):

- **`run_metadata.yaml`**: Exact experiment ID, controller, `cbf_mode`, `cbf_uncertainty_mode`, safety/capsule/SSM parameters, Optuna CSV/rank/trial ID, seed, and `status_encoding`.
- **`joint_states_<ts>.csv`** (19 cols): Actual robot state directly from `/joint_states` (`time`, `joint_i_pos`, `joint_i_vel`, `joint_i_acceleration` for `i=0..5`). *(Simulated in offline runs.)*
- **`reference_trajectory_<ts>.csv`** (19 cols): Nominal planner reference (`joint_target`, stamped with `ros_time`).
- **`commanded_joints_<ts>.csv`** (19 cols): Controller-commanded joints (`joint_command`, stamped with `ros_time`).
- **`cbf_results_<ts>.csv`** (28 cols): Full barrier, dynamic uncertainty, active-set, and timing telemetry:
  `time, ros_time, h_min, d_min, d_true_min, robust_margin, tau_star, tau_branch_id, trajectory_error, cart_traj_error, max_tube_ratio, pos_ee_x..z, vel_ee_x..z, v_r_min, v_h_min, a_h_min, scaling, cbf_active, cbf_dual_max, crit_seg_idx, crit_kp_idx, qp_solve_ms, loop_total_ms, deadline_missed`
  - `tau_branch_id`: `0=dt`, `1=tau1`, `2=Tr`, `3=tau2`, `4=Tf`.
  - `cbf_active`: exact QP active-set indicator (`1.0` if any CBF row has dual multiplier `> 1e-9`).
  - `d_true_min`: global minimum capsule-to-keypoint surface distance across all pairs.
- **`human_positions_<ts>.csv`** (62 cols for 20 keypoints): `time, ros_time, human_keypoint_0_x..z, ..., human_keypoint_19_z` (`NaN`-padded).
- **`ctrl_status_<ts>.csv`** (3 cols): `time, ros_time, status` (`0=FEASIBLE`, `1=UNFEASIBLE`, `2=RECOVERING`).
- **`episodes_summary_<ts>.csv`** (17 cols): One row per robot segment (`episode_id, experiment, scenario_class, P_r_start, P_r_goal, P_h_goal, T_nom_s, T_actual_s, time_ratio, h_min_m, d_true_min_m, min_scaling, max_eps_rad, max_tube_ratio, cbf_active_pct, unfeasible_steps, outcome`).
- **`events_<ts>.csv`** (8 cols): Discrete experiment event markers (`time, ros_time, event_type, r_start, r_goal, h_goal, human_phase, detail`), e.g., `EXPERIMENT_START`, `REDIRECTION_TRIGGER`, `HUMAN_RETREAT_CUE`, `HUMAN_REACH_CUE`, `ROBOT_SWITCH`.

*(Pass `--no-ros-logs` to `run_hri_validation.py` to disable telemetry publishing.)*

---

## 8. Generating All T-ASE Plots & Overleaf LaTeX Tables

Once your runs are saved under `results/` (as `results/experiment_<1|2a-d|3>_<method_name>_<YYYYMMDD_HHMMSS>/`), generate **standalone PDF figures (strictly one plot per file—ready to compose in Overleaf)** and per-section copy-pasteable LaTeX table `.txt` files under `images/Section_V-A/` .. `images/Section_V-F/` using:

```bash
python -m cbf_python.scripts.generate_paper_plots_and_tables \
  --results-dir results \
  --blind-human-csv "$CSV" \
  --config config/hri_validation_program.yaml \
  --output-dir images
```

Useful optional flags:
- `--no-usetex`: Disable LaTeX rendering in matplotlib (faster preview or if TeX is unavailable).
- `--zoom-window 12.0 15.0`: Manually override the zoom window `[t_start, t_end]` for Exp 2D detail plots (auto-centered on the peak hazard / infeasible / redirection event by default).
- `--calib-kp 7`: Keypoint index used for the empirical uncertainty calibration figure/table (default `7` = `LEFT_WRIST`).

Outputs are organized by paper subsection under `images/` (any figure whose source runs are missing is cleanly skipped; missing table rows are marked `--` with `% TODO` comments so every `.txt` compiles in Overleaf):
- **`images/Section_V-A/`**: `table_I_params.txt` (`tab:params`)
- **`images/Section_V-B/`**: `fig_calib_prediction_error_vs_horizon.pdf`, `fig_calib_empirical_coverage.pdf`, `table_II_calibration.txt` (`tab:calibration`)
- **`images/Section_V-C/`**: `fig_exp1_speed_vs_distance.pdf`, `fig_exp1_ablation_throughput_vs_clearance.pdf`, `table_III_exp1.txt` (`tab:exp1`)
- **`images/Section_V-D/`**: `fig_exp2d_distance_and_margin*.pdf`, `fig_exp2d_kinematics_and_tau*.pdf`, `fig_exp2d_control_scaling_tube*.pdf`, `fig_exp2d_actuator_effort.pdf`, `fig_exp2b_xy_trajectory_*.pdf`, `fig_exp2b_actuator_effort.pdf`, `fig_exp2c_shared_target_distance.pdf`, `table_IV_exp2.txt` (`tab:exp2`)
- **`images/Section_V-E/`**: `fig_exp3_time_ratio_by_class.pdf`, `fig_exp3_clearance_by_class.pdf`, `fig_exp3_tracking_error_boxplot.pdf`, `fig_exp3_actuator_effort_boxplot.pdf`, `table_V_exp3.txt` (`tab:exp3`)
- **`images/Section_V-F/`**: `fig_realtime_solve_time_cdf.pdf`, `table_VI_timing.txt` (`tab:timing`)
