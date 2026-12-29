"""
Waypoint Task Manager for the Sharework HRI Validation Program
================================================================

What this module does
---------------------
Coordinates dynamic point-to-point motion between six physical workbench
stations (P1-P6) for both the UR10e robot and the human operator during
experiments, while accumulating per-episode safety and efficiency KPIs.

How it works
------------
1. Loads the six station definitions (joint angles in degrees, 3D Cartesian
   positions, and workspace zone: left/center/right) from YAML.
2. Depending on the active experiment:
   - Scripted Tier 1 tests (exp2a-exp2d): steps through deterministic robot
     and human station cycles, including shared-goal holds (exp2c) and
     mid-sweep redirection triggers (exp2d).
   - Stratified Tier 2 tests (exp1, exp3): uses a fixed-seed NumPy PRNG to
     sample balanced interaction classes (30% disjoint, 35% crossing,
     20% opposing, 15% shared goal) and updates robot and human targets
     asynchronously as each agent arrives.
3. Plans single-segment trapezoidal joint trajectories (`SegmentedJointTrap`)
   and switches the robot to the next target only once settled (`trajectory_time
   >= T_nom`, joint position error <= tol, velocity norm <= tol) or if a
   3.0 s stall / shared-goal yield timeout occurs.
4. Detects human arrival automatically when strictly the left hand keypoint
   (ZED BODY_18 LEFT_WRIST, index 7) remains within the axis-aligned box
   (`human_arrival_tol_x_m`, `human_arrival_tol_y_m`, `human_arrival_tol_z_m`)
   centered on the cued station `P_h` for `human_arrival_dwell_s` seconds
   without exceeding `human_arrival_max_jump_m` between updates. Robot target
   and shared-goal tolerances remain spherical.

How to use it
-------------
This module is imported by `run_hri_validation.py` (and `verify_hri_preflight.py`
/ `record_blind_human.py` via `load_stations`):

    from cbf_python.utils.waypoint_task_manager import WaypointTaskManager, load_stations

    stations = load_stations(prog_cfg)
    task_mgr = WaypointTaskManager(
        experiment_name="exp3_stratified_live",
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=cfg.Dq_max * 0.25,
        ddq_max=cfg.DDq_max * 0.125,
    )
    planner, t_nom, cue = task_mgr.initialize_first_segment(q_home)
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cbf_python.trajectory.joint_interpolator import SegmentedJointTrap


# Canonical ZED BODY_18 LEFT_WRIST index used for strict left-hand arrival detection.
DEFAULT_LEFT_HAND_KEYPOINT_INDEX = 7

# Default axis-aligned box half-extents [m] around each station for human arrival
# detection (tight in X/Y, taller in Z to absorb height estimation variance).
DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M = (0.08, 0.08, 0.25)


def _validate_tol_xyz(tol_xyz: Any) -> np.ndarray:
    arr = np.asarray(tol_xyz, dtype=float).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        raise ValueError(
            f"Human arrival box tolerances must be 3 finite positive values (x, y, z), got {tol_xyz!r}."
        )
    return arr.copy()


def parse_human_arrival_tol_xyz(tm_cfg: Dict[str, Any]) -> np.ndarray:
    """Resolve per-axis human arrival box half-extents [m] from task_manager config."""
    if "human_arrival_tol_xyz_m" in tm_cfg:
        base = _validate_tol_xyz(tm_cfg["human_arrival_tol_xyz_m"])
    elif any(
        k in tm_cfg
        for k in ("human_arrival_tol_x_m", "human_arrival_tol_y_m", "human_arrival_tol_z_m")
    ):
        base = np.array(DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M, dtype=float)
    elif "human_arrival_radius_m" in tm_cfg:
        r = float(tm_cfg["human_arrival_radius_m"])
        base = _validate_tol_xyz((r, r, r))
    else:
        base = np.array(DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M, dtype=float)

    if "human_arrival_tol_x_m" in tm_cfg:
        base[0] = float(tm_cfg["human_arrival_tol_x_m"])
    if "human_arrival_tol_y_m" in tm_cfg:
        base[1] = float(tm_cfg["human_arrival_tol_y_m"])
    if "human_arrival_tol_z_m" in tm_cfg:
        base[2] = float(tm_cfg["human_arrival_tol_z_m"])

    return _validate_tol_xyz(base)

# Canonical column order for per-episode summary CSVs written by hri_logger_node
# or save_episodes_csv().
EPISODE_CSV_HEADER = [
    "episode_id",
    "experiment",
    "scenario_class",
    "P_r_start",
    "P_r_goal",
    "P_h_goal",
    "T_nom_s",
    "T_actual_s",
    "time_ratio",
    "h_min_m",
    "d_true_min_m",
    "min_scaling",
    "max_eps_rad",
    "max_tube_ratio",
    "cbf_active_pct",
    "unfeasible_steps",
    "outcome",
]


@dataclass(frozen=True)
class Station:
    """Immutable definition of a physical workbench station (P1-P6)."""

    name: str
    q_rad: np.ndarray  # 6-DoF UR10e joint configuration [rad]
    xyz: np.ndarray    # Nominal tool0 world position [m]
    zone: str          # Workspace sector: "left", "center", or "right"


def load_stations(cfg_dict: Dict[str, Any]) -> Dict[str, Station]:
    """Parse P1-P6 station definitions from hri_validation_program.yaml."""
    raw = cfg_dict.get("stations", {})
    if not raw:
        raise ValueError("Configuration must define a non-empty 'stations' mapping.")
    stations: Dict[str, Station] = {}
    for name, entry in raw.items():
        # Convert joint targets from human-readable degrees in YAML to radians.
        q_rad = np.deg2rad(np.asarray(entry["q_deg"], dtype=np.float64))
        xyz = np.asarray(entry["xyz"], dtype=np.float64)
        zone = str(entry.get("zone", "center"))
        stations[str(name)] = Station(name=str(name), q_rad=q_rad, xyz=xyz, zone=zone)
    return stations


def _append_station_leg_waypoints(
    planner: SegmentedJointTrap,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    stations: Dict[str, Station],
    via_sweep_deg: float = 55.0,
) -> None:
    """Append [optional P3/P4 tucked center via-point, q_goal] to planner."""
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    if "P3" in stations and "P4" in stations:
        q_center = 0.5 * (stations["P3"].q_rad + stations["P4"].q_rad)
        q1_min, q1_max = min(q0[0], q1[0]), max(q0[0], q1[0])
        if abs(q1[0] - q0[0]) > np.deg2rad(via_sweep_deg) and (q1_min < q_center[0] < q1_max):
            planner.addWayPoint(q_center)
    planner.addWayPoint(q1)


def plan_station_segment(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    dq_max: np.ndarray,
    ddq_max: np.ndarray,
    stations: Dict[str, Station],
    via_sweep_deg: float = 55.0,
) -> Tuple[SegmentedJointTrap, float]:
    """Build a SegmentedJointTrap from q_start to q_goal with tucked center via-point routing.

    Long cross-table sweeps (|Delta q1| > via_sweep_deg spanning past the P3/P4 midpoint)
    swing forward toward the operator edge if interpolated directly in joint space;
    inserting the P3/P4 midpoint keeps tool0 cleanly over the workbench rail.
    """
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)

    planner = SegmentedJointTrap(Dq_max=dq_max, DDq_max=ddq_max)
    planner.addWayPoint(q0)
    _append_station_leg_waypoints(planner, q0, q1, stations, via_sweep_deg=via_sweep_deg)

    t_nom = float(planner.computeTime())
    # Guard against zero-duration segments if start == goal
    return planner, max(t_nom, 1e-3)


def plan_rolling_station_segments(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    q_next: np.ndarray,
    dq_max: np.ndarray,
    ddq_max: np.ndarray,
    stations: Dict[str, Station],
    via_sweep_deg: float = 55.0,
) -> Tuple[SegmentedJointTrap, float, float]:
    """Build a 2-leg rolling SegmentedJointTrap: (q_start -> q_goal -> q_next).

    Returns (planner, t_leg1, t_total) so the runner can seamlessly transition
    into Leg 2 at trajectory_time == t_leg1 without pausing at q_goal.
    """
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    q2 = np.asarray(q_next, dtype=np.float64)

    planner = SegmentedJointTrap(Dq_max=dq_max, DDq_max=ddq_max)
    planner.addWayPoint(q0)
    _append_station_leg_waypoints(planner, q0, q1, stations, via_sweep_deg=via_sweep_deg)
    n_leg1_segs = len(planner._wps) - 1
    _append_station_leg_waypoints(planner, q1, q2, stations, via_sweep_deg=via_sweep_deg)

    t_total = float(planner.computeTime())
    t_leg1 = float(sum(seg["T_seg"] for seg in planner._segments[:n_leg1_segs]))
    return planner, max(t_leg1, 1e-3), max(t_total, 1e-3)


def extract_keypoint_positions(
    obs_pos: Optional[np.ndarray],
    keypoint_index: int = DEFAULT_LEFT_HAND_KEYPOINT_INDEX,
) -> np.ndarray:
    """Return finite (1, 3) position for exact keypoint_index, or empty (0, 3)."""
    idx = int(keypoint_index)
    if obs_pos is None or idx < 0:
        return np.zeros((0, 3), dtype=float)
    arr = np.asarray(obs_pos, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or idx >= arr.shape[0]:
        return np.zeros((0, 3), dtype=float)
    pt = arr[idx : idx + 1]
    if not np.all(np.isfinite(pt)):
        return np.zeros((0, 3), dtype=float)
    return pt.copy()


def _finite_points(pts: Optional[np.ndarray]) -> np.ndarray:
    """Normalize an optional point array to finite shape (M, 3)."""
    if pts is None:
        return np.zeros((0, 3), dtype=float)
    arr = np.asarray(pts, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=float)
    arr = arr.reshape(-1, 3)
    mask = np.all(np.isfinite(arr), axis=1)
    return arr[mask] if np.any(mask) else np.zeros((0, 3), dtype=float)


class LeftHandStationTracker:
    """Detects which workbench station the operator's left hand is dwelling on.

    Enforces:
      - Left-hand keypoint positions only (caller supplies filtered LEFT_WRIST points).
      - Axis-aligned 3D box containment (`arrival_tol_xyz_m`) centered on each station.
      - Continuous dwell inside the box for `arrival_dwell_s`.
      - Single-step jump rejection (`max_jump_m`) to ignore ZED blurs and teleport spikes.
    """

    def __init__(
        self,
        stations: Dict[str, Station],
        *,
        arrival_tol_xyz_m: Optional[Any] = None,
        arrival_radius_m: Optional[float] = None,
        arrival_dwell_s: float = 0.30,
        max_jump_m: float = 0.35,
    ) -> None:
        self.stations = dict(stations)
        self._station_items: List[Tuple[str, np.ndarray]] = [
            (name, np.asarray(st.xyz, dtype=float))
            for name, st in sorted(self.stations.items())
        ]
        if arrival_tol_xyz_m is not None:
            self.arrival_tol_xyz_m = _validate_tol_xyz(arrival_tol_xyz_m)
        elif arrival_radius_m is not None:
            r = float(arrival_radius_m)
            self.arrival_tol_xyz_m = _validate_tol_xyz((r, r, r))
        else:
            self.arrival_tol_xyz_m = np.array(DEFAULT_HUMAN_ARRIVAL_TOL_XYZ_M, dtype=float)
        self.arrival_dwell_s = float(arrival_dwell_s)
        self.max_jump_m = float(max_jump_m)

        self._active_station: Optional[str] = None
        self._candidate_station: Optional[str] = None
        self._dwell_s: float = 0.0
        self._last_hand_pos: Optional[np.ndarray] = None

    @property
    def active_station(self) -> Optional[str]:
        return self._active_station

    @property
    def candidate_station(self) -> Optional[str]:
        return self._candidate_station

    @property
    def dwell_s(self) -> float:
        return self._dwell_s

    def reset(self) -> None:
        self._active_station = None
        self._candidate_station = None
        self._dwell_s = 0.0
        self._last_hand_pos = None

    def update(
        self,
        dt: float,
        left_hand_pts: Optional[np.ndarray],
    ) -> Tuple[Optional[str], Optional[str], float, float]:
        """Advance tracker using only finite left-hand keypoints.

        Returns (active_station, nearest_station, min_dist_m, dwell_s).
        """
        pts = _finite_points(left_hand_pts)
        if pts.shape[0] == 0 or not self._station_items:
            self.reset()
            return None, None, math.inf, 0.0

        euclid_station: Optional[str] = None
        euclid_dist = math.inf
        euclid_pt: Optional[np.ndarray] = None

        hit_station: Optional[str] = None
        hit_norm_d = math.inf
        hit_dist = math.inf
        hit_pt: Optional[np.ndarray] = None

        tol = self.arrival_tol_xyz_m[None, :]
        for st_name, st_xyz in self._station_items:
            deltas = np.abs(pts - st_xyz[None, :])
            dists = np.linalg.norm(pts - st_xyz[None, :], axis=1)
            best_e = int(np.argmin(dists))
            d_val = float(dists[best_e])
            if d_val < euclid_dist:
                euclid_dist = d_val
                euclid_station = st_name
                euclid_pt = pts[best_e]

            inside_mask = np.all(deltas <= tol, axis=1)
            if np.any(inside_mask):
                norm_d = np.max(deltas / tol, axis=1)
                inside_idx = np.flatnonzero(inside_mask)
                best_in_local = int(np.argmin(norm_d[inside_idx]))
                best_in = int(inside_idx[best_in_local])
                cand_norm = float(norm_d[best_in])
                cand_dist = float(dists[best_in])
                if (cand_norm < hit_norm_d) or (
                    math.isclose(cand_norm, hit_norm_d) and cand_dist < hit_dist
                ):
                    hit_station = st_name
                    hit_norm_d = cand_norm
                    hit_dist = cand_dist
                    hit_pt = pts[best_in]

        if hit_station is not None:
            nearest_station = hit_station
            min_dist = hit_dist
            closest_hand_pt = hit_pt
            inside_box = True
        else:
            nearest_station = euclid_station
            min_dist = euclid_dist
            closest_hand_pt = euclid_pt
            inside_box = False

        assert closest_hand_pt is not None
        jumped = False
        if self._last_hand_pos is not None and self.max_jump_m > 0.0:
            if float(np.linalg.norm(closest_hand_pt - self._last_hand_pos)) > self.max_jump_m:
                jumped = True

        self._last_hand_pos = closest_hand_pt.copy()

        if inside_box and nearest_station is not None:
            if jumped or nearest_station != self._candidate_station:
                self._candidate_station = nearest_station
                self._dwell_s = 0.0
                if self.arrival_dwell_s > 0.0:
                    self._active_station = None
            else:
                self._dwell_s += max(0.0, float(dt))

            if self._dwell_s >= self.arrival_dwell_s:
                self._active_station = nearest_station
        else:
            self._candidate_station = None
            self._dwell_s = 0.0
            self._active_station = None

        return self._active_station, nearest_station, float(min_dist), float(self._dwell_s)


class WaypointTaskManager:
    """Manages robot/human station schedules, segment replanning, and episode logging."""

    def __init__(
        self,
        *,
        experiment_name: str,
        stations: Dict[str, Station],
        exp_cfg: Dict[str, Any],
        tm_cfg: Dict[str, Any],
        dq_max: np.ndarray,
        ddq_max: np.ndarray,
        seed_override: Optional[int] = None,
        enable_operator_cueing: bool = True,
    ) -> None:
        self.experiment_name = experiment_name
        self.stations = stations
        self.station_names = sorted(stations.keys())
        self.exp_cfg = dict(exp_cfg)
        self.tm_cfg = dict(tm_cfg)
        self.dq_max = np.asarray(dq_max, dtype=np.float64)
        self.ddq_max = np.asarray(ddq_max, dtype=np.float64)
        self.enable_operator_cueing = bool(enable_operator_cueing)

        # Deterministic PRNG so identical seeds reproduce the exact same station
        # sequence when comparing different controllers or parameter sets.
        seed = int(seed_override if seed_override is not None else exp_cfg.get("seed", 2026))
        self.rng = np.random.default_rng(seed)

        # Settlement, human-arrival, retreat, and stall/yield thresholds from YAML
        self.robot_pos_tol = float(tm_cfg.get("robot_goal_pos_tol_rad", 0.02))
        self.robot_vel_tol = float(tm_cfg.get("robot_goal_vel_tol_rad_s", 0.05))
        self.human_arrival_kp_idx = int(
            tm_cfg.get("human_arrival_keypoint_index", DEFAULT_LEFT_HAND_KEYPOINT_INDEX)
        )
        self.human_arrival_max_jump_m = float(tm_cfg.get("human_arrival_max_jump_m", 0.35))
        self.human_arr_tol_xyz: np.ndarray = parse_human_arrival_tol_xyz(tm_cfg)
        self.human_arr_dwell = float(tm_cfg.get("human_arrival_dwell_s", 0.30))
        self.human_retreat_x = float(tm_cfg.get("human_retreat_x_m", 0.60))
        self.human_retreat_dwell = float(tm_cfg.get("human_retreat_dwell_s", 0.30))
        self.stall_scale_thresh = float(tm_cfg.get("stall_scaling_thresh", 0.05))
        self.stall_timeout = float(tm_cfg.get("stall_timeout_s", 3.0))
        self.shared_goal_rad = float(tm_cfg.get("shared_goal_radius_m", 0.70))

        # Target proportions for stratified random draws (exp1, exp3)
        self.weights = dict(
            exp_cfg.get(
                "stratified_weights",
                {"disjoint": 0.30, "crossing": 0.35, "opposing": 0.20, "shared": 0.15},
            )
        )

        # Current active targets and episode geometry label
        self.r_start: str = "HOME"
        self.r_goal: str = "P1"
        self.r_next: str = "P2"
        self.h_goal: str = "P5"
        self.human_phase: str = "REACH"
        self.scenario_class: str = "disjoint"

        # Indices / state flags for deterministic Tier 1 experiments
        self._r_cycle_idx = 0
        self._r_lookahead_idx = 0
        self._h_cycle_idx = 0
        self._redir_triggered = False

        # Dwell / stall timers [s]
        self._human_dwell_s = 0.0
        self._retreat_dwell_s = 0.0
        self._human_hold_s = 0.0
        self._stall_timer_s = 0.0
        self._last_hand_pos: Optional[np.ndarray] = None

        # Active 2-leg rolling joint trajectory (current -> r_goal -> r_next)
        self.planner: Optional[SegmentedJointTrap] = None
        self.T_nom: float = 1.0
        self.T_total: float = 1.0
        self.last_switch_was_continuous: bool = False
        self.last_switch_time_shift: float = 0.0

        # Per-episode KPI accumulators
        self.episode_id = 0
        self.episodes: List[Dict[str, Any]] = []
        self.last_events: List[Dict[str, Any]] = []
        self._ep_elapsed_s = 0.0
        self._ep_h_min = math.inf
        self._ep_d_true_min = math.inf
        self._ep_min_scaling = 1.0
        self._ep_max_eps = 0.0
        self._ep_max_tube_ratio = 0.0
        self._ep_cbf_steps = 0
        self._ep_total_steps = 0
        self._ep_unfeasible_steps = 0

    def plan_segment(self, q_start: np.ndarray, q_goal: np.ndarray) -> Tuple[SegmentedJointTrap, float]:
        """Build a SegmentedJointTrap from q_start to q_goal (via center corridor on long sweeps)."""
        return plan_station_segment(
            q_start=q_start,
            q_goal=q_goal,
            dq_max=self.dq_max,
            ddq_max=self.ddq_max,
            stations=self.stations,
        )

    def plan_rolling_segment(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        q_next: np.ndarray,
    ) -> Tuple[SegmentedJointTrap, float, float]:
        """Build a 2-leg rolling SegmentedJointTrap (q_start -> q_goal -> q_next)."""
        return plan_rolling_station_segments(
            q_start=q_start,
            q_goal=q_goal,
            q_next=q_next,
            dq_max=self.dq_max,
            ddq_max=self.ddq_max,
            stations=self.stations,
        )

    def _select_next_robot_station(self, from_station: str) -> str:
        """Choose the lookahead station to follow `from_station`."""
        if self.experiment_name in ("exp2a_disjoint", "exp2b_crossing", "exp2c_intrusion", "exp2d_redirection"):
            default_cyc = ["P1", "P6"] if self.experiment_name == "exp2d_redirection" else ["P1", "P2"]
            r_cyc = list(self.exp_cfg.get("robot_cycle", default_cyc))
            self._r_lookahead_idx = (self._r_lookahead_idx + 1) % len(r_cyc)
            return r_cyc[self._r_lookahead_idx]

        # Stratified experiments (exp1, exp3): sample class and pick next station != from_station
        classes = ["disjoint", "crossing", "opposing", "shared"]
        probs = np.array([float(self.weights.get(c, 0.25)) for c in classes], dtype=float)
        probs = probs / probs.sum()
        desired = str(self.rng.choice(classes, p=probs))

        left_pts = [n for n in self.station_names if self.stations[n].zone == "left"]
        right_pts = [n for n in self.station_names if self.stations[n].zone == "right"]
        others = [n for n in self.station_names if n != from_station] or self.station_names

        if not self.enable_operator_cueing:
            if desired == "crossing":
                from_zone = self.stations[from_station].zone
                if from_zone == "left":
                    pool = right_pts
                elif from_zone == "right":
                    pool = left_pts
                else:
                    pool = left_pts + right_pts
                choices = [n for n in pool if n != from_station] or others
                return str(self.rng.choice(choices))
            return str(self.rng.choice(others))

        if desired == "shared" and self.h_goal != from_station:
            return self.h_goal

        if desired == "disjoint":
            h_zone = self.stations[self.h_goal].zone
            pool = right_pts if h_zone == "left" else (left_pts if h_zone == "right" else others)
            choices = [n for n in pool if n != from_station] or others
            return str(self.rng.choice(choices))

        if desired == "crossing":
            from_zone = self.stations[from_station].zone
            if from_zone == "left":
                pool = right_pts
            elif from_zone == "right":
                pool = left_pts
            else:
                pool = left_pts + right_pts
            choices = [n for n in pool if n != from_station] or others
            return str(self.rng.choice(choices))

        opposing_choices = [n for n in others if n != self.h_goal] or others
        return str(self.rng.choice(opposing_choices))

    def initialize_first_segment(self, q_current: np.ndarray) -> Tuple[SegmentedJointTrap, float, str]:
        """Select initial (P_r, P_h) targets and plan the first segment from q_current."""
        if not self.enable_operator_cueing:
            if self.experiment_name in ("exp2a_disjoint", "exp2b_crossing", "exp2c_intrusion", "exp2d_redirection"):
                default_cyc = ["P1", "P6"] if self.experiment_name == "exp2d_redirection" else ["P1", "P2"]
                r_cyc = list(self.exp_cfg.get("robot_cycle", default_cyc))
                self._r_cycle_idx = 0
                self.r_goal = r_cyc[0]
            else:
                self.r_goal = str(self.rng.choice(self.station_names))
            self.r_start = "HOME"
            self.h_goal = "CSV"
            self.human_phase = "REPLAY"
            self.scenario_class = "replay"
            self._redir_triggered = False
            self._r_lookahead_idx = 0
            self.r_next = self._select_next_robot_station(self.r_goal)
            self._human_dwell_s = 0.0
            self._retreat_dwell_s = 0.0
            self._last_hand_pos = None
            self.planner, self.T_nom, self.T_total = self.plan_rolling_segment(
                q_current,
                self.stations[self.r_goal].q_rad,
                self.stations[self.r_next].q_rad,
            )
            self.last_switch_was_continuous = False
            self.last_switch_time_shift = 0.0
            self._reset_episode_accumulators()
            return self.planner, self.T_nom, ""

        if self.experiment_name in ("exp2a_disjoint", "exp2b_crossing", "exp2c_intrusion"):
            r_cyc = list(self.exp_cfg.get("robot_cycle", ["P1", "P2"]))
            h_cyc = list(self.exp_cfg.get("human_cycle", ["P5", "P6"]))
            self._r_cycle_idx = 0
            self._h_cycle_idx = 0
            self.r_start = "HOME"
            self.r_goal = r_cyc[0]
            self.h_goal = h_cyc[0]
            self.scenario_class = self._classify_pair(self.r_start, self.r_goal, self.h_goal)
        elif self.experiment_name == "exp2d_redirection":
            r_cyc = list(self.exp_cfg.get("robot_cycle", ["P1", "P6"]))
            self._r_cycle_idx = 0
            self.r_start = "HOME"
            self.r_goal = r_cyc[0]
            self.h_goal = str(self.exp_cfg.get("human_initial", "P6"))
            self._redir_triggered = False
            self.scenario_class = "crossing"
        else:
            # Stratified modes (exp1, exp3): draw initial targets, then preserve HOME as r_start
            self._draw_stratified_pair(update_robot=True, update_human=True)
            self.r_start = "HOME"
            self.scenario_class = self._classify_pair(self.r_start, self.r_goal, self.h_goal)

        self._r_lookahead_idx = 0
        self.r_next = self._select_next_robot_station(self.r_goal)
        self.human_phase = "REACH"
        self._human_dwell_s = 0.0
        self._retreat_dwell_s = 0.0
        self._last_hand_pos = None
        self.planner, self.T_nom, self.T_total = self.plan_rolling_segment(
            q_current,
            self.stations[self.r_goal].q_rad,
            self.stations[self.r_next].q_rad,
        )
        self.last_switch_was_continuous = False
        self.last_switch_time_shift = 0.0
        self._reset_episode_accumulators()
        cue_msg = self.format_human_cue()
        return self.planner, self.T_nom, cue_msg

    def current_display_cue(self) -> str:
        """Return the cue string currently shown on the operator monitor ('P1'..'P6', 'RETREAT', or 'NONE')."""
        if not self.enable_operator_cueing:
            return "NONE"
        return "RETREAT" if self.human_phase == "RETREAT" else self.h_goal

    def format_human_cue(self) -> str:
        """Return an unambiguous operator cue showing ONLY the human target station."""
        st = self.stations[self.h_goal]
        return (
            f"\n>>> OPERATOR CUE: REACH TO [{st.name}] "
            f"(zone={st.zone.upper()}, y={st.xyz[1]:+.2f} m, x={st.xyz[0]:+.2f} m) <<<"
        )

    def format_retreat_cue(self) -> str:
        """Return the operator cue instructing withdrawal behind the workbench."""
        return f"\n>>> OPERATOR CUE: RETREAT (withdraw behind workbench, x >= {self.human_retreat_x:.2f} m) <<<"

    def _classify_pair(self, r_start: str, r_goal: str, h_goal: str) -> str:
        """Classify (robot_segment, human_target) geometry along the workbench y-axis."""
        if h_goal not in self.stations:
            return "replay"
        if r_goal == h_goal:
            return "shared"
        if r_start not in self.stations:
            # First move from HOME: treat opposite zones as disjoint
            return "disjoint" if self.stations[r_goal].zone != self.stations[h_goal].zone else "crossing"
        y_r0 = self.stations[r_start].xyz[1]
        y_r1 = self.stations[r_goal].xyz[1]
        y_h = self.stations[h_goal].xyz[1]
        y_min, y_max = min(y_r0, y_r1), max(y_r0, y_r1)
        # Disjoint requires the human to be >= 0.40 m outside the robot sweep AND away from center forearm
        if (y_h > y_max + 0.40 or y_h < y_min - 0.40) and abs(y_h) >= 0.38:
            return "disjoint"
        if (y_min - 0.15) <= y_h <= (y_max + 0.15):
            return "crossing"
        return "opposing"

    def _draw_stratified_pair(self, *, update_robot: bool, update_human: bool) -> None:
        """Sample next target(s) according to the configured stratified class weights."""
        classes = ["disjoint", "crossing", "opposing", "shared"]
        probs = np.array([float(self.weights.get(c, 0.25)) for c in classes], dtype=float)
        probs = probs / probs.sum()
        desired = str(self.rng.choice(classes, p=probs))

        left_pts = [n for n in self.station_names if self.stations[n].zone == "left"]
        center_pts = [n for n in self.station_names if self.stations[n].zone == "center"]
        right_pts = [n for n in self.station_names if self.stations[n].zone == "right"]

        if desired == "shared":
            # Intentional target overlap (P_h == P_r) to test safe standoff yielding
            candidates = [n for n in self.station_names if n != self.r_goal]
            target = str(self.rng.choice(candidates))
            if update_robot:
                self.r_start = self.r_goal
                self.r_goal = target
            if update_human:
                self.h_goal = self.r_goal if not update_robot else target
            self.scenario_class = "shared"
            return

        if desired == "disjoint":
            # Keep robot on left/right end and place human on the opposite end
            if update_robot:
                self.r_start = self.r_goal
                pool = left_pts if self.rng.random() < 0.5 else right_pts
                choices = [n for n in pool if n != self.r_start] or pool
                self.r_goal = str(self.rng.choice(choices))
            if update_human:
                r_zone = self.stations[self.r_goal].zone
                h_pool = right_pts if r_zone == "left" else left_pts
                self.h_goal = str(self.rng.choice(h_pool))
            self.scenario_class = "disjoint"
            return

        if desired == "crossing":
            # Sweep robot across the cell while placing human in the center corridor
            if update_robot:
                self.r_start = self.r_goal
                if self.stations[self.r_start].zone == "left":
                    pool = right_pts
                elif self.stations[self.r_start].zone == "right":
                    pool = left_pts
                else:
                    pool = left_pts + right_pts
                choices = [n for n in pool if n != self.r_start] or self.station_names
                self.r_goal = str(self.rng.choice(choices))
            if update_human:
                pool = [n for n in center_pts if n != self.r_goal] or center_pts
                self.h_goal = str(self.rng.choice(pool))
            self.scenario_class = "crossing"
            return

        # Opposing / general non-shared fallback
        if update_robot:
            self.r_start = self.r_goal
            choices = [n for n in self.station_names if n != self.r_start]
            self.r_goal = str(self.rng.choice(choices))
        if update_human:
            choices = [n for n in self.station_names if n != self.r_goal and n != self.h_goal]
            self.h_goal = str(self.rng.choice(choices or self.station_names))
        self.scenario_class = self._classify_pair(self.r_start, self.r_goal, self.h_goal)

    def _advance_robot_target(self, q_curr: np.ndarray, *, continuous: bool = True) -> None:
        """Promote lookahead station (r_goal <- r_next), draw new r_next, and rebuild rolling 2-leg plan."""
        self.r_start = self.r_goal
        self.r_goal = self.r_next
        self.r_next = self._select_next_robot_station(self.r_goal)

        if self.experiment_name == "exp2d_redirection":
            r_cyc = list(self.exp_cfg.get("robot_cycle", ["P1", "P6"]))
            # Rearm mid-sweep redirection whenever robot starts a fresh sweep toward P1
            if self.r_goal == r_cyc[0]:
                self._redir_triggered = False
            self.scenario_class = "crossing"
        else:
            self.scenario_class = self._classify_pair(self.r_start, self.r_goal, self.h_goal)

        # Continuous rebase preserves exact (nominal_q, nominal_Dq, nominal_DDq) continuity across T_leg1;
        # stall recovery replans from the robot's actual joint state q_curr.
        q_leg1_start = self.stations[self.r_start].q_rad if continuous else q_curr
        self.planner, self.T_nom, self.T_total = self.plan_rolling_segment(
            q_leg1_start,
            self.stations[self.r_goal].q_rad,
            self.stations[self.r_next].q_rad,
        )

    def _advance_human_target(self) -> str:
        """Select the human's next station and format the terminal cue string."""
        if self.experiment_name in ("exp2a_disjoint", "exp2b_crossing", "exp2c_intrusion"):
            h_cyc = list(self.exp_cfg.get("human_cycle", ["P5", "P6"]))
            self._h_cycle_idx = (self._h_cycle_idx + 1) % len(h_cyc)
            self.h_goal = h_cyc[self._h_cycle_idx]
        elif self.experiment_name == "exp2d_redirection":
            self.h_goal = str(self.exp_cfg.get("human_initial", "P6"))
        else:
            self._draw_stratified_pair(update_robot=False, update_human=True)
        return self.format_human_cue()

    def _reset_episode_accumulators(self) -> None:
        self._ep_elapsed_s = 0.0
        self._ep_h_min = math.inf
        self._ep_d_true_min = math.inf
        self._ep_min_scaling = 1.0
        self._ep_max_eps = 0.0
        self._ep_max_tube_ratio = 0.0
        self._ep_cbf_steps = 0
        self._ep_total_steps = 0
        self._ep_unfeasible_steps = 0
        self._stall_timer_s = 0.0

    def _finalize_episode(self, outcome: str) -> Dict[str, Any]:
        """Compute summary KPIs for the finished robot segment and append to history."""
        self.episode_id += 1
        cbf_pct = (100.0 * self._ep_cbf_steps / self._ep_total_steps) if self._ep_total_steps > 0 else 0.0
        h_min_val = self._ep_h_min if math.isfinite(self._ep_h_min) else 999.0
        d_true_min_val = self._ep_d_true_min if math.isfinite(self._ep_d_true_min) else 999.0
        row = {
            "episode_id": self.episode_id,
            "experiment": self.experiment_name,
            "scenario_class": self.scenario_class,
            "P_r_start": self.r_start,
            "P_r_goal": self.r_goal,
            "P_h_goal": self.h_goal,
            "T_nom_s": round(self.T_nom, 4),
            "T_actual_s": round(self._ep_elapsed_s, 4),
            "time_ratio": round(self._ep_elapsed_s / max(self.T_nom, 1e-6), 4),
            "h_min_m": round(h_min_val, 4),
            "d_true_min_m": round(d_true_min_val, 4),
            "min_scaling": round(self._ep_min_scaling, 4),
            "max_eps_rad": round(self._ep_max_eps, 5),
            "max_tube_ratio": round(self._ep_max_tube_ratio, 4),
            "cbf_active_pct": round(cbf_pct, 2),
            "unfeasible_steps": int(self._ep_unfeasible_steps),
            "outcome": outcome,
        }
        self.episodes.append(row)
        return row

    def step_update(
        self,
        *,
        dt: float,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pos: np.ndarray,
        obs_pos: np.ndarray,
        trajectory_time: float,
        scaling: float,
        h_min_step: float,
        slack: np.ndarray,
        unfeasible_status: str,
        human_hand_pos: Optional[np.ndarray] = None,
        d_true_min_step: Optional[float] = None,
        cbf_active_step: Optional[bool] = None,
        max_tube_ratio_step: Optional[float] = None,
    ) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """Update episode metrics, human arrival, and robot segment completion.

        Returns (robot_switched, human_cue_msg, completed_episode_row).
        Structured discrete events emitted during this step are stored in self.last_events.
        """
        self.last_events = []

        # Accumulate per-step safety and performance statistics
        self._ep_elapsed_s += dt
        self._ep_total_steps += 1
        if math.isfinite(h_min_step):
            self._ep_h_min = min(self._ep_h_min, float(h_min_step))
        if d_true_min_step is not None and math.isfinite(d_true_min_step):
            self._ep_d_true_min = min(self._ep_d_true_min, float(d_true_min_step))
        self._ep_min_scaling = min(self._ep_min_scaling, float(scaling))
        eps_norm = float(np.linalg.norm(slack)) if slack is not None else 0.0
        self._ep_max_eps = max(self._ep_max_eps, eps_norm)
        if max_tube_ratio_step is not None and math.isfinite(max_tube_ratio_step):
            self._ep_max_tube_ratio = max(self._ep_max_tube_ratio, float(max_tube_ratio_step))
        if cbf_active_step is not None:
            if bool(cbf_active_step):
                self._ep_cbf_steps += 1
        elif scaling < 0.98 or eps_norm > 1e-4:
            self._ep_cbf_steps += 1
        if unfeasible_status != "FEASIBLE":
            self._ep_unfeasible_steps += 1

        # 1. Sudden redirection trigger & 2. human REACH -> RETREAT -> REACH cueing
        #    (skipped entirely in offline CSV replay / simulation mode)
        human_cue: Optional[str] = None
        if self.enable_operator_cueing:
            if self.experiment_name == "exp2d_redirection" and not self._redir_triggered:
                trig_y = float(self.exp_cfg.get("redirect_trigger_y", -0.25))
                if self.r_goal == "P6" and ee_pos[1] >= trig_y:
                    self._redir_triggered = True
                    self.human_phase = "REACH"
                    self._human_dwell_s = 0.0
                    self._retreat_dwell_s = 0.0
                    self._last_hand_pos = None
                    self.h_goal = str(self.exp_cfg.get("human_redirect", "P3"))
                    human_cue = f"[REDIRECTION TRIGGER y={ee_pos[1]:+.2f}m] " + self.format_human_cue()
                    self.last_events.append({
                        "event_type": "REDIRECTION_TRIGGER",
                        "r_start": self.r_start,
                        "r_goal": self.r_goal,
                        "h_goal": self.h_goal,
                        "human_phase": self.human_phase,
                        "detail": f"y={ee_pos[1]:+.3f}",
                    })

            # 2. Automatic human REACH -> RETREAT -> next REACH cycle from live keypoints
            valid_mask = (
                np.all(np.isfinite(obs_pos), axis=1)
                if (obs_pos is not None and obs_pos.size > 0)
                else np.zeros(0, dtype=bool)
            )
            valid_pts = obs_pos[valid_mask] if np.any(valid_mask) else np.zeros((0, 3), dtype=float)

            if self.human_phase == "REACH":
                h_xyz = self.stations[self.h_goal].xyz
                if human_hand_pos is not None:
                    hand_pts = _finite_points(human_hand_pos)
                else:
                    hand_pts = extract_keypoint_positions(obs_pos, self.human_arrival_kp_idx)

                human_at_goal = False
                jumped = False
                if hand_pts.shape[0] > 0:
                    deltas = np.abs(hand_pts - h_xyz[None, :])
                    inside_mask = np.all(deltas <= self.human_arr_tol_xyz[None, :], axis=1)
                    if np.any(inside_mask):
                        norm_d = np.max(deltas / self.human_arr_tol_xyz[None, :], axis=1)
                        inside_idx = np.flatnonzero(inside_mask)
                        best_i = int(inside_idx[int(np.argmin(norm_d[inside_idx]))])
                        closest_hand = hand_pts[best_i]
                        human_at_goal = True
                    else:
                        dists = np.linalg.norm(hand_pts - h_xyz[None, :], axis=1)
                        best_i = int(np.argmin(dists))
                        closest_hand = hand_pts[best_i]
                    if self._last_hand_pos is not None and self.human_arrival_max_jump_m > 0.0:
                        if float(np.linalg.norm(closest_hand - self._last_hand_pos)) > self.human_arrival_max_jump_m:
                            jumped = True
                    self._last_hand_pos = closest_hand.copy()
                else:
                    self._last_hand_pos = None

                if human_at_goal:
                    if jumped:
                        self._human_dwell_s = 0.0
                    else:
                        self._human_dwell_s += dt
                    # Exp 2C intentionally adds a 2.5 s hold on the shared target before withdrawing
                    hold_req = float(self.exp_cfg.get("human_hold_s", 0.0)) if self.experiment_name == "exp2c_intrusion" else 0.0
                    if self._human_dwell_s >= self.human_arr_dwell + hold_req:
                        self._human_dwell_s = 0.0
                        self._retreat_dwell_s = 0.0
                        self._last_hand_pos = None
                        self.human_phase = "RETREAT"
                        human_cue = self.format_retreat_cue()
                        self.last_events.append({
                            "event_type": "HUMAN_RETREAT_CUE",
                            "r_start": self.r_start,
                            "r_goal": self.r_goal,
                            "h_goal": self.h_goal,
                            "human_phase": self.human_phase,
                            "detail": "",
                        })
                else:
                    self._human_dwell_s = 0.0
            else:
                self._last_hand_pos = None
                # RETREAT phase: wait until all tracked keypoints withdraw behind human_retreat_x (x >= threshold)
                human_retreated = (valid_pts.shape[0] == 0) or (
                    float(np.min(valid_pts[:, 0])) >= self.human_retreat_x
                )
                if human_retreated:
                    self._retreat_dwell_s += dt
                    if self._retreat_dwell_s >= self.human_retreat_dwell:
                        self._retreat_dwell_s = 0.0
                        self._human_dwell_s = 0.0
                        self.human_phase = "REACH"
                        human_cue = self._advance_human_target()
                        self.last_events.append({
                            "event_type": "HUMAN_REACH_CUE",
                            "r_start": self.r_start,
                            "r_goal": self.r_goal,
                            "h_goal": self.h_goal,
                            "human_phase": self.human_phase,
                            "detail": "",
                        })
                else:
                    self._retreat_dwell_s = 0.0

        # 3. Robot completion check via rolling trajectory progress (no resting settle gate)
        outcome: Optional[str] = None
        continuous_switch = False
        consumed_t = 0.0
        if trajectory_time >= self.T_nom:
            outcome = "COMPLETED"
            continuous_switch = True
            consumed_t = self.T_nom
        else:
            # Track prolonged scaling near zero as either SHARED_GOAL_YIELD or DEADLOCK
            if scaling <= self.stall_scale_thresh:
                self._stall_timer_s += dt
            else:
                self._stall_timer_s = 0.0

            if self._stall_timer_s >= self.stall_timeout:
                r_xyz = self.stations[self.r_goal].xyz
                human_near_goal = False
                if obs_pos is not None and obs_pos.size > 0:
                    valid = np.all(np.isfinite(obs_pos), axis=1)
                    if np.any(valid):
                        d_r = float(np.min(np.linalg.norm(obs_pos[valid] - r_xyz[None, :], axis=1)))
                        human_near_goal = d_r <= self.shared_goal_rad
                outcome = (
                    "SHARED_GOAL_YIELD"
                    if ((self.enable_operator_cueing and self.r_goal == self.h_goal) or human_near_goal)
                    else "DEADLOCK"
                )

        if outcome is not None:
            completed_row = self._finalize_episode(outcome)
            self.last_switch_was_continuous = continuous_switch
            self.last_switch_time_shift = consumed_t
            self._advance_robot_target(q, continuous=continuous_switch)
            self._reset_episode_accumulators()
            self.last_events.append({
                "event_type": "ROBOT_SWITCH",
                "r_start": self.r_start,
                "r_goal": self.r_goal,
                "h_goal": self.h_goal,
                "human_phase": self.human_phase,
                "detail": outcome,
            })
            return True, human_cue, completed_row

        return False, human_cue, None

    def flush_partial_episode(self) -> Optional[Dict[str, Any]]:
        """Record any in-progress episode on shutdown if at least one step ran."""
        if self._ep_total_steps > 0:
            row = self._finalize_episode("TRUNCATED")
            self._reset_episode_accumulators()
            return row
        return None

    def save_episodes_csv(self, csv_path: Path) -> None:
        """Write all recorded episode summaries to CSV."""
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EPISODE_CSV_HEADER)
            writer.writeheader()
            for row in self.episodes:
                writer.writerow(row)
