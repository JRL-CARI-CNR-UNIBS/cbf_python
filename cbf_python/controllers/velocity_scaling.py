"""
Velocity scaling computation for human proximity and collision prevention.
"""

from __future__ import annotations
import math
from typing import Sequence, Iterable, Optional
import numpy as np
from numba import njit
import pinocchio as pin

from cbf_python.controllers.kernels.ssm_cbf_acc import segment_to_segment_distance


@njit(cache=True, fastmath=False)
def _iso_10218_max_allowed_speed(
    dist: float,
    minimum_distance: float,
    reaction_time: float,
    max_deceleration: float,
    v_h_eff: float,
) -> float:
    """Classical ISO 10218 / TS 15066 Eq. (2) max permissible robot approach speed."""
    if dist <= minimum_distance:
        return 0.0
    if max_deceleration <= 0.0:
        return 0.0
    # Exact Eq. (2): v_r,max = sqrt(v_h^2 + (a_s*T_r)^2 - 2*a_s*(C - d)) - a_s*T_r - v_h
    radicand = (
        v_h_eff * v_h_eff
        + (max_deceleration * reaction_time) * (max_deceleration * reaction_time)
        - 2.0 * max_deceleration * (minimum_distance - dist)
    )
    if radicand <= 0.0:
        return 0.0
    max_allowed = math.sqrt(radicand) - max_deceleration * reaction_time - v_h_eff
    return max_allowed if max_allowed > 0.0 else 0.0


@njit(cache=True, fastmath=False)
def _compute_velocity_scaling_kernel(
    frame_pos: np.ndarray,
    frame_vel: np.ndarray,
    human_pos: np.ndarray,
    human_vel: np.ndarray,
    use_measured_human_velocity: bool,
    capsule_segments: np.ndarray,
    robot_capsule_radius: float,
    human_capsule_radius: float,
    minimum_distance: float,
    reaction_time: float,
    max_deceleration: float,
    human_max_speed: float,
) -> float:
    """Compiled ISO 10218 velocity scaling loop for both capsule-chain and point modes."""
    n_humans = human_pos.shape[0]
    n_frames = frame_pos.shape[0]
    if n_humans == 0 or n_frames == 0:
        return 1.0

    has_hvel = use_measured_human_velocity and (human_vel.shape[0] > 0)
    velocity_scaling = 1.0
    eps = 1e-12
    n_segs = capsule_segments.shape[0]

    if n_segs > 0:
        for seg_idx in range(n_segs):
            f1 = capsule_segments[seg_idx, 0]
            f2 = capsule_segments[seg_idx, 1]
            p1 = frame_pos[f1]
            p2 = frame_pos[f2]
            v1 = frame_vel[f1]
            v2 = frame_vel[f2]

            for h_idx in range(n_humans):
                hp0 = human_pos[h_idx, 0]
                hp1 = human_pos[h_idx, 1]
                hp2 = human_pos[h_idx, 2]
                if not (math.isfinite(hp0) and math.isfinite(hp1) and math.isfinite(hp2)):
                    continue
                hp = human_pos[h_idx]

                d_surf, c1, c2, _, _, s_star, _ = segment_to_segment_distance(
                    p1, p2, hp, hp, robot_capsule_radius, human_capsule_radius, eps
                )
                if d_surf <= minimum_distance:
                    return 0.0

                rx = c2[0] - c1[0]
                ry = c2[1] - c1[1]
                rz = c2[2] - c1[2]
                d_center = math.sqrt(rx * rx + ry * ry + rz * rz)
                inv_d = 1.0 / (d_center if d_center > eps else eps)
                dx = rx * inv_d
                dy = ry * inv_d
                dz = rz * inv_d

                one_m_s = 1.0 - s_star
                vrx = one_m_s * v1[0] + s_star * v2[0]
                vry = one_m_s * v1[1] + s_star * v2[1]
                vrz = one_m_s * v1[2] + s_star * v2[2]
                approach_speed = vrx * dx + vry * dy + vrz * dz
                if approach_speed <= 0.0:
                    continue

                v_h_eff = human_max_speed
                if has_hvel and h_idx < human_vel.shape[0]:
                    hvx = human_vel[h_idx, 0]
                    hvy = human_vel[h_idx, 1]
                    hvz = human_vel[h_idx, 2]
                    if math.isfinite(hvx) and math.isfinite(hvy) and math.isfinite(hvz):
                        # direction points robot->human, so -direction points human->robot
                        proj = hvx * (-dx) + hvy * (-dy) + hvz * (-dz)
                        v_h_eff = proj if proj > 0.0 else 0.0

                max_allowed = _iso_10218_max_allowed_speed(
                    d_surf, minimum_distance, reaction_time, max_deceleration, v_h_eff
                )
                if approach_speed > max_allowed:
                    ratio = max_allowed / approach_speed
                    if ratio < velocity_scaling:
                        velocity_scaling = ratio
                    if velocity_scaling <= 0.0:
                        return 0.0
    else:
        for f_idx in range(n_frames):
            tp0 = frame_pos[f_idx, 0]
            tp1 = frame_pos[f_idx, 1]
            tp2 = frame_pos[f_idx, 2]
            tv0 = frame_vel[f_idx, 0]
            tv1 = frame_vel[f_idx, 1]
            tv2 = frame_vel[f_idx, 2]

            for h_idx in range(n_humans):
                hp0 = human_pos[h_idx, 0]
                hp1 = human_pos[h_idx, 1]
                hp2 = human_pos[h_idx, 2]
                if not (math.isfinite(hp0) and math.isfinite(hp1) and math.isfinite(hp2)):
                    continue

                rx = hp0 - tp0
                ry = hp1 - tp1
                rz = hp2 - tp2
                dist = math.sqrt(rx * rx + ry * ry + rz * rz)
                if dist <= minimum_distance:
                    return 0.0

                inv_d = 1.0 / (dist if dist > eps else eps)
                dx = rx * inv_d
                dy = ry * inv_d
                dz = rz * inv_d

                approach_speed = tv0 * dx + tv1 * dy + tv2 * dz
                if approach_speed <= 0.0:
                    continue

                v_h_eff = human_max_speed
                if has_hvel and h_idx < human_vel.shape[0]:
                    hvx = human_vel[h_idx, 0]
                    hvy = human_vel[h_idx, 1]
                    hvz = human_vel[h_idx, 2]
                    if math.isfinite(hvx) and math.isfinite(hvy) and math.isfinite(hvz):
                        proj = hvx * (-dx) + hvy * (-dy) + hvz * (-dz)
                        v_h_eff = proj if proj > 0.0 else 0.0

                max_allowed = _iso_10218_max_allowed_speed(
                    dist, minimum_distance, reaction_time, max_deceleration, v_h_eff
                )
                if approach_speed > max_allowed:
                    ratio = max_allowed / approach_speed
                    if ratio < velocity_scaling:
                        velocity_scaling = ratio
                    if velocity_scaling <= 0.0:
                        return 0.0

    if velocity_scaling < 0.0:
        return 0.0
    if velocity_scaling > 1.0:
        return 1.0
    return velocity_scaling


@njit(cache=True, fastmath=False)
def _compute_velocity_scaling_from_jacobians_kernel(
    frame_pos: np.ndarray,
    Jlins: np.ndarray,
    nominal_Dq: np.ndarray,
    human_pos: np.ndarray,
    human_vel: np.ndarray,
    use_measured_human_velocity: bool,
    capsule_segments: np.ndarray,
    robot_capsule_radius: float,
    human_capsule_radius: float,
    minimum_distance: float,
    reaction_time: float,
    max_deceleration: float,
    human_max_speed: float,
) -> float:
    """Compute linear frame velocities J_i @ nominal_Dq and evaluate ISO 10218 scaling inside Numba."""
    n_frames = frame_pos.shape[0]
    nq = nominal_Dq.shape[0]
    frame_vel = np.empty((n_frames, 3), dtype=np.float64)
    for i in range(n_frames):
        for r in range(3):
            acc = 0.0
            for c in range(nq):
                acc += Jlins[i, r, c] * nominal_Dq[c]
            frame_vel[i, r] = acc
    return _compute_velocity_scaling_kernel(
        frame_pos,
        frame_vel,
        human_pos,
        human_vel,
        use_measured_human_velocity,
        capsule_segments,
        robot_capsule_radius,
        human_capsule_radius,
        minimum_distance,
        reaction_time,
        max_deceleration,
        human_max_speed,
    )


_EMPTY_OBS = np.empty((0, 3), dtype=np.float64)
_EMPTY_CAPS = np.empty((0, 2), dtype=np.int64)


def _pack_points_3d(items: Optional[Iterable[Sequence[float] | np.ndarray]]) -> np.ndarray:
    """Pack an iterable or ndarray of 3D points into a contiguous (N, 3) float64 array."""
    if items is None:
        return _EMPTY_OBS
    if isinstance(items, np.ndarray):
        if items.size == 0:
            return _EMPTY_OBS
        arr = np.ascontiguousarray(items, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr
        if arr.ndim == 1 and arr.shape[0] >= 3:
            return np.ascontiguousarray(arr[:3].reshape(1, 3), dtype=np.float64)
        return arr.reshape(-1, 3) if (arr.size % 3 == 0) else _EMPTY_OBS
    rows = [np.asarray(p, dtype=np.float64).reshape(-1) for p in items]
    if not rows:
        return _EMPTY_OBS
    out = np.full((len(rows), 3), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if r.shape[0] >= 3:
            out[i, 0] = r[0]
            out[i, 1] = r[1]
            out[i, 2] = r[2]
    return out


def compute_velocity_scaling_from_jacobians(
    frames_p: np.ndarray,
    Jlins: np.ndarray,
    nominal_Dq: np.ndarray,
    human_positions_world: Optional[Iterable[Sequence[float] | np.ndarray]],
    minimum_distance: float = 0.25,
    reaction_time: float = 0.15,
    max_deceleration: float = 2.5,
    human_max_speed: float = 1.6,
    *,
    capsule_segments: Optional[np.ndarray] = None,
    robot_capsule_radius: float = 0.0,
    human_capsule_radius: float = 0.0,
    human_velocities_world: Optional[Iterable[Sequence[float] | np.ndarray]] = None,
    use_measured_human_velocity: bool = False,
) -> float:
    """Fast ISO 10218 velocity scaling reusing precomputed frame positions and linear Jacobians."""
    human_pos = _pack_points_3d(human_positions_world)
    if human_pos.shape[0] == 0 or frames_p.shape[0] == 0:
        return 1.0
    human_vel = _pack_points_3d(human_velocities_world) if use_measured_human_velocity else _EMPTY_OBS
    caps = (
        np.ascontiguousarray(capsule_segments, dtype=np.int64)
        if (capsule_segments is not None and len(capsule_segments) > 0)
        else _EMPTY_CAPS
    )
    return float(
        _compute_velocity_scaling_from_jacobians_kernel(
            np.ascontiguousarray(frames_p, dtype=np.float64),
            np.ascontiguousarray(Jlins, dtype=np.float64),
            np.ascontiguousarray(nominal_Dq, dtype=np.float64).reshape(-1),
            human_pos,
            human_vel,
            bool(use_measured_human_velocity),
            caps,
            float(robot_capsule_radius),
            float(human_capsule_radius),
            float(minimum_distance),
            float(reaction_time),
            float(max_deceleration),
            float(human_max_speed),
        )
    )


def compute_velocity_scaling_for_human_proximity(
    model: pin.Model,
    data: pin.Data,
    q: Sequence[float] | np.ndarray,
    dq: Sequence[float] | np.ndarray,
    ddq: Sequence[float] | np.ndarray,
    tool_frame_ids: Iterable[int],
    human_positions_world: Iterable[Sequence[float] | np.ndarray],
    minimum_distance: float = 0.25,   # Distance below which commanded speed is zero [m]
    reaction_time: float = 0.15,      # Reaction time [s]
    max_deceleration: float = 2.5,    # Maximum robot deceleration [m/s^2]
    human_max_speed: float = 1.6,     # Assumed maximum human approach speed [m/s]
    *,
    capsule_segments: Optional[np.ndarray] = None,
    robot_capsule_radius: float = 0.0,
    human_capsule_radius: float = 0.0,
    human_velocities_world: Optional[Iterable[Sequence[float] | np.ndarray]] = None,
    use_measured_human_velocity: bool = False,
) -> float:
    """Compute a global velocity scaling factor in [0, 1] based on distance and approach velocity toward humans."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    dq_arr = np.asarray(dq, dtype=np.float64).reshape(-1)
    ddq_arr = np.asarray(ddq, dtype=np.float64).reshape(-1)

    pin.computeForwardKinematicsDerivatives(model, data, q_arr, dq_arr, ddq_arr)
    pin.updateFramePlacements(model, data)

    frame_ids = list(tool_frame_ids)
    human_pos = _pack_points_3d(human_positions_world)
    if human_pos.shape[0] == 0 or not frame_ids:
        return 1.0

    n_frames = len(frame_ids)
    frame_pos = np.empty((n_frames, 3), dtype=np.float64)
    frame_vel = np.empty((n_frames, 3), dtype=np.float64)
    for i, fid in enumerate(frame_ids):
        frame_pos[i, :] = data.oMf[fid].translation
        twist = pin.getFrameVelocity(
            model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        frame_vel[i, :] = twist.linear

    human_vel = _pack_points_3d(human_velocities_world) if use_measured_human_velocity else _EMPTY_OBS
    caps = (
        np.ascontiguousarray(capsule_segments, dtype=np.int64)
        if (capsule_segments is not None and len(capsule_segments) > 0)
        else _EMPTY_CAPS
    )
    return float(
        _compute_velocity_scaling_kernel(
            frame_pos,
            frame_vel,
            human_pos,
            human_vel,
            bool(use_measured_human_velocity),
            caps,
            float(robot_capsule_radius),
            float(human_capsule_radius),
            float(minimum_distance),
            float(reaction_time),
            float(max_deceleration),
            float(human_max_speed),
        )
    )
