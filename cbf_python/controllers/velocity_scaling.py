"""
Velocity scaling computation for human proximity and collision prevention.
"""

from __future__ import annotations
import math
from typing import Sequence, Iterable, Optional
import numpy as np
import pinocchio as pin

from cbf_python.controllers.kernels.ssm_cbf_acc import segment_to_segment_distance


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
        v_h_eff ** 2
        + (max_deceleration * reaction_time) ** 2
        - 2.0 * max_deceleration * (minimum_distance - dist)
    )
    if radicand <= 0.0:
        return 0.0
    max_allowed = math.sqrt(radicand) - max_deceleration * reaction_time - v_h_eff
    return max(max_allowed, 0.0)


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
    """Compute a global velocity scaling factor in [0, 1] based on distance and approach velocity toward humans.

    Parameters
    ----------
    model : pin.Model
        Robot kinematic model.
    data : pin.Data
        Robot kinematic data container.
    q : array-like
        Current joint positions.
    dq : array-like
        Current joint velocities.
    ddq : array-like
        Current joint accelerations.
    tool_frame_ids : iterable of int
        Pinocchio frame IDs to monitor on the robot (ordered matching capsule_segments if provided).
    human_positions_world : iterable of array-like
        Coordinates of obstacles or human keypoints in world frame.
    minimum_distance : float, optional
        Protective separation threshold (default 0.25 m).
    reaction_time : float, optional
        System reaction time delay (default 0.15 s).
    max_deceleration : float, optional
        Robot stopping deceleration limit (default 2.5 m/s^2).
    human_max_speed : float, optional
        Maximum human velocity estimate (default 1.6 m/s).
    capsule_segments : np.ndarray, optional
        Optional (n_seg, 2) array of frame-index pairs defining robot link capsules.
    robot_capsule_radius : float, optional
        Robot link capsule radius [m] used when capsule_segments is provided.
    human_capsule_radius : float, optional
        Human keypoint sphere/capsule radius [m] used when capsule_segments is provided.
    human_velocities_world : iterable of array-like, optional
        3D velocities matching human_positions_world, used when use_measured_human_velocity is True.
    use_measured_human_velocity : bool, optional
        When True and human_velocities_world is provided, use max(0, projected human closing speed)
        instead of the constant worst-case human_max_speed.

    Returns
    -------
    float
        Scaling factor in [0, 1].
    """
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    dq_arr = np.asarray(dq, dtype=float).reshape(-1)
    ddq_arr = np.asarray(ddq, dtype=float).reshape(-1)

    pin.computeForwardKinematicsDerivatives(model, data, q_arr, dq_arr, ddq_arr)
    pin.updateFramePlacements(model, data)

    frame_ids = list(tool_frame_ids)
    humans = [np.asarray(p, dtype=float).reshape(-1) for p in human_positions_world]
    if not humans or not frame_ids:
        return 1.0

    human_vels: Optional[list[np.ndarray]] = None
    if use_measured_human_velocity and human_velocities_world is not None:
        human_vels = [np.asarray(v, dtype=float).reshape(-1) for v in human_velocities_world]

    frame_pos = []
    frame_vel = []
    for fid in frame_ids:
        frame_pos.append(np.asarray(data.oMf[fid].translation, dtype=float).reshape(3))
        twist = pin.getFrameVelocity(
            model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        frame_vel.append(np.asarray(twist.linear, dtype=float).reshape(3))

    velocity_scaling = 1.0
    eps = 1e-12

    use_caps = capsule_segments is not None and len(capsule_segments) > 0

    if use_caps:
        segs = np.asarray(capsule_segments, dtype=np.int64)
        for seg_idx in range(segs.shape[0]):
            f1 = int(segs[seg_idx, 0])
            f2 = int(segs[seg_idx, 1])
            p1 = frame_pos[f1]
            p2 = frame_pos[f2]
            v1 = frame_vel[f1]
            v2 = frame_vel[f2]

            for h_idx, h_pos in enumerate(humans):
                if h_pos.shape[0] < 3 or not np.all(np.isfinite(h_pos[:3])):
                    continue
                hp = np.asarray(h_pos[:3], dtype=np.float64)

                d_surf, c1, c2, _, _, s_star, _ = segment_to_segment_distance(
                    p1, p2, hp, hp, float(robot_capsule_radius), float(human_capsule_radius), eps
                )
                if d_surf <= minimum_distance:
                    return 0.0

                rel_vec = c2 - c1
                d_center = float(np.linalg.norm(rel_vec))
                direction = rel_vec / max(d_center, eps)

                v_r_star = (1.0 - s_star) * v1 + s_star * v2
                approach_speed = float(np.dot(v_r_star, direction))
                if approach_speed <= 0.0:
                    continue

                v_h_eff = human_max_speed
                if human_vels is not None and h_idx < len(human_vels):
                    hv = human_vels[h_idx]
                    if hv.shape[0] >= 3 and np.all(np.isfinite(hv[:3])):
                        # direction points robot->human, so -direction points human->robot
                        v_h_eff = max(0.0, float(np.dot(hv[:3], -direction)))

                max_allowed = _iso_10218_max_allowed_speed(
                    d_surf, minimum_distance, reaction_time, max_deceleration, v_h_eff
                )
                if approach_speed > max_allowed:
                    velocity_scaling = min(velocity_scaling, max_allowed / approach_speed)
                    if velocity_scaling <= 0.0:
                        return 0.0
    else:
        for tool_pos, tool_vlin in zip(frame_pos, frame_vel):
            for h_idx, h_pos in enumerate(humans):
                if h_pos.shape[0] < 3 or not np.all(np.isfinite(h_pos[:3])):
                    continue
                rel_vec = h_pos[:3] - tool_pos
                dist = float(np.linalg.norm(rel_vec))

                if dist <= minimum_distance:
                    return 0.0

                direction = rel_vec / max(dist, eps)
                approach_speed = float(np.dot(tool_vlin, direction))
                if approach_speed <= 0.0:
                    continue

                v_h_eff = human_max_speed
                if human_vels is not None and h_idx < len(human_vels):
                    hv = human_vels[h_idx]
                    if hv.shape[0] >= 3 and np.all(np.isfinite(hv[:3])):
                        v_h_eff = max(0.0, float(np.dot(hv[:3], -direction)))

                max_allowed = _iso_10218_max_allowed_speed(
                    dist, minimum_distance, reaction_time, max_deceleration, v_h_eff
                )
                if approach_speed > max_allowed:
                    velocity_scaling = min(velocity_scaling, max_allowed / approach_speed)
                    if velocity_scaling <= 0.0:
                        return 0.0

    return float(np.clip(velocity_scaling, 0.0, 1.0))
