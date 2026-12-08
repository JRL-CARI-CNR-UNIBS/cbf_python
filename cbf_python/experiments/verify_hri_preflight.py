"""
Pre-Flight Safety & Kinematics Verification for the Sharework HRI Program
=========================================================================

What this script does
---------------------
Validates before any live robot run that:
  1. The HOME configuration and all six workbench stations (P1-P6) lie within
     UR10e joint limits and do not collide with Sharework cell geometry.
  2. All 42 single-segment trapezoidal transitions (30 ordered P_i -> P_j pairs
     plus 12 HOME <-> P_i homing/exit moves) remain collision-free and keep
     `tool0` above the workbench fixture rail (`rail_0` top = 1.015 m).
  3. Optionally (`--check-ros`), verifies read-only that `/joint_states` and
     live human skeleton topics are actively publishing in ROS 2.

How it works
------------
- Loads the UR10e + Sharework cell model via `sharework.loadSharework()` and
  reads station joint targets and scaling factors from `config/hri_validation_program.yaml`.
- Builds Pinocchio collision pairs between every UR10e link and static physical
  obstacles (table, rail, columns, walls, ZED mount), ignoring virtual walls and
  the base mounting cursor.
- Samples each `SegmentedJointTrap` trajectory at 25 points and calls
  `pin.computeCollisions(..., stopAtFirstCollision=True)` plus forward kinematics
  for `tool0` and `forearm_link`.
- When `--check-ros` is passed, creates a read-only `JointStateCommandBridge`
  without switching controllers or sending any commands.

How to use it
-------------
Activate your ROS 2 environment and Python virtualenv, then run from the repo root:

    cd <path/to/cbf_python>
    source /opt/ros/<ros_distro>/setup.bash
    source <path/to/venv>/bin/activate

    # 1. Offline kinematics & collision check (exit code 0 = PASS)
    python -m cbf_python.experiments.verify_hri_preflight

    # 2. Also verify live ROS 2 /joint_states and human tracking topics
    python -m cbf_python.experiments.verify_hri_preflight --check-ros
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import List, Tuple

import numpy as np
import pinocchio as pin
from sharework import loadSharework

from cbf_python.trajectory.joint_interpolator import SegmentedJointTrap
from cbf_python.utils.config_loader import load_yaml
from cbf_python.utils.simulation_helpers import HOME, UR10E_JOINTS, compute_ee_pose
from cbf_python.utils.waypoint_task_manager import Station, load_stations, plan_station_segment


# Height of the top surface of rail_0 in Sharework world frame [m].
# All robot end-effector positions must remain strictly above this height.
RAIL_TOP_Z = 1.015

# Geometry objects excluded from UR10e-vs-environment collision checking:
#   - ur10e*              : robot's own links (we only check robot vs environment)
#   - virtual_wall*       : non-physical workspace boundary planes
#   - cursor*             : overhead gantry carriage directly touching ur10e_base_link
#   - robotiq/rq_connector*: wrist gripper attachments fixed to the robot flange
IGNORED_ENV_SUBSTRINGS = ("ur10e", "virtual_wall", "cursor", "robotiq", "rq_connector")


def _setup_collision_pairs(cmodel: pin.GeometryModel) -> pin.GeometryData:
    """Register Pinocchio collision pairs between UR10e links and physical cell structures."""
    # Clear any default URDF self-collision pairs so we only test UR10e vs physical cell obstacles
    cmodel.removeAllCollisionPairs()

    # Partition geometry indices into robot link meshes and physical cell obstacles
    ur_geoms = [i for i, g in enumerate(cmodel.geometryObjects) if "ur10e" in g.name]
    env_geoms = [
        i
        for i, g in enumerate(cmodel.geometryObjects)
        if not any(tok in g.name for tok in IGNORED_ENV_SUBSTRINGS)
    ]

    # Add every (robot_link, static_obstacle) pair to Pinocchio's collision model
    for ui in ur_geoms:
        for ei in env_geoms:
            cmodel.addCollisionPair(pin.CollisionPair(ui, ei))
    return cmodel.createData()


def _check_config_state(
    name: str,
    q: np.ndarray,
    model: pin.Model,
    data: pin.Data,
    cmodel: pin.GeometryModel,
    cdata: pin.GeometryData,
    tid: int,
    fid: int,
) -> Tuple[bool, str]:
    """Check joint bounds, static collision, and rail clearance for a single pose q."""
    # 1. Verify every joint angle lies within UR10e URDF position limits
    in_limits = bool(
        np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit)
    )

    # 2. Evaluate world-frame 3D positions of tool0 (end-effector) and forearm_link (elbow)
    pt, _, _ = compute_ee_pose(q, model, data, tid)
    pf, _, _ = compute_ee_pose(q, model, data, fid)

    # 3. Run Pinocchio geometry collision check (stops at first detected intersection)
    pin.computeCollisions(model, data, cmodel, cdata, q, True)
    in_col = any(r.isCollision() for r in cdata.collisionResults)

    # Pose passes only if within limits, collision-free, and tool0 is above the table rail
    ok = in_limits and (not in_col) and (pt[2] > RAIL_TOP_Z)
    status = "PASS" if ok else "FAIL"
    msg = (
        f"[{status}] {name:5s} | tool0={np.round(pt, 3)} | forearm={np.round(pf, 3)} "
        f"| limits={in_limits} | collision={in_col}"
    )
    return ok, msg


def _check_transition(
    name_a: str,
    q_a: np.ndarray,
    name_b: str,
    q_b: np.ndarray,
    dq_max: np.ndarray,
    ddq_max: np.ndarray,
    stations: dict[str, Station],
    max_x_guard: float,
    model: pin.Model,
    data: pin.Data,
    cmodel: pin.GeometryModel,
    cdata: pin.GeometryData,
    tid: int,
    fid: int,
    n_samples: int = 40,
) -> Tuple[bool, float, float, float, str]:
    """Sample a planned transition and check collisions, rail height, and operator-side x excursion."""
    planner, T = plan_station_segment(q_a, q_b, dq_max, ddq_max, stations)

    min_tool_z = math.inf
    min_forearm_z = math.inf
    max_tool_x = -math.inf
    collided = False

    # Sample n_samples uniformly along [0, T] and inspect FK envelope + collisions at each sample
    for s in np.linspace(0.0, T, n_samples):
        qs, _, _ = planner.getMotionLaw(float(s))
        pt, _, _ = compute_ee_pose(qs, model, data, tid)
        pf, _, _ = compute_ee_pose(qs, model, data, fid)
        min_tool_z = min(min_tool_z, float(pt[2]))
        min_forearm_z = min(min_forearm_z, float(pf[2]))
        max_tool_x = max(max_tool_x, float(pt[0]))
        pin.computeCollisions(model, data, cmodel, cdata, qs, True)
        if any(r.isCollision() for r in cdata.collisionResults):
            collided = True
            break

    ok = (not collided) and (min_tool_z > RAIL_TOP_Z) and (max_tool_x <= max_x_guard)
    detail = (
        f"{name_a}->{name_b}: T={T:.2f}s, min_tool_z={min_tool_z:.3f}m, "
        f"max_tool_x={max_tool_x:.3f}m, collision={collided}"
    )
    return ok, min_tool_z, min_forearm_z, max_tool_x, detail


def _check_ros_streams(cfg_file: str) -> bool:
    """Connect read-only to ROS 2 to verify /joint_states and obstacle topics are alive."""
    import rclpy
    from cbf_python.bridges.joint_bridge import JointStateCommandBridge

    bridge_cfg = load_yaml("bridges.yaml")
    jb_cfg = bridge_cfg.get("joint_bridge", {})
    target_name = jb_cfg.get("target_name", "ur10e_wrist_3_joint")
    threshold = float(jb_cfg.get("threshold", 1.1))

    # Instantiate bridge strictly to listen to topics; never switch controllers or send commands
    bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=threshold)
    ok_all = True
    try:
        # Wait up to 3 s for /joint_states from the UR10e ROS 2 driver
        q_check = bridge.wait_for_first_state(target_name, timeout=3.0)
        if math.isnan(q_check):
            print("[FAIL] ROS /joint_states not received within 3.0 s.")
            ok_all = False
        else:
            print(f"[PASS] ROS /joint_states active (q={np.round(bridge.getPositions(), 3)}).")

        # Allow a brief window for ZED/RealSense skeleton messages to arrive, then inspect buffer
        time.sleep(0.6)
        obs_p, _, _ = bridge.getObstacles(max_age_sec=0.5)
        if obs_p.shape[0] == 0:
            print("[WARN] No live human keypoints received in the last 0.5 s (stand in front of ZED/RS to test).")
        else:
            print(f"[PASS] Live human keypoints active: {obs_p.shape[0]} points received.")
    finally:
        # Cleanly tear down background ROS executor and rclpy context
        bridge.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    return ok_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight safety check for Sharework HRI Validation Program.")
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--check-ros", action="store_true", help="Also perform read-only ROS 2 topic check.")
    args = parser.parse_args()

    # Load experiment stations and kinematic limits from YAML
    prog_cfg = load_yaml(args.config)
    stations = load_stations(prog_cfg)

    # Apply the exact same velocity/acceleration scaling used by run_hri_validation.py
    ctrl_cfg = prog_cfg.get("controller", {})
    dq_scale = float(ctrl_cfg.get("dq_scale", 0.25))
    ddq_scale = float(ctrl_cfg.get("ddq_scale", 0.125))
    dq_max = np.asarray(ctrl_cfg["Dq_max"], dtype=np.float64) * dq_scale
    ddq_max = np.asarray(ctrl_cfg["DDq_max"], dtype=np.float64) * ddq_scale

    # Build Sharework Pinocchio model and collision data
    mw = loadSharework(UR10E_JOINTS)
    model = mw.model
    data = model.createData()
    cdata = _setup_collision_pairs(mw.collision_model)

    # Resolve tool0 and forearm_link frame IDs (with or without ur10e_ prefix)
    tid = model.getFrameId("ur10e_tool0") if model.existFrame("ur10e_tool0") else model.getFrameId("tool0")
    fid = model.getFrameId("ur10e_forearm_link") if model.existFrame("ur10e_forearm_link") else model.getFrameId("forearm_link")

    # --- Section 1: Static station poses (HOME + P1..P6) ---
    print("=== 1. Static Station & Joint Limit Checks ===")
    all_ok = True
    ok, msg = _check_config_state("HOME", HOME, model, data, mw.collision_model, cdata, tid, fid)
    print(" ", msg)
    all_ok = all_ok and ok

    for name in sorted(stations.keys()):
        st = stations[name]
        ok, msg = _check_config_state(name, st.q_rad, model, data, mw.collision_model, cdata, tid, fid)
        print(" ", msg)
        all_ok = all_ok and ok

    # --- Section 2: All 42 pairwise dynamic transitions ---
    print("\n=== 2. Planned Transition & Envelope Checks ===")
    names = sorted(stations.keys())
    max_x_guard = float(prog_cfg.get("task_manager", {}).get("max_x_guardrail_m", 0.45))
    failures: List[str] = []
    min_tool_z_global = math.inf
    min_forearm_z_global = math.inf
    max_tool_x_global = -math.inf
    total_checked = 0

    # Check all 30 ordered station-to-station transitions (P_i -> P_j, i != j)
    for a in names:
        for b in names:
            if a == b:
                continue
            total_checked += 1
            ok, tz, fz, tx, detail = _check_transition(
                a, stations[a].q_rad, b, stations[b].q_rad,
                dq_max, ddq_max, stations, max_x_guard,
                model, data, mw.collision_model, cdata, tid, fid,
            )
            min_tool_z_global = min(min_tool_z_global, tz)
            min_forearm_z_global = min(min_forearm_z_global, fz)
            max_tool_x_global = max(max_tool_x_global, tx)
            if not ok:
                failures.append(detail)

    # Check all 12 homing/exit transitions (HOME <-> P_i)
    for a in names:
        for src_name, src_q, dst_name, dst_q in [
            ("HOME", HOME, a, stations[a].q_rad),
            (a, stations[a].q_rad, "HOME", HOME),
        ]:
            total_checked += 1
            ok, tz, fz, tx, detail = _check_transition(
                src_name, src_q, dst_name, dst_q,
                dq_max, ddq_max, stations, max_x_guard,
                model, data, mw.collision_model, cdata, tid, fid,
            )
            min_tool_z_global = min(min_tool_z_global, tz)
            min_forearm_z_global = min(min_forearm_z_global, fz)
            max_tool_x_global = max(max_tool_x_global, tx)
            if not ok:
                failures.append(detail)

    if failures:
        all_ok = False
        print(f"  [FAIL] {len(failures)}/{total_checked} trajectories failed:")
        for f in failures:
            print("   -", f)
    else:
        print(f"  [PASS] {total_checked}/{total_checked} transitions (30 station pairs + 12 HOME) collision-free.")
        print(
            f"         min tool0 z = {min_tool_z_global:.3f} m (rail_0 = {RAIL_TOP_Z:.3f} m), "
            f"min forearm z = {min_forearm_z_global:.3f} m, "
            f"max tool0 x = {max_tool_x_global:.3f} m (limit = {max_x_guard:.2f} m)."
        )

    # --- Section 3: Optional live ROS 2 topic verification ---
    if args.check_ros:
        print("\n=== 3. Read-Only ROS 2 Stream Check ===")
        ros_ok = _check_ros_streams(args.config)
        all_ok = all_ok and ros_ok

    print("\nPRE-FLIGHT RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
