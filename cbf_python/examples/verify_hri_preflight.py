"""
Pre-flight verification script for the Sharework HRI Validation Program.

Checks:
  1. Joint limits and static cell collisions for HOME and all stations P1-P6.
  2. All 30 ordered (P_i -> P_j) and 12 (HOME <-> P_i) SegmentedJointTrap transitions
     against the Sharework URDF collision model (reporting min height above rail_0).
  3. Optional (--check-ros) read-only check of live /joint_states and obstacle topics.

Exit code is 0 iff all checks pass.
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
from cbf_python.utils.waypoint_task_manager import load_stations


RAIL_TOP_Z = 1.015
IGNORED_ENV_SUBSTRINGS = ("ur10e", "virtual_wall", "cursor", "robotiq", "rq_connector")


def _setup_collision_pairs(cmodel: pin.GeometryModel) -> pin.GeometryData:
    cmodel.removeAllCollisionPairs()
    ur_geoms = [i for i, g in enumerate(cmodel.geometryObjects) if "ur10e" in g.name]
    env_geoms = [
        i
        for i, g in enumerate(cmodel.geometryObjects)
        if not any(tok in g.name for tok in IGNORED_ENV_SUBSTRINGS)
    ]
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
    in_limits = bool(
        np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit)
    )
    pt, _, _ = compute_ee_pose(q, model, data, tid)
    pf, _, _ = compute_ee_pose(q, model, data, fid)
    pin.computeCollisions(model, data, cmodel, cdata, q, True)
    in_col = any(r.isCollision() for r in cdata.collisionResults)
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
    model: pin.Model,
    data: pin.Data,
    cmodel: pin.GeometryModel,
    cdata: pin.GeometryData,
    tid: int,
    fid: int,
    n_samples: int = 25,
) -> Tuple[bool, float, float, str]:
    planner = SegmentedJointTrap(Dq_max=dq_max, DDq_max=ddq_max)
    planner.addWayPoint(q_a)
    planner.addWayPoint(q_b)
    T = float(planner.computeTime())

    min_tool_z = math.inf
    min_forearm_z = math.inf
    collided = False

    for s in np.linspace(0.0, T, n_samples):
        qs, _, _ = planner.getMotionLaw(float(s))
        pt, _, _ = compute_ee_pose(qs, model, data, tid)
        pf, _, _ = compute_ee_pose(qs, model, data, fid)
        min_tool_z = min(min_tool_z, float(pt[2]))
        min_forearm_z = min(min_forearm_z, float(pf[2]))
        pin.computeCollisions(model, data, cmodel, cdata, qs, True)
        if any(r.isCollision() for r in cdata.collisionResults):
            collided = True
            break

    ok = (not collided) and (min_tool_z > RAIL_TOP_Z)
    detail = f"{name_a}->{name_b}: T={T:.2f}s, min_tool_z={min_tool_z:.3f}m, collision={collided}"
    return ok, min_tool_z, min_forearm_z, detail


def _check_ros_streams(cfg_file: str) -> bool:
    import rclpy
    from cbf_python.bridges.joint_bridge import JointStateCommandBridge

    bridge_cfg = load_yaml("bridges.yaml")
    jb_cfg = bridge_cfg.get("joint_bridge", {})
    target_name = jb_cfg.get("target_name", "ur10e_wrist_3_joint")
    threshold = float(jb_cfg.get("threshold", 1.1))

    bridge = JointStateCommandBridge(ordered_joint_names=UR10E_JOINTS, threshold=threshold)
    ok_all = True
    try:
        q_check = bridge.wait_for_first_state(target_name, timeout=3.0)
        if math.isnan(q_check):
            print("[FAIL] ROS /joint_states not received within 3.0 s.")
            ok_all = False
        else:
            print(f"[PASS] ROS /joint_states active (q={np.round(bridge.getPositions(), 3)}).")

        time.sleep(0.6)
        obs_p, _, _ = bridge.getObstacles(max_age_sec=0.5)
        if obs_p.shape[0] == 0:
            print("[WARN] No live human keypoints received in the last 0.5 s (stand in front of ZED/RS to test).")
        else:
            print(f"[PASS] Live human keypoints active: {obs_p.shape[0]} points received.")
    finally:
        bridge.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    return ok_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight safety check for Sharework HRI Validation Program.")
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--check-ros", action="store_true", help="Also perform read-only ROS 2 topic check.")
    args = parser.parse_args()

    prog_cfg = load_yaml(args.config)
    defaults = load_yaml("controller_defaults.yaml")
    stations = load_stations(prog_cfg)

    ctrl_over = prog_cfg.get("controller", {})
    dq_scale = float(ctrl_over.get("dq_scale", 0.25))
    ddq_scale = float(ctrl_over.get("ddq_scale", 0.125))
    dq_max = np.asarray(defaults["Dq_max"], dtype=np.float64) * dq_scale
    ddq_max = np.asarray(defaults["DDq_max"], dtype=np.float64) * ddq_scale

    mw = loadSharework(UR10E_JOINTS)
    model = mw.model
    data = model.createData()
    cdata = _setup_collision_pairs(mw.collision_model)

    tid = model.getFrameId("ur10e_tool0") if model.existFrame("ur10e_tool0") else model.getFrameId("tool0")
    fid = model.getFrameId("ur10e_forearm_link") if model.existFrame("ur10e_forearm_link") else model.getFrameId("forearm_link")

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

    print("\n=== 2. Pairwise SegmentedJointTrap Trajectory Checks ===")
    names = sorted(stations.keys())
    failures: List[str] = []
    min_tool_z_global = math.inf
    min_forearm_z_global = math.inf
    total_checked = 0

    for a in names:
        for b in names:
            if a == b:
                continue
            total_checked += 1
            ok, tz, fz, detail = _check_transition(
                a, stations[a].q_rad, b, stations[b].q_rad,
                dq_max, ddq_max, model, data, mw.collision_model, cdata, tid, fid,
            )
            min_tool_z_global = min(min_tool_z_global, tz)
            min_forearm_z_global = min(min_forearm_z_global, fz)
            if not ok:
                failures.append(detail)

    for a in names:
        for src_name, src_q, dst_name, dst_q in [
            ("HOME", HOME, a, stations[a].q_rad),
            (a, stations[a].q_rad, "HOME", HOME),
        ]:
            total_checked += 1
            ok, tz, fz, detail = _check_transition(
                src_name, src_q, dst_name, dst_q,
                dq_max, ddq_max, model, data, mw.collision_model, cdata, tid, fid,
            )
            min_tool_z_global = min(min_tool_z_global, tz)
            min_forearm_z_global = min(min_forearm_z_global, fz)
            if not ok:
                failures.append(detail)

    if failures:
        all_ok = False
        print(f"  [FAIL] {len(failures)}/{total_checked} trajectories failed:")
        for f in failures:
            print("   -", f)
    else:
        print(f"  [PASS] {total_checked}/{total_checked} transitions (30 station pairs + 12 HOME) collision-free.")
        print(f"         min tool0 z = {min_tool_z_global:.3f} m, min forearm z = {min_forearm_z_global:.3f} m (rail_0 top = {RAIL_TOP_Z:.3f} m).")

    if args.check_ros:
        print("\n=== 3. Read-Only ROS 2 Stream Check ===")
        ros_ok = _check_ros_streams(args.config)
        all_ok = all_ok and ros_ok

    print("\nPRE-FLIGHT RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
