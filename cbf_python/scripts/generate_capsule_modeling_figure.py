"""
Publication-Ready Human-Sphere / Robot-Capsule Modeling Figure Generator
========================================================================

Creates a crisp 3D schematic figure for Section III-A (Eq. (4)-(7)) by:
  1. `--serve`: Launching a clean Meshcat scene with the real Sharework UR10e
     meshes, seamless translucent link capsules (forearm -> wrist_1 -> wrist_2
     -> tool0), and a human upper-body skeleton enclosed in protective spheres.
  2. `--annotate`: Taking the high-res PNG frame captured from Meshcat together
     with exact Three.js camera-projected 2D pixel coordinates, auto-cropping,
     and overlaying publication-grade LaTeX math annotations and kinematic
     vectors in Matplotlib.

Outputs:
  - <output-dir>/fig_capsule_sphere_modeling.pdf
  - <output-dir>/fig_capsule_sphere_modeling.png (300 DPI preview)

Usage:
  python -m cbf_python.scripts.generate_capsule_modeling_figure --serve --scene-json capsule_scene_3d.json
  python -m cbf_python.scripts.generate_capsule_modeling_figure --annotate \
      --raw-png meshcat_raw.png --proj-json capsule_proj_2d.json --output-dir images/Section_III
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np
from PIL import Image
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
from sharework import loadSharework

from cbf_python.utils.simulation_helpers import UR10E_JOINTS


# ==============================================================================
# Scene & Capsule Geometry Helpers
# ==============================================================================

def _orthonormal_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed orthonormal basis (e1, e2, ez) aligned with axis."""
    ez = np.asarray(axis, dtype=float)
    ez = ez / np.linalg.norm(ez)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ez, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(ez, e1)
    e2 = e2 / np.linalg.norm(e2)
    return e1, e2, ez


def make_capsule_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    n_lon: int = 40,
    n_lat: int = 14,
) -> g.TriangularMeshGeometry:
    """Build a single closed capsule mesh (no internal caps -> zero WebGL seams)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    seg = p1 - p0
    length = float(np.linalg.norm(seg))
    if length < 1e-8:
        return g.TriangularMeshGeometry(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    e1, e2, ez = _orthonormal_basis(seg)

    # Profile angles from south pole (-pi/2 at p0) to north pole (+pi/2 at p1)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    verts: List[np.ndarray] = []
    # South pole (index 0)
    verts.append(p0 - radius * ez)

    # Rings from south hemisphere -> north hemisphere (no duplicate equator)
    rings: List[Tuple[np.ndarray, float, float]] = []
    for k in range(1, n_lat):
        phi = -0.5 * np.pi + (0.5 * np.pi) * (k / n_lat)
        rings.append((p0, radius * np.cos(phi), radius * np.sin(phi)))
    rings.append((p0, radius, 0.0))
    rings.append((p1, radius, 0.0))
    for k in range(1, n_lat):
        phi = (0.5 * np.pi) * (k / n_lat)
        rings.append((p1, radius * np.cos(phi), radius * np.sin(phi)))

    for center, r_ring, z_off in rings:
        for c, s in zip(cos_t, sin_t):
            verts.append(center + z_off * ez + r_ring * (c * e1 + s * e2))

    # North pole
    north_idx = len(verts)
    verts.append(p1 + radius * ez)

    faces: List[List[int]] = []
    # South cap fan (outward normal)
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + jn, 1 + j])

    # Middle ring strips
    n_rings = len(rings)
    for r in range(n_rings - 1):
        base0 = 1 + r * n_lon
        base1 = 1 + (r + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = base0 + j
            b = base0 + jn
            c = base1 + jn
            d = base1 + j
            faces.append([a, b, c])
            faces.append([a, c, d])

    # North cap fan (outward normal)
    last_base = 1 + (n_rings - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([north_idx, last_base + j, last_base + jn])

    return g.TriangularMeshGeometry(
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _cylinder_transform(p0: np.ndarray, p1: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (length, 4x4 transform) aligning Meshcat's Y-axis Cylinder from p0 to p1."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    diff = p1 - p0
    length = float(np.linalg.norm(diff))
    mid = 0.5 * (p0 + p1)
    y_axis = np.array([0.0, 1.0, 0.0])
    d_hat = diff / max(length, 1e-12)
    cross = np.cross(y_axis, d_hat)
    dot = float(np.clip(np.dot(y_axis, d_hat), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-8:
        R = np.eye(3) if dot > 0.0 else tf.rotation_matrix(np.pi, [1.0, 0.0, 0.0])[:3, :3]
    else:
        angle = float(np.arccos(dot))
        R = tf.rotation_matrix(angle, cross / np.linalg.norm(cross))[:3, :3]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = mid
    return length, T


def _build_filtered_ur10e_visual_model(mw: Any) -> pin.GeometryModel:
    """Keep only UR10e manipulator links (no walls/table/beams/gripper)."""
    filt = pin.GeometryModel()
    for geom in mw.visual_model.geometryObjects:
        if geom.name.startswith("ur10e_") and "robotiq" not in geom.name:
            filt.addGeometryObject(geom)
    return filt


def build_scene_geometry() -> Dict[str, Any]:
    """Compute UR10e pose, capsule chain, human skeleton, and Eq. (4)-(7) points."""
    mw = loadSharework(UR10E_JOINTS)
    q = np.deg2rad([92.0, -98.0, 117.0, -109.26, 91.0, -3.0])
    data = mw.model.createData()
    pin.forwardKinematics(mw.model, data, q)
    pin.updateFramePlacements(mw.model, data)

    def _fpos(name: str) -> np.ndarray:
        return data.oMf[mw.model.getFrameId(name)].translation.copy()

    def _fz(name: str) -> np.ndarray:
        return data.oMf[mw.model.getFrameId(name)].rotation[:, 2].copy()

    p_base = _fpos("ur10e_base_link_inertia")
    p_shoulder = _fpos("ur10e_shoulder_link")
    p_upper_arm = _fpos("ur10e_upper_arm_link")
    z_upper_arm = _fz("ur10e_upper_arm_link")
    p_forearm = _fpos("ur10e_forearm_link")
    p_wrist1 = _fpos("ur10e_wrist_1_link")
    p_wrist2 = _fpos("ur10e_wrist_2_link")
    p_tool0 = _fpos("ur10e_tool0")

    # Upper-arm visual tube is offset along upper_arm_link +Z by 0.1762 m
    p_ua_top = p_upper_arm + 0.1762 * z_upper_arm
    p_ua_bot = p_forearm + 0.1762 * z_upper_arm

    r_r = 0.080
    r_h = 0.105

    # Full-arm capsule chain covering base -> shoulder -> upper arm -> forearm -> wrists -> tool0
    # Tuple: (name, p0, p1, radius, is_critical)
    robot_segments = [
        ("forearm_to_wrist1", p_forearm, p_wrist1, r_r, True),
        ("wrist1_to_wrist2", p_wrist1, p_wrist2, r_r, False),
        ("wrist2_to_tool0", p_wrist2, p_tool0, r_r, False),
        ("base_to_shoulder", p_base, p_shoulder, 0.105, False),
        ("shoulder_to_upperarm", p_shoulder, p_ua_top, 0.095, False),
        ("upperarm_to_elbow", p_ua_top, p_ua_bot, 0.095, False),
    ]

    # Natural upper-body skeleton with enlarged overlapping spheres covering the whole body
    human_keypoints: Dict[str, np.ndarray] = {
        "left_wrist": np.array([0.05, -0.06, 1.03]),
        "left_elbow": np.array([0.41, 0.04, 0.96]),
        "left_shoulder": np.array([0.69, 0.08, 1.26]),
        "neck": np.array([0.77, 0.24, 1.32]),
        "head": np.array([0.75, 0.26, 1.50]),
        "right_shoulder": np.array([0.85, 0.40, 1.26]),
        "right_elbow": np.array([0.80, 0.48, 0.98]),
        "right_wrist": np.array([0.59, 0.44, 1.00]),
        "pelvis": np.array([0.77, 0.24, 0.95]),
    }
    filler_keypoints = {
        "left_forearm_mid": 0.5 * (human_keypoints["left_wrist"] + human_keypoints["left_elbow"]),
        "left_upperarm_mid": 0.5 * (human_keypoints["left_elbow"] + human_keypoints["left_shoulder"]),
        "torso_mid": 0.5 * (human_keypoints["neck"] + human_keypoints["pelvis"]),
        "right_upperarm_mid": 0.5 * (human_keypoints["right_shoulder"] + human_keypoints["right_elbow"]),
        "right_forearm_mid": 0.5 * (human_keypoints["right_elbow"] + human_keypoints["right_wrist"]),
    }
    human_keypoints.update(filler_keypoints)
    filler_names = set(filler_keypoints.keys())

    human_bones = [
        ("left_wrist", "left_elbow"),
        ("left_elbow", "left_shoulder"),
        ("left_shoulder", "neck"),
        ("neck", "head"),
        ("neck", "right_shoulder"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("neck", "pelvis"),
    ]

    # Critical pair: left_wrist (i) vs forearm_link -> wrist_1_link (j)
    p_hi = human_keypoints["left_wrist"]
    p_rj0 = p_forearm
    p_rj1 = p_wrist1
    seg = p_rj1 - p_rj0
    seg_hat = seg / np.linalg.norm(seg)
    s_star = float(np.clip(np.dot(p_hi - p_rj0, seg) / np.dot(seg, seg), 0.0, 1.0))
    p_rj = (1.0 - s_star) * p_rj0 + s_star * p_rj1

    diff = p_rj - p_hi
    d_c = float(np.linalg.norm(diff))
    d_ij = d_c - (r_r + r_h)
    u_rh = diff / d_c

    surf_r = p_rj - r_r * u_rh
    surf_h = p_hi + r_h * u_rh

    scene_center = np.array([0.26, 0.06, 1.38])
    cam_pos_local = np.array([0.14, -2.62, 0.14])
    cam_target_local = np.array([0.0, 0.0, 0.0])
    cam_pos = scene_center + cam_pos_local
    cam_target = scene_center + cam_target_local
    fov_deg = 40.0
    view_dir = cam_target - cam_pos
    view_dir /= np.linalg.norm(view_dir)

    # Radius indicator directions cleanly visible in camera plane
    rad_r_dir = np.cross(view_dir, seg_hat)
    if np.linalg.norm(rad_r_dir) < 1e-6:
        rad_r_dir = np.array([0.0, 0.0, 1.0])
    rad_r_dir /= np.linalg.norm(rad_r_dir)
    if rad_r_dir[2] < 0.0:
        rad_r_dir = -rad_r_dir
    rad_r_end = p_rj + r_r * rad_r_dir

    rad_h_dir = np.cross(view_dir, u_rh)
    if np.linalg.norm(rad_h_dir) < 1e-6:
        rad_h_dir = np.array([1.0, 0.0, 0.0])
    rad_h_dir /= np.linalg.norm(rad_h_dir)
    if rad_h_dir[2] > 0.0:
        rad_h_dir = -rad_h_dir
    rad_h_end = p_hi + r_h * rad_h_dir

    # Small right-angle square points at p_rj between -u_rh and +seg_hat
    sq = 0.036
    ra_a = p_rj + sq * seg_hat
    ra_b = p_rj + sq * seg_hat - sq * u_rh
    ra_c = p_rj - sq * u_rh

    # Illustrative kinematic vectors matching Eq. (6)-(7) & user's reference style
    v_rj_end = p_rj + np.array([0.04, -0.02, -0.17])       # robot moving toward human
    a_s_end = p_rj + 0.14 * u_rh                           # braking deceleration opposing approach
    v_hi_end = p_hi + np.array([-0.14, 0.01, 0.10])        # human approaching robot
    a_hi_end = p_hi + np.array([0.13, -0.01, 0.09])        # human decelerating/changing direction

    # Unit vector arrow along u_rh starting at p_hi
    u_rh_tip = p_hi + 0.14 * u_rh

    # Subtle group anchor labels
    label_robot_caps = p_wrist1 + np.array([0.0, -0.02, 0.17])
    label_human_sph = human_keypoints["head"] + np.array([0.02, 0.0, 0.13])

    # Verify global closest pair across all human spheres and robot capsules
    min_secondary = float("inf")
    min_secondary_info = ""
    for kp_name, kp_p in human_keypoints.items():
        kp_r = 0.115 if kp_name == "head" else r_h
        for seg_name, a, b, seg_r, _ in robot_segments:
            ab = b - a
            s = float(np.clip(np.dot(kp_p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
            dist = float(np.linalg.norm(kp_p - (a + s * ab))) - (seg_r + kp_r)
            if not (kp_name == "left_wrist" and seg_name == "forearm_to_wrist1"):
                if dist < min_secondary:
                    min_secondary = dist
                    min_secondary_info = f"{kp_name} <-> {seg_name} (d_surf={dist:.3f} m)"

    points_3d: Dict[str, List[float]] = {
        "p_rj0": p_rj0.tolist(),
        "p_rj1": p_rj1.tolist(),
        "p_wrist2": p_wrist2.tolist(),
        "p_tool0": p_tool0.tolist(),
        "p_rj": p_rj.tolist(),
        "p_hi": p_hi.tolist(),
        "surf_r": surf_r.tolist(),
        "surf_h": surf_h.tolist(),
        "rad_r_end": rad_r_end.tolist(),
        "rad_h_end": rad_h_end.tolist(),
        "ra_a": ra_a.tolist(),
        "ra_b": ra_b.tolist(),
        "ra_c": ra_c.tolist(),
        "v_rj_end": v_rj_end.tolist(),
        "a_s_end": a_s_end.tolist(),
        "v_hi_end": v_hi_end.tolist(),
        "a_hi_end": a_hi_end.tolist(),
        "u_rh_tip": u_rh_tip.tolist(),
        "label_robot_caps": label_robot_caps.tolist(),
        "label_human_sph": label_human_sph.tolist(),
    }

    return {
        "mw": mw,
        "q": q,
        "robot_segments": robot_segments,
        "human_keypoints": human_keypoints,
        "filler_names": filler_names,
        "human_bones": human_bones,
        "r_r": r_r,
        "r_h": r_h,
        "s_star": s_star,
        "d_c": d_c,
        "d_ij": d_ij,
        "min_secondary": min_secondary,
        "min_secondary_info": min_secondary_info,
        "scene_center": scene_center.tolist(),
        "camera": {
            "position": cam_pos_local.tolist(),
            "target": cam_target_local.tolist(),
            "fov_deg": fov_deg,
            "up": [0.0, 0.0, 1.0],
        },
        "points_3d": points_3d,
        "points_3d_shifted": {k: (np.asarray(v, dtype=float) - scene_center).tolist() for k, v in points_3d.items()},
    }


# ==============================================================================
# Mode 1: --serve (Live Meshcat Scene)
# ==============================================================================

def _camera_frame(camera_cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Return (T_target, R_cam, dist, fov_deg, cam_pos) for exact Meshcat + pinhole sync."""
    cam_pos = np.asarray(camera_cfg["position"], dtype=float)
    cam_target = np.asarray(camera_cfg["target"], dtype=float)
    up_world = np.asarray(camera_cfg.get("up", [0.0, 0.0, 1.0]), dtype=float)
    fov_deg = float(camera_cfg["fov_deg"])

    diff = cam_pos - cam_target
    dist = float(np.linalg.norm(diff))
    z_c = diff / dist
    x_c = np.cross(up_world, z_c)
    x_c = x_c / np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    R_cam = np.column_stack([x_c, y_c, z_c])

    T_target = np.eye(4)
    T_target[:3, :3] = R_cam
    T_target[:3, 3] = cam_target
    return T_target, R_cam, dist, fov_deg, cam_pos


def project_points_pinhole(
    points_3d: Dict[str, List[float]],
    camera_cfg: Dict[str, Any],
    width: int,
    height: int,
) -> Dict[str, List[float]]:
    """Project 3D world points into exact top-left PNG pixel coordinates."""
    _, R_cam, _, fov_deg, cam_pos = _camera_frame(camera_cfg)
    f = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    aspect = float(width) / float(height)
    out: Dict[str, List[float]] = {}
    for k, p in points_3d.items():
        p_c = R_cam.T @ (np.asarray(p, dtype=float) - cam_pos)
        depth = float(-p_c[2])
        if depth <= 1e-6:
            depth = 1e-6
        ndc_x = (p_c[0] * f / aspect) / depth
        ndc_y = (p_c[1] * f) / depth
        px = (ndc_x * 0.5 + 0.5) * width
        py = (-ndc_y * 0.5 + 0.5) * height
        out[k] = [float(px), float(py)]
    return out


def apply_meshcat_camera(viewer: meshcat.Visualizer, camera_cfg: Dict[str, Any], *, set_fov: bool = True) -> None:
    """Place camera around world origin (0,0,0) using Meshcat's native Rx(+pi/2) node."""
    cam_pos = np.asarray(camera_cfg["position"], dtype=float)
    fov_deg = float(camera_cfg["fov_deg"])

    # Meshcat creates /Cameras/default/rotated with Rx(+pi/2), mapping local +Y -> world +Z.
    R_rot = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])
    p_local = (R_rot.T @ cam_pos).tolist()

    viewer["/Cameras/default"].set_transform(np.eye(4))
    cam_obj = viewer["/Cameras/default/rotated/<object>"]
    cam_obj.set_property("position", p_local)
    if set_fov:
        cam_obj.set_property("fov", fov_deg)
    cam_obj.set_property("zoom", 1.0)


def serve_scene(
    port: int,
    scene_json: Path,
    capture_out: Optional[Path] = None,
    proj_out: Optional[Path] = None,
    capture_delay_s: float = 2.5,
) -> None:
    scene = build_scene_geometry()
    mw = scene["mw"]
    q = scene["q"]

    print(
        f"[SCENE] s*={scene['s_star']:.4f} | d_c={scene['d_c']:.4f} m | "
        f"d_ij={scene['d_ij']:.4f} m | closest other: {scene['min_secondary_info']}",
        flush=True,
    )

    scene_center = np.asarray(scene["scene_center"], dtype=float)

    # Start Meshcat server (avoid meshcat's args.append(*server_args) bug with 2-element lists)
    viewer = meshcat.Visualizer()
    filt_visual = _build_filtered_ur10e_visual_model(mw)
    viz = MeshcatVisualizer(mw.model, pin.GeometryModel(), filt_visual)
    viz.initViewer(viewer=viewer, open=False)
    viz.loadViewerModel()
    viz.display(q)
    # Shift the entire UR10e visual tree so the scene center sits at world (0,0,0),
    # matching OrbitControls' default world target identically.
    viewer["pinocchio"].set_transform(tf.translation_matrix(-scene_center))

    # Clean white studio look: hide Grid & Axes and lock camera to exact view
    viewer["/Grid"].set_property("visible", False)
    viewer["/Axes"].set_property("visible", False)
    viewer["/Background"].set_property("top_color", [1.0, 1.0, 1.0])
    viewer["/Background"].set_property("bottom_color", [1.0, 1.0, 1.0])
    apply_meshcat_camera(viewer, scene["camera"])

    # Seamless translucent blue robot capsules covering the entire UR10e arm
    for seg_name, p0, p1, cap_r, is_crit in scene["robot_segments"]:
        cap_mesh = make_capsule_mesh(p0 - scene_center, p1 - scene_center, cap_r, n_lon=48, n_lat=16)
        mat = g.MeshPhongMaterial(
            color=0x2563EB if is_crit else 0x3B82F6,
            opacity=0.28 if is_crit else 0.21,
            transparent=True,
            depthWrite=False,
            shininess=45,
        )
        viewer[f"capsules/{seg_name}"].set_object(cap_mesh, mat)

    # Human skeleton bones (slim slate cylinders, shifted to centered world frame)
    bone_mat = g.MeshPhongMaterial(color=0x475569, opacity=0.92, transparent=True, shininess=30)
    for idx, (k0, k1) in enumerate(scene["human_bones"]):
        p0 = scene["human_keypoints"][k0] - scene_center
        p1 = scene["human_keypoints"][k1] - scene_center
        length, T = _cylinder_transform(p0, p1)
        bone_node = viewer[f"human/bones/{idx}_{k0}_{k1}"]
        bone_node.set_object(g.Cylinder(length, radius=0.015), bone_mat)
        bone_node.set_transform(T)

    # Human keypoints: core dot + enlarged protective translucent sphere covering the whole body
    filler_names = scene.get("filler_names", set())
    for kp_name, pos in scene["human_keypoints"].items():
        is_crit = kp_name == "left_wrist"
        is_filler = kp_name in filler_names
        T_kp = tf.translation_matrix(pos - scene_center)

        if not is_filler:
            core_node = viewer[f"human/cores/{kp_name}"]
            core_node.set_object(
                g.Sphere(0.016 if is_crit else 0.014),
                g.MeshPhongMaterial(color=0xBE123C if is_crit else 0x334155, shininess=40),
            )
            core_node.set_transform(T_kp)

        sph_node = viewer[f"human/spheres/{kp_name}"]
        sph_r = 0.115 if kp_name == "head" else scene["r_h"]
        sph_mat = g.MeshPhongMaterial(
            color=0xE11D48 if is_crit else 0x94A3B8,
            opacity=0.26 if is_crit else 0.18,
            transparent=True,
            depthWrite=False,
            shininess=40,
        )
        sph_node.set_object(g.Sphere(sph_r), sph_mat)
        sph_node.set_transform(T_kp)

    # Write scene metadata & exact 3D points for Three.js projection
    scene_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "url": viewer.url(),
        "camera": scene["camera"],
        "points_3d": scene["points_3d"],
        "r_r": scene["r_r"],
        "r_h": scene["r_h"],
        "s_star": scene["s_star"],
        "d_c": scene["d_c"],
        "d_ij": scene["d_ij"],
    }
    scene_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[MESHCAT_URL] {viewer.url()}", flush=True)
    print(f"[SCENE_JSON] {scene_json}", flush=True)

    if capture_out is not None and proj_out is not None:
        print("[CAPTURE_WAIT] Waiting for browser client to connect and render...", flush=True)
        # First connection handshake
        _ = viewer.get_image()
        time.sleep(max(capture_delay_s, 0.5))

        def _non_white_count(pil_img: Image.Image) -> int:
            arr = np.asarray(pil_img.convert("RGB"))
            return int(np.sum(np.any(arr < 250, axis=2)))

        # Attempt 1: exact side camera + fov=32
        apply_meshcat_camera(viewer, scene["camera"], set_fov=True)
        time.sleep(0.4)
        img = viewer.get_image()
        n_fg = _non_white_count(img)
        print(f"[CAPTURE_TRY1] non_white_px={n_fg} size={img.size}", flush=True)

        # Attempt 2: exact side camera, untouched default fov=75
        used_camera = dict(scene["camera"])
        if n_fg < 500:
            apply_meshcat_camera(viewer, scene["camera"], set_fov=False)
            viewer["/Cameras/default/rotated/<object>"].set_property("fov", 75.0)
            time.sleep(0.4)
            img = viewer.get_image()
            n_fg = _non_white_count(img)
            used_camera["fov_deg"] = 75.0
            print(f"[CAPTURE_TRY2_FOV75] non_white_px={n_fg} size={img.size}", flush=True)

        # Attempt 3: fallback to pure default camera (just verify WebGL capture works)
        if n_fg < 500:
            viewer["/Cameras/default"].set_transform(np.eye(4))
            viewer["/Cameras/default/rotated/<object>"].set_property("position", [3.0, 1.0, 0.0])
            viewer["/Cameras/default/rotated/<object>"].set_property("fov", 75.0)
            time.sleep(0.4)
            img = viewer.get_image()
            n_fg = _non_white_count(img)
            used_camera["position"] = [3.0, 0.0, 1.0]
            used_camera["target"] = [0.0, 0.0, 0.0]
            used_camera["fov_deg"] = 75.0
            print(f"[CAPTURE_TRY3_DEFAULT] non_white_px={n_fg} size={img.size}", flush=True)

        capture_out.parent.mkdir(parents=True, exist_ok=True)
        img.save(capture_out)
        w, h = img.size
        pts_2d = project_points_pinhole(scene["points_3d_shifted"], used_camera, w, h)
        proj_out.parent.mkdir(parents=True, exist_ok=True)
        proj_out.write_text(
            json.dumps({"width": w, "height": h, "camera": used_camera, "points_2d": pts_2d}, indent=2),
            encoding="utf-8",
        )
        print(f"[CAPTURE_OK] Saved {capture_out} ({w}x{h}) non_white_px={n_fg}", flush=True)
        print(f"[PROJ_OK] Saved {proj_out}", flush=True)
        return

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


# ==============================================================================
# Mode 2: --annotate (Matplotlib + LaTeX Vector Overlay)
# ==============================================================================

def _configure_tex(use_tex: bool) -> bool:
    tex_ok = use_tex and (shutil.which("pdflatex") is not None or shutil.which("latex") is not None)
    plt.rcParams.update({
        "text.usetex": tex_ok,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
    })
    return tex_ok


def _auto_crop_white(
    img: np.ndarray,
    points_2d: Dict[str, List[float]],
    pad_frac: float = 0.06,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Crop excess white border around rendered meshes and shift 2D points."""
    rgb = img[..., :3]
    mask = np.any(rgb < 248, axis=2)
    ys, xs = np.where(mask)
    h, w = img.shape[:2]
    if xs.size == 0 or ys.size == 0:
        return img, {k: np.asarray(v, dtype=float) for k, v in points_2d.items()}

    # Include projected annotation endpoints inside the bounding box
    all_x = [int(xs.min()), int(xs.max())]
    all_y = [int(ys.min()), int(ys.max())]
    for v in points_2d.values():
        all_x.append(int(round(v[0])))
        all_y.append(int(round(v[1])))

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    pad_x = max(28, int((x_max - x_min) * pad_frac))
    pad_y = max(28, int((y_max - y_min) * pad_frac))

    x0 = max(0, x_min - pad_x)
    x1 = min(w, x_max + pad_x)
    y0 = max(0, y_min - pad_y)
    y1 = min(h, y_max + pad_y)

    cropped = img[y0:y1, x0:x1]
    shifted = {k: np.array([float(v[0]) - x0, float(v[1]) - y0], dtype=float) for k, v in points_2d.items()}
    return cropped, shifted


def _draw_arrow(
    ax: plt.Axes,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    color: str,
    lw: float = 2.2,
    mutation_scale: float = 15,
    arrowstyle: str = "-|>",
    zorder: int = 8,
    linestyle: str = "-",
) -> None:
    patch = mpatches.FancyArrowPatch(
        (float(p0[0]), float(p0[1])),
        (float(p1[0]), float(p1[1])),
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=linestyle,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _label(
    ax: plt.Axes,
    xy: np.ndarray,
    text: str,
    *,
    offset: Tuple[float, float] = (0.0, 0.0),
    color: str = "#111827",
    fontsize: float = 13.5,
    ha: str = "center",
    va: str = "center",
    halo: bool = True,
    halo_alpha: float = 0.78,
    zorder: int = 12,
) -> None:
    bbox = (
        dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=halo_alpha)
        if halo
        else None
    )
    ax.text(
        float(xy[0]) + offset[0],
        float(xy[1]) + offset[1],
        text,
        color=color,
        fontsize=fontsize,
        ha=ha,
        va=va,
        bbox=bbox,
        zorder=zorder,
    )


def annotate_frame(
    raw_png: Path,
    proj_json: Path,
    output_dir: Path,
    use_tex: bool = True,
) -> Tuple[Path, Path]:
    tex_ok = _configure_tex(use_tex)
    img = np.asarray(Image.open(raw_png).convert("RGB"))
    proj = json.loads(proj_json.read_text(encoding="utf-8"))
    pts_raw: Dict[str, List[float]] = proj["points_2d"]

    cropped, pts = _auto_crop_white(img, pts_raw, pad_frac=0.075)
    ch, cw = cropped.shape[:2]

    # Figure sized cleanly for IEEE two-column width (~7.2 in wide)
    fig_w = 7.4
    fig_h = fig_w * (ch / max(cw, 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.imshow(cropped, interpolation="lanczos")
    ax.set_xlim(0, cw)
    ax.set_ylim(ch, 0)
    ax.axis("off")

    # Scale offsets cleanly relative to image width
    s = cw / 1000.0

    p_rj0 = pts["p_rj0"]
    p_rj1 = pts["p_rj1"]
    p_rj = pts["p_rj"]
    p_hi = pts["p_hi"]
    surf_r = pts["surf_r"]
    surf_h = pts["surf_h"]
    ra_a, ra_b, ra_c = pts["ra_a"], pts["ra_b"], pts["ra_c"]
    a_s_end = pts["a_s_end"]
    a_hi_end = pts["a_hi_end"]

    # Unit vectors in 2D image space for clean, overlap-free illustrative fan-out
    gap_vec = surf_r - surf_h
    gap_hat = gap_vec / max(np.linalg.norm(gap_vec), 1e-6)
    seg_vec = p_rj1 - p_rj0
    seg_hat = seg_vec / max(np.linalg.norm(seg_vec), 1e-6)
    # Outward normal pointing above the forearm capsule in image coords (y grows downward)
    seg_up = np.array([seg_hat[1], -seg_hat[0]])
    if seg_up[1] > 0.0:
        seg_up = -seg_up

    # Exact projected capsule/sphere radius in cropped pixels
    r_px_r = float(np.linalg.norm(pts["rad_r_end"] - p_rj))
    r_px_h = float(np.linalg.norm(pts["rad_h_end"] - p_hi))

    # 1. Link centerline segment (p_{r,j} -> p_{r,j+1})
    ax.plot(
        [p_rj0[0], p_rj1[0]],
        [p_rj0[1], p_rj1[1]],
        color="#1E293B",
        linestyle="--",
        lw=1.7,
        zorder=5,
    )
    if "p_wrist2" in pts and "p_tool0" in pts:
        w2, t0 = pts["p_wrist2"], pts["p_tool0"]
        ax.plot([p_rj1[0], w2[0], t0[0]], [p_rj1[1], w2[1], t0[1]],
                color="#334155", linestyle=":", lw=1.2, alpha=0.75, zorder=4)

    # 2. Right-angle symbol showing orthogonal projection s*_{ij} (Eq. 4)
    ax.plot([ra_a[0], ra_b[0], ra_c[0]], [ra_a[1], ra_b[1], ra_c[1]],
            color="#0F172A", lw=1.4, zorder=6)

    # 3. Full centerline distance line from p_{hi} to p_{rj}
    ax.plot([p_hi[0], p_rj[0]], [p_hi[1], p_rj[1]],
            color="#0F172A", linestyle="-", lw=1.35, alpha=0.80, zorder=6)

    # 4. Parallel offset CAD dimension arrow for surface clearance d_{ij} (Eq. 5)
    #    Shifted left perpendicular to gap_hat so it never overlaps u_{rh,ij}.
    n_left = np.array([-gap_hat[1], gap_hat[0]])
    if n_left[0] > 0.0:
        n_left = -n_left
    dim_off = 34.0 * s
    tick_pad = 7.0 * s
    d_h = surf_h + dim_off * n_left
    d_r = surf_r + dim_off * n_left
    ax.plot([surf_h[0], (d_h + tick_pad * n_left)[0]], [surf_h[1], (d_h + tick_pad * n_left)[1]],
            color="#475569", lw=1.05, alpha=0.80, zorder=7)
    ax.plot([surf_r[0], (d_r + tick_pad * n_left)[0]], [surf_r[1], (d_r + tick_pad * n_left)[1]],
            color="#475569", lw=1.05, alpha=0.80, zorder=7)
    _draw_arrow(
        ax, d_h, d_r,
        color="#0F172A", lw=2.1, mutation_scale=12, arrowstyle="<|-|>", zorder=9,
    )

    # 5. Unit vector arrow u_{rh,ij} (Eq. 6) on the centerline starting at p_{hi}
    u_rh_tip = p_hi + (r_px_h + 22.0 * s) * gap_hat
    _draw_arrow(
        ax, p_hi, u_rh_tip,
        color="#1E3A8A", lw=2.6, mutation_scale=14, arrowstyle="-|>", zorder=10,
    )

    # 6. Radius callouts r_r (clean cross-section on left half of forearm) & r_h (lower-right rim)
    rr_origin = 0.72 * p_rj0 + 0.28 * p_rj1
    rr_tip = rr_origin + r_px_r * seg_up
    _draw_arrow(ax, rr_origin, rr_tip, color="#1D4ED8", lw=1.8, mutation_scale=11, arrowstyle="-|>", zorder=9)

    rh_dir = np.array([0.48, 0.877])
    rh_dir /= np.linalg.norm(rh_dir)
    rh_tip = p_hi + r_px_h * rh_dir
    _draw_arrow(ax, p_hi, rh_tip, color="#BE123C", lw=1.8, mutation_scale=11, arrowstyle="-|>", zorder=9)

    # 7. Kinematic vectors fanned cleanly away from centerline & offset dimension arrow
    # v_{rj}: fanned cleanly into open white gap below wrist_2/tool0
    v_rj_end = p_rj + np.array([105.0 * s, 96.0 * s])
    _draw_arrow(ax, p_rj, v_rj_end, color="#DC2626", lw=2.5, mutation_scale=15, zorder=10)
    # a_s: braking deceleration along +u_{rh,ij} opposing approach
    _draw_arrow(ax, p_rj, a_s_end, color="#D97706", lw=2.5, mutation_scale=15, zorder=10)
    # v_{hi}: fanned cleanly left-downward/horizontal to stay clear of the offset d_{ij} arrow
    v_hi_end = p_hi + np.array([-126.0 * s, -16.0 * s])
    _draw_arrow(ax, p_hi, v_hi_end, color="#2563EB", lw=2.5, mutation_scale=15, zorder=10)
    # \dot{v}_{hi}: decelerating / reversing component toward right-up
    _draw_arrow(ax, p_hi, a_hi_end, color="#15803D", lw=2.4, mutation_scale=14, zorder=10)

    # 8. Solid marker dots at key points
    ax.scatter([p_rj0[0], p_rj1[0]], [p_rj0[1], p_rj1[1]], s=28, color="#0F172A", edgecolor="white", lw=0.8, zorder=11)
    ax.scatter([p_rj[0]], [p_rj[1]], s=44, color="#1D4ED8", edgecolor="white", lw=0.9, zorder=11)
    ax.scatter([p_hi[0]], [p_hi[1]], s=44, color="#BE123C", edgecolor="white", lw=0.9, zorder=11)
    ax.scatter([surf_r[0], surf_h[0]], [surf_r[1], surf_h[1]], s=18, color="#0F172A", edgecolor="white", lw=0.6, zorder=10)

    # 9. Crisp LaTeX labels (zero overlap, minimal halos)
    v_dot = r"\dot{\bm{v}}" if tex_ok else r"\dot{v}"
    _label(ax, p_rj0, r"$p_{r,j}$", offset=(-6 * s, 74 * s), fontsize=13.5, halo=False)
    _label(ax, p_rj1, r"$p_{r,j+1}$", offset=(-30 * s, -34 * s), fontsize=13.5, halo_alpha=0.82)
    _label(ax, p_rj, r"$p_{rj}$", offset=(-32 * s, -22 * s), color="#1E3A8A", fontsize=13.5, halo_alpha=0.72)
    _label(ax, p_hi, r"$p_{hi}$", offset=(-42 * s, 26 * s), color="#9F1239", fontsize=13.5, halo=False)

    # Surface clearance d_{ij} (left of offset dimension arrow) & unit vector u_{rh,ij} (right of navy arrow)
    mid_d = 0.5 * (d_h + d_r)
    _label(ax, mid_d, r"$d_{ij}$", offset=(-26 * s, -4 * s), color="#0F172A", fontsize=14, halo=False)
    _label(ax, u_rh_tip, r"$u_{rh,ij}$", offset=(46 * s, -12 * s), color="#1E3A8A", fontsize=12.5, halo=False)

    # Radii labels cleanly beside their respective shafts
    mid_rr = 0.5 * (rr_origin + rr_tip)
    mid_rh = 0.5 * (p_hi + rh_tip)
    _label(ax, mid_rr, r"$r_r$", offset=(-20 * s, -6 * s), color="#1D4ED8", fontsize=13, halo=False)
    _label(ax, mid_rh, r"$r_h$", offset=(26 * s, 0 * s), color="#BE123C", fontsize=13, halo=False)

    # Velocity & acceleration vector labels
    _label(ax, v_rj_end, r"$v_{rj}$", offset=(26 * s, 6 * s), color="#B91C1C", fontsize=14, halo=False)
    _label(ax, a_s_end, r"$a_s$", offset=(-24 * s, -6 * s), color="#B45309", fontsize=14, halo=False)
    _label(ax, v_hi_end, r"$v_{hi}$", offset=(-28 * s, -4 * s), color="#1D4ED8", fontsize=14, halo=False)
    _label(ax, a_hi_end, rf"${v_dot}_{{hi}}$", offset=(26 * s, -12 * s), color="#15803D", fontsize=14, halo=False)

    # Subtle group annotations
    if "label_robot_caps" in pts:
        _label(ax, pts["label_robot_caps"], r"\textbf{Robot Link Capsules}" if tex_ok else "Robot Link Capsules",
               offset=(-52 * s, -34 * s), color="#1E3A8A", fontsize=12.5, halo=False)
    if "label_human_sph" in pts:
        _label(ax, pts["label_human_sph"], r"\textbf{Human Keypoint Spheres}" if tex_ok else "Human Keypoint Spheres",
               offset=(-28 * s, -22 * s), color="#475569", fontsize=12.5, halo=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "fig_capsule_sphere_modeling.pdf"
    png_path = output_dir / "fig_capsule_sphere_modeling.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")
    print(f"[OK] Saved {png_path}")
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Meshcat-based human-sphere / robot-capsule modeling figure.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="Serve the clean UR10e + capsules + human skeleton in Meshcat.")
    mode.add_argument("--annotate", action="store_true", help="Overlay LaTeX math annotations onto a captured Meshcat PNG.")

    parser.add_argument("--port", type=int, default=7005, help="Web port for Meshcat server (--serve).")
    parser.add_argument("--scene-json", type=Path, default=Path("capsule_scene_3d.json"), help="Output path for 3D point metadata (--serve).")
    parser.add_argument("--capture-out", type=Path, default=None, help="Wait for browser client, capture clean WebGL PNG, and exit (--serve).")
    parser.add_argument("--proj-out", type=Path, default=None, help="Output path for exact projected 2D pixel JSON when --capture-out is set.")
    parser.add_argument("--capture-delay", type=float, default=2.5, help="Seconds to wait after client connects before final capture.")

    parser.add_argument("--raw-png", type=Path, default=None, help="Raw PNG captured from Meshcat (--annotate).")
    parser.add_argument("--proj-json", type=Path, default=None, help="Projected 2D pixel JSON from Three.js (--annotate).")
    parser.add_argument("--output-dir", type=Path, default=Path("images/Section_III"), help="Output folder for PDF/PNG (--annotate).")
    parser.add_argument("--no-usetex", action="store_true", help="Disable matplotlib LaTeX rendering (--annotate).")
    args = parser.parse_args()

    if args.serve:
        serve_scene(
            port=args.port,
            scene_json=args.scene_json,
            capture_out=args.capture_out,
            proj_out=args.proj_out,
            capture_delay_s=args.capture_delay,
        )
    else:
        if args.raw_png is None or args.proj_json is None:
            raise SystemExit("--annotate requires both --raw-png and --proj-json.")
        annotate_frame(
            raw_png=args.raw_png,
            proj_json=args.proj_json,
            output_dir=args.output_dir,
            use_tex=(not args.no_usetex),
        )


if __name__ == "__main__":
    main()
