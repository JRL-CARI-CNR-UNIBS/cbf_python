"""Offline replica of the ROS 2 `zed_skeleton_kinematics` velocity/acceleration filter.

Mirrors `/home/galileo/projects/zed_kinematics_ws/src/zed_skeleton_kinematics/
zed_skeleton_kinematics/skeleton_kinematics_node.py` in pure NumPy so recorded
skeleton CSV files can be swept and regenerated without re-running ROS 2.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_KEYPOINT_X_RE = re.compile(r"^keypoint(\d+)_x$")


def _fmt_float_tag(value: float) -> str:
    """Format a float cleanly for filenames (e.g. 8.0 -> '8', 7.5 -> '7p5')."""
    if float(value).is_integer():
        return str(int(round(value)))
    return f"{value:g}".replace("-", "m").replace(".", "p")


@dataclass
class ZedFilterConfig:
    """Parameters matching `SkeletonKinematicsNode` plus optional acc post-filters."""

    filter_type: str = "savgol"
    kf_sigma_meas: float = 0.01
    kf_sigma_a: float = 4.0
    kf_tau_a: float = 0.08
    window_size: int = 25
    poly_order: int = 2
    fcutoff_hz: float = -1.0
    max_gap_sec: float = 0.25
    max_jump_m: float = 0.35
    acc_cutoff_hz: float = -1.0
    acc_max_norm: Optional[float] = None

    def __post_init__(self) -> None:
        self.filter_type = str(self.filter_type).strip().lower()
        if self.filter_type not in {"savgol", "kf"}:
            raise ValueError(
                f"Unsupported filter_type {self.filter_type!r}; expected 'savgol' or 'kf'."
            )

    @property
    def effective_window_size(self) -> int:
        return max(int(self.window_size), max(3, int(self.poly_order) + 1))

    def label(self) -> str:
        if self.filter_type == "kf":
            return f"kf(tau={self.kf_tau_a:g}s, sa={self.kf_sigma_a:g}, R={self.kf_sigma_meas:g}m)"
        fc_str = "off" if self.fcutoff_hz <= 0.0 else f"{self.fcutoff_hz:g}Hz"
        parts = [f"w={self.effective_window_size}", f"p={self.poly_order}", f"fc={fc_str}"]
        if self.acc_cutoff_hz > 0.0:
            parts.append(f"afc={self.acc_cutoff_hz:g}Hz")
        if self.acc_max_norm is not None and self.acc_max_norm > 0.0:
            parts.append(f"amax={self.acc_max_norm:g}")
        return ", ".join(parts)

    def filename_tag(self) -> str:
        if self.filter_type == "kf":
            return (
                f"kf_tau{_fmt_float_tag(self.kf_tau_a)}"
                f"_sa{_fmt_float_tag(self.kf_sigma_a)}"
                f"_r{_fmt_float_tag(self.kf_sigma_meas)}"
            )
        fc_str = "off" if self.fcutoff_hz <= 0.0 else _fmt_float_tag(self.fcutoff_hz)
        tag = f"w{self.effective_window_size}_p{self.poly_order}_fc{fc_str}"
        if self.acc_cutoff_hz > 0.0:
            tag += f"_afc{_fmt_float_tag(self.acc_cutoff_hz)}"
        if self.acc_max_norm is not None and self.acc_max_norm > 0.0:
            tag += f"_amax{_fmt_float_tag(self.acc_max_norm)}"
        return tag


def _is_zero_vec3(x: float, y: float, z: float) -> bool:
    return (abs(x) < 1e-12) and (abs(y) < 1e-12) and (abs(z) < 1e-12)


def _sg_derivatives_last_xyz(
    ts: np.ndarray,
    X: np.ndarray,
    order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Local causal polynomial fit evaluated at `ts[-1]` (matches Numba kernel)."""
    n = ts.size
    if n < order + 1:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    t_rel = ts - ts[-1]
    p = order + 1
    V = np.vander(t_rel, N=p, increasing=True)
    G = V.T @ V
    lam = 1e-12 * (float(np.trace(G)) / p + 1e-12)
    G_reg = G.copy()
    G_reg[np.diag_indices(p)] += lam

    rhs = V.T @ X  # shape (p, 3)
    coeffs = np.linalg.solve(G_reg, rhs)

    vel = np.zeros(3, dtype=np.float64)
    acc = np.zeros(3, dtype=np.float64)
    if order >= 1:
        vel = coeffs[1].copy()
    if order >= 2:
        acc = 2.0 * coeffs[2]
    return vel, acc


def _lpf_update_one_pole(
    raw: np.ndarray,
    t_now: float,
    prev_val: np.ndarray,
    prev_t: float,
    cutoff_hz: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Causal one-pole EMA low-pass filter matching `_lpf_update_one_pole_numba`."""
    if cutoff_hz <= 0.0:
        out = raw.copy()
        return out, out.copy(), t_now

    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    if prev_t < 0.0:
        out = raw.copy()
        return out, out.copy(), t_now

    dt = t_now - prev_t
    if dt <= 0.0 or not math.isfinite(dt):
        alpha = 0.0
    else:
        alpha = dt / (tau + dt)

    out = prev_val + alpha * (raw - prev_val)
    return out, out.copy(), t_now


def _run_singer_kf_on_trajectory(
    ts_arr: np.ndarray,
    pos_arr: np.ndarray,
    cfg: ZedFilterConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replay the Singer (Gauss-Markov) 3-state Kalman filter per axis."""
    n_samples = ts_arr.size
    vel_out = np.zeros((n_samples, 3), dtype=np.float64)
    acc_out = np.zeros((n_samples, 3), dtype=np.float64)

    sigma_meas = float(cfg.kf_sigma_meas)
    sigma_a = float(cfg.kf_sigma_a)
    tau_safe = max(float(cfg.kf_tau_a), 1e-6)
    alpha = 1.0 / tau_safe
    R = sigma_meas * sigma_meas
    sa2 = sigma_a * sigma_a
    q_c = 2.0 * alpha * sa2

    x = np.zeros((3, 3), dtype=np.float64)
    P = np.diag(np.array([R, 1.0, sa2], dtype=np.float64))
    last_t = -1.0
    last_p = np.zeros(3, dtype=np.float64)

    for idx in range(n_samples):
        t_now = float(ts_arr[idx])
        px = float(pos_arr[idx, 0])
        py = float(pos_arr[idx, 1])
        pz = float(pos_arr[idx, 2])

        valid_sample = (
            math.isfinite(t_now)
            and math.isfinite(px)
            and math.isfinite(py)
            and math.isfinite(pz)
            and not _is_zero_vec3(px, py, pz)
        )

        if valid_sample:
            p_meas = np.array([px, py, pz], dtype=np.float64)
            need_init = last_t < 0.0
            dt = 0.0
            if not need_init:
                dt = t_now - last_t
                jump = math.sqrt(
                    (px - last_p[0]) ** 2 + (py - last_p[1]) ** 2 + (pz - last_p[2]) ** 2
                )
                if (
                    (not math.isfinite(dt))
                    or dt <= 0.0
                    or dt > cfg.max_gap_sec
                    or jump > cfg.max_jump_m
                ):
                    need_init = True

            if need_init:
                x[:] = 0.0
                x[0, :] = p_meas
                P = np.diag(np.array([R, 1.0, sa2], dtype=np.float64))
                last_t = t_now
                last_p = p_meas.copy()
                continue

            at = alpha * dt
            e_at = math.exp(-at)
            F = np.array(
                [
                    [1.0, dt, (at - 1.0 + e_at) / (alpha * alpha)],
                    [0.0, 1.0, (1.0 - e_at) / alpha],
                    [0.0, 0.0, e_at],
                ],
                dtype=np.float64,
            )
            dt2 = dt * dt
            dt3 = dt2 * dt
            dt4 = dt3 * dt
            dt5 = dt4 * dt
            Q = q_c * np.array(
                [
                    [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                    [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                    [dt3 / 6.0, dt2 / 2.0, dt],
                ],
                dtype=np.float64,
            )

            x = F @ x
            P = F @ P @ F.T + Q
            S = P[0, 0] + R
            K = P[:, 0] / S
            x = x + np.outer(K, p_meas - x[0, :])
            P = P - np.outer(K, P[0, :])
            P = 0.5 * (P + P.T)

            vel_out[idx] = x[1, :]
            acc_out[idx] = x[2, :]
            last_t = t_now
            last_p = p_meas.copy()
        else:
            if last_t >= 0.0 and math.isfinite(t_now) and (t_now - last_t) > cfg.max_gap_sec:
                last_t = -1.0
                x[:] = 0.0

    return vel_out, acc_out


def run_zed_kinematics_on_trajectory(
    ts: np.ndarray,
    pos: np.ndarray,
    cfg: ZedFilterConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replay `SkeletonKinematicsNode` on a single 3D keypoint trajectory.

    Args:
        ts: Shape `(N,)` monotonic timestamps in seconds.
        pos: Shape `(N, 3)` Cartesian positions in meters.
        cfg: Filter configuration.

    Returns:
        `(vel, acc)` arrays each of shape `(N, 3)` float64.
    """
    ts_arr = np.asarray(ts, dtype=np.float64)
    pos_arr = np.asarray(pos, dtype=np.float64)
    if ts_arr.ndim != 1:
        raise ValueError(f"ts must be 1D, got shape {ts_arr.shape}")
    if pos_arr.shape != (ts_arr.size, 3):
        raise ValueError(f"pos must have shape ({ts_arr.size}, 3), got {pos_arr.shape}")

    if cfg.filter_type == "kf":
        return _run_singer_kf_on_trajectory(ts_arr, pos_arr, cfg)

    n_samples = ts_arr.size
    vel_out = np.zeros((n_samples, 3), dtype=np.float64)
    acc_out = np.zeros((n_samples, 3), dtype=np.float64)

    win = cfg.effective_window_size
    order = int(cfg.poly_order)
    hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=win)

    prev_v = np.zeros(3, dtype=np.float64)
    prev_v_t = -1.0
    prev_a = np.zeros(3, dtype=np.float64)
    prev_a_t = -1.0

    for idx in range(n_samples):
        t_now = float(ts_arr[idx])
        x = float(pos_arr[idx, 0])
        y = float(pos_arr[idx, 1])
        z = float(pos_arr[idx, 2])

        valid_sample = (
            math.isfinite(t_now)
            and math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(z)
            and not _is_zero_vec3(x, y, z)
        )

        if valid_sample:
            if hist:
                last_t, lx, ly, lz = hist[-1]
                dt = t_now - last_t
                jump = math.sqrt((x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2)
                if dt <= 0.0 or dt > cfg.max_gap_sec or jump > cfg.max_jump_m:
                    hist.clear()
                    prev_v_t = -1.0
                    prev_v[:] = 0.0
                    prev_a_t = -1.0
                    prev_a[:] = 0.0

            hist.append((t_now, x, y, z))

            if len(hist) >= order + 1:
                m = len(hist)
                t_win = np.fromiter((h[0] for h in hist), dtype=np.float64, count=m)
                x_win = np.empty((m, 3), dtype=np.float64)
                for j, (_, hx, hy, hz) in enumerate(hist):
                    x_win[j, 0] = hx
                    x_win[j, 1] = hy
                    x_win[j, 2] = hz

                v_raw, a_raw = _sg_derivatives_last_xyz(t_win, x_win, order)
                v_filt, prev_v, prev_v_t = _lpf_update_one_pole(
                    v_raw, t_now, prev_v, prev_v_t, cfg.fcutoff_hz
                )
                a_filt, prev_a, prev_a_t = _lpf_update_one_pole(
                    a_raw, t_now, prev_a, prev_a_t, cfg.acc_cutoff_hz
                )

                if cfg.acc_max_norm is not None and cfg.acc_max_norm > 0.0:
                    a_norm = float(np.linalg.norm(a_filt))
                    if a_norm > cfg.acc_max_norm and a_norm > 0.0:
                        a_filt = a_filt * (cfg.acc_max_norm / a_norm)

                vel_out[idx] = v_filt
                acc_out[idx] = a_filt
        else:
            if hist and math.isfinite(t_now) and (t_now - hist[-1][0]) > cfg.max_gap_sec:
                hist.clear()
                prev_v_t = -1.0
                prev_v[:] = 0.0
                prev_a_t = -1.0
                prev_a[:] = 0.0

    return vel_out, acc_out


def detect_keypoint_ids(columns: Sequence[str]) -> List[int]:
    """Return sorted integer keypoint IDs found from `keypointXX_x` columns."""
    ids = set()
    for col in columns:
        match = _KEYPOINT_X_RE.match(col)
        if match:
            ids.add(int(match.group(1)))
    return sorted(ids)


def resolve_kinematics_columns(
    columns: Sequence[str],
    kp_id: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Return `(pos_cols, vel_cols, acc_cols)` for `kp_id`, supporting both naming schemes."""
    base = f"keypoint{kp_id:02d}"
    pos_cols = [f"{base}_{ax}" for ax in "xyz"]

    vel_std = [f"{base}_vel_{ax}" for ax in "xyz"]
    vel_alt = [f"{base}_{ax}_vel" for ax in "xyz"]
    vel_cols = vel_alt if (all(c in columns for c in vel_alt) and not all(c in columns for c in vel_std)) else vel_std

    acc_std = [f"{base}_acc_{ax}" for ax in "xyz"]
    acc_alt = [f"{base}_{ax}_acc" for ax in "xyz"]
    acc_cols = acc_alt if (all(c in columns for c in acc_alt) and not all(c in columns for c in acc_std)) else acc_std

    return pos_cols, vel_cols, acc_cols


def run_zed_kinematics_on_dataframe(
    df: pd.DataFrame,
    cfg: ZedFilterConfig,
) -> pd.DataFrame:
    """Recompute velocity and acceleration columns for all keypoints in `df`.

    All non-velocity/acceleration columns (including `time`, `is_world_frame`, and
    all keypoint position columns) and original column ordering are preserved verbatim.
    """
    if "time" not in df.columns:
        raise ValueError("DataFrame must contain a 'time' column.")

    out = df.copy()
    ts = out["time"].to_numpy(dtype=np.float64)
    kp_ids = detect_keypoint_ids(list(out.columns))
    if not kp_ids:
        raise ValueError("No keypoint position columns ('keypointXX_x') found in DataFrame.")

    for kp_id in kp_ids:
        pos_cols, vel_cols, acc_cols = resolve_kinematics_columns(list(out.columns), kp_id)
        if not all(c in out.columns for c in pos_cols):
            continue
        pos = out[pos_cols].to_numpy(dtype=np.float64)
        vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)
        for ax_idx, (vc, ac) in enumerate(zip(vel_cols, acc_cols)):
            out[vc] = vel[:, ax_idx]
            out[ac] = acc[:, ax_idx]

    return out


def find_latest_blind_human_csv(search_dir: Path) -> Path:
    """Return the latest raw `blind_human_*.csv` in `search_dir`, excluding `*_regen_*.csv`."""
    candidates = sorted(
        p for p in Path(search_dir).glob("blind_human_*.csv")
        if p.is_file() and "_regen_" not in p.name
    )
    if not candidates:
        raise FileNotFoundError(
            f"No raw blind_human_*.csv files (excluding *_regen_*.csv) found in {search_dir}"
        )
    return candidates[-1]
