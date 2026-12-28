"""
IEEE T-ASE Standalone Plot & Overleaf LaTeX Table Generator
===========================================================

Reads recorded Sharework HRI Validation Program runs (`run_metadata.yaml` +
the 8 CSV files written by `hri_logger_node.py`) and an optional blind-human
skeleton CSV, then generates:

  1. Standalone publication-ready PDF figures under
     `<output-dir>/Section_<section number>/` (strictly ONE plot per PDF file —
     no multi-panel subplots — ready to be composed directly in Overleaf).
  2. Individual IEEE T-ASE `booktabs` LaTeX table files (`table_*.txt`) saved
     alongside their section's figures in `Section_V-A/` .. `Section_V-F/`,
     ready to copy-paste into Overleaf.

Visual style follows `cbf_results_plotter.py`:
  - True LaTeX serif typography (falls back gracefully with `--no-usetex` or if
    `pdflatex`/`latex` is missing).
  - Consistent method color palette: Proposed `#1f77b4`, SSM-CBF `#d62728`,
    SSM-MeasVel `#0b8909`, SSM-Fixed `#7f7f7f`, Pred-CBF (beta=0) `#9467bd`,
    Pred-CBF (Static Delta) `#8c564b`.
  - Distance plots show `d^0_true`, `d_min`, flat `C_0`, dynamic shaded band
    `C_0 + beta * sigma_eff(tau*)`, collision `0.0 m`, and shaded regions for
    CBF Active, QP Infeasible / Braking, and Tube Recovery.

Usage:
    python -m cbf_python.scripts.generate_paper_plots_and_tables \
        --results-dir results \
        --blind-human-csv cbf_python/skeleton_vectors/blind_human_20261223_161954.csv \
        --config config/hri_validation_program.yaml \
        --output-dir images
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import glob
import math
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import butter, filtfilt
import yaml

from cbf_python.controllers.base_optimal_controller import ControllerConfig
from cbf_python.utils.config_loader import (
    load_yaml,
    populate_controller_config,
    populate_controller_from_params_config,
    resolve_path,
)


# ==============================================================================
# Visual Style & Palette (aligned with cbf_results_plotter.py)
# ==============================================================================

TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11.5

SECTION_DIRS: Dict[str, str] = {
    "V-A": "Section_V-A",
    "V-B": "Section_V-B",
    "V-C": "Section_V-C",
    "V-D": "Section_V-D",
    "V-E": "Section_V-E",
    "V-F": "Section_V-F",
}

METHOD_ORDER: List[str] = [
    "proposed",
    "ssm_cbf",
    "ssm_meas_vel",
    "ssm_fixed",
    "pred_no_unc",
    "pred_static_unc",
    "nominal",
]

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "proposed": {
        "label": "Proposed",
        "latex": r"\textbf{Proposed}",
        "color": "#1f77b4",
        "linestyle": "-",
        "marker": "o",
    },
    "ssm_cbf": {
        "label": "SSM-CBF",
        "latex": r"SSM-CBF",
        "color": "#d62728",
        "linestyle": "-",
        "marker": "s",
    },
    "ssm_meas_vel": {
        "label": "SSM-MeasVel",
        "latex": r"SSM-MeasVel",
        "color": "#0b8909",
        "linestyle": "-",
        "marker": "^",
    },
    "ssm_fixed": {
        "label": "SSM-Fixed",
        "latex": r"SSM-Fixed",
        "color": "#7f7f7f",
        "linestyle": "--",
        "marker": "D",
    },
    "pred_no_unc": {
        "label": r"Pred-CBF ($\beta=0$)",
        "latex": r"Pred-CBF ($\beta=0$)",
        "color": "#9467bd",
        "linestyle": "-.",
        "marker": "v",
    },
    "pred_static_unc": {
        "label": r"Pred-CBF (Static $\Delta$)",
        "latex": r"Pred-CBF (Static $\Delta$)",
        "color": "#8c564b",
        "linestyle": ":",
        "marker": "P",
    },
    "nominal": {
        "label": "Nominal",
        "latex": r"Nominal",
        "color": "#111827",
        "linestyle": ":",
        "marker": "x",
    },
}

# Distance / zone styling matching cbf_results_plotter.py
COLOR_D_TRUE = "#4c1d95"      # solid dark purple
COLOR_D_MIN = "#1f77b4"       # predictive d_min
COLOR_C0 = "#004868"          # static C_0 dashed line
COLOR_C_DYN = "#00B3FF"       # dynamic C_0 + beta * sigma_eff(tau*)
COLOR_ZONE_ACTIVE = "#facc15" # yellow: CBF active (feasible)
COLOR_ZONE_INFEAS = "#ef4444" # red: QP infeasible / braking
COLOR_ZONE_RECOV = "#ff7b00"  # orange: monotonic tube recovery

TAU_BRANCH_LABELS: Dict[int, Tuple[str, str]] = {
    0: (r"$\Delta t$", "#64748b"),
    1: (r"$\tau_1$", "#eab308"),
    2: (r"$T_r$", "#0ea5e9"),
    3: (r"$\tau_2$", "#a855f7"),
    4: (r"$T_f$", "#ef4444"),
}

SCENARIO_CLASSES = ["disjoint", "crossing", "opposing", "shared"]
SENTINEL_DIST = 1e6


def configure_matplotlib(use_tex: bool = True) -> bool:
    """Configure IEEE serif typography; returns True if LaTeX rendering is active."""
    tex_ok = bool(use_tex and shutil.which("latex") is not None and shutil.which("dvipng") is not None)
    matplotlib.rcParams["text.usetex"] = tex_ok
    matplotlib.rcParams["font.family"] = "serif"
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.titlesize"] = TITLE_SIZE
    matplotlib.rcParams["axes.labelsize"] = LABEL_SIZE
    matplotlib.rcParams["xtick.labelsize"] = TICK_SIZE
    matplotlib.rcParams["ytick.labelsize"] = TICK_SIZE
    matplotlib.rcParams["legend.fontsize"] = LEGEND_SIZE
    if tex_ok:
        matplotlib.rcParams["text.latex.preamble"] = r"""
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{bm}
"""
    return tex_ok


def _fmt_bold(text: str, use_tex: bool) -> str:
    return rf"\textbf{{{text}}}" if use_tex else text


def _save_pdf(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


# ==============================================================================
# Run Discovery, Loading & Metric Computation
# ==============================================================================

@dataclass
class RunData:
    folder: Path
    metadata: Dict[str, Any]
    experiment: str
    method_key: str
    is_live: bool
    cbf: Optional[pd.DataFrame] = None
    status: Optional[pd.DataFrame] = None
    episodes: Optional[pd.DataFrame] = None
    events: Optional[pd.DataFrame] = None
    cmd_joints: Optional[pd.DataFrame] = None
    joint_states: Optional[pd.DataFrame] = None
    ref_traj: Optional[pd.DataFrame] = None
    human: Optional[pd.DataFrame] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def _find_csv(folder: Path, prefix: str) -> Optional[pd.DataFrame]:
    matches = sorted(glob.glob(str(folder / f"{prefix}*.csv")))
    if not matches:
        return None
    try:
        df = pd.read_csv(matches[0])
        return df
    except Exception:
        return None


def classify_method(meta: Dict[str, Any]) -> str:
    """Map run_metadata.yaml fields to a canonical paper method key."""
    ctrl = str(meta.get("controller", "")).strip().lower()
    cbf_mode = str(meta.get("cbf_mode", "predictive")).strip().lower()
    unc_mode = str(meta.get("cbf_uncertainty_mode", "dynamic")).strip().lower()
    ssm_meas = bool(meta.get("ssm_use_measured_velocity", False))

    if ctrl == "nominal":
        return "nominal"
    if ctrl == "ssm_meas_vel" or (ctrl == "ssm" and ssm_meas):
        return "ssm_meas_vel"
    if ctrl == "ssm":
        return "ssm_fixed"
    if ctrl == "ssm_cbf" or cbf_mode == "ssm_cbf":
        return "ssm_cbf"
    if ctrl == "ssm_cbf_fixed" or cbf_mode == "ssm_cbf_fixed":
        return "ssm_fixed"
    if ctrl == "optimal":
        if unc_mode == "none":
            return "pred_no_unc"
        if unc_mode == "static":
            return "pred_static_unc"
        return "proposed"
    return ctrl or "unknown"


def _compute_accel_norm(df_j: Optional[pd.DataFrame], prefix: str) -> np.ndarray:
    """Return L2 norm of the 6-joint acceleration vector from commanded_joints or joint_states."""
    if df_j is None or df_j.empty:
        return np.zeros(0, dtype=float)
    cols = [f"{prefix}_{i}_acceleration" for i in range(6)]
    if not all(c in df_j.columns for c in cols):
        return np.zeros(0, dtype=float)
    arr = df_j[cols].to_numpy(dtype=float)
    valid = np.all(np.isfinite(arr), axis=1)
    return np.linalg.norm(arr[valid], axis=1) if np.any(valid) else np.zeros(0, dtype=float)


def _compute_norm_jerk(df_j: Optional[pd.DataFrame], prefix: str) -> float:
    """Compute dimensionless mean normalized joint jerk RMS across joints."""
    if df_j is None or len(df_j) < 3 or "time" not in df_j.columns:
        return math.nan
    cols = [f"{prefix}_{i}_acceleration" for i in range(6)]
    if not all(c in df_j.columns for c in cols):
        return math.nan
    t = df_j["time"].to_numpy(dtype=float)
    dt = np.diff(t)
    ok = dt > 1e-6
    if not np.any(ok):
        return math.nan
    acc = df_j[cols].to_numpy(dtype=float)
    j_norm = np.linalg.norm(np.diff(acc, axis=0)[ok] / dt[ok, None], axis=1)
    j_norm = j_norm[np.isfinite(j_norm)]
    return float(np.mean(j_norm)) if j_norm.size > 0 else math.nan


def compute_run_metrics(run: RunData, default_c0: float = 0.10) -> Dict[str, float]:
    """Extract standardized safety, productivity, smoothness, and real-time metrics."""
    m: Dict[str, float] = {}
    c0 = float(run.metadata.get("C_0", default_c0))

    if run.cbf is not None and not run.cbf.empty:
        df = run.cbf
        # Filter sentinel values (no human detected)
        if "d_true_min" in df.columns:
            d_true_raw = pd.to_numeric(df["d_true_min"], errors="coerce").to_numpy(dtype=float)
        else:
            d_true_raw = pd.to_numeric(df["d_min"], errors="coerce").to_numpy(dtype=float)
        d_valid = d_true_raw[np.isfinite(d_true_raw) & (np.abs(d_true_raw) < SENTINEL_DIST)]

        h_raw = pd.to_numeric(df["h_min"], errors="coerce").to_numpy(dtype=float)
        h_valid = h_raw[np.isfinite(h_raw) & (np.abs(h_raw) < SENTINEL_DIST)]

        m["min_d_true"] = float(np.min(d_valid)) if d_valid.size else math.nan
        m["pct_below_c0"] = float(100.0 * np.mean(d_valid < c0)) if d_valid.size else math.nan
        m["pct_collision"] = float(100.0 * np.mean(d_valid < 0.0)) if d_valid.size else math.nan
        m["n_collision_steps"] = float(np.sum(d_valid < 0.0)) if d_valid.size else 0.0
        m["min_h"] = float(np.min(h_valid)) if h_valid.size else math.nan
        m["mean_scaling"] = float(pd.to_numeric(df["scaling"], errors="coerce").mean()) if "scaling" in df.columns else math.nan

        # Count collision episodes (rising edges of d_true < 0)
        if d_valid.size > 1:
            coll_mask = d_valid < 0.0
            m["n_collision_events"] = float(np.sum(coll_mask[1:] & ~coll_mask[:-1]) + (1 if coll_mask[0] else 0))
        else:
            m["n_collision_events"] = 0.0

        if "cart_traj_error" in df.columns:
            ce = pd.to_numeric(df["cart_traj_error"], errors="coerce").dropna().to_numpy(dtype=float)
            m["cart_err_mean"] = float(np.mean(ce)) if ce.size else math.nan
            m["cart_err_p95"] = float(np.percentile(ce, 95)) if ce.size else math.nan
        else:
            je = pd.to_numeric(df["trajectory_error"], errors="coerce").dropna().to_numpy(dtype=float)
            m["cart_err_mean"] = float(np.mean(je)) if je.size else math.nan
            m["cart_err_p95"] = float(np.percentile(je, 95)) if je.size else math.nan

        if "max_tube_ratio" in df.columns:
            tr = pd.to_numeric(df["max_tube_ratio"], errors="coerce").dropna().to_numpy(dtype=float)
            m["max_tube_ratio"] = float(np.max(tr)) if tr.size else math.nan
        else:
            m["max_tube_ratio"] = math.nan

        if "cbf_active" in df.columns:
            ca = pd.to_numeric(df["cbf_active"], errors="coerce").dropna().to_numpy(dtype=float)
            m["cbf_active_pct"] = float(100.0 * np.mean(ca > 0.5)) if ca.size else math.nan
        else:
            m["cbf_active_pct"] = math.nan

        for col, key in (("qp_solve_ms", "qp"), ("loop_total_ms", "loop")):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size:
                    m[f"{key}_mean_ms"] = float(np.mean(vals))
                    m[f"{key}_p95_ms"] = float(np.percentile(vals, 95))
                    m[f"{key}_p99_ms"] = float(np.percentile(vals, 99))
                    m[f"{key}_max_ms"] = float(np.max(vals))
        if "deadline_missed" in df.columns:
            dm = pd.to_numeric(df["deadline_missed"], errors="coerce").dropna().to_numpy(dtype=float)
            m["deadline_miss_pct"] = float(100.0 * np.mean(dm > 0.5)) if dm.size else math.nan
        m["n_cycles"] = float(len(df))

    if run.status is not None and not run.status.empty and "status" in run.status.columns:
        st = pd.to_numeric(run.status["status"], errors="coerce").dropna().to_numpy(dtype=float)
        m["unfeasible_pct"] = float(100.0 * np.mean(st == 1.0)) if st.size else math.nan
        m["recovering_pct"] = float(100.0 * np.mean(st == 2.0)) if st.size else math.nan
    else:
        m["unfeasible_pct"] = math.nan
        m["recovering_pct"] = math.nan

    # Prefer commanded_joints for commanded actuator smoothness, fall back to joint_states
    anorm = _compute_accel_norm(run.cmd_joints, "cmd_joint")
    if anorm.size == 0:
        anorm = _compute_accel_norm(run.joint_states, "joint")
    m["acc_norm_rms"] = float(np.sqrt(np.mean(anorm ** 2))) if anorm.size else math.nan
    m["acc_norm_peak"] = float(np.max(anorm)) if anorm.size else math.nan
    m["mean_jerk_norm"] = _compute_norm_jerk(run.cmd_joints, "cmd_joint")

    if run.episodes is not None and not run.episodes.empty:
        ep = run.episodes
        completed = ep[ep["outcome"] == "COMPLETED"]
        m["n_episodes_total"] = float(len(ep))
        m["n_completed"] = float(len(completed))
        m["n_yield"] = float(np.sum(ep["outcome"] == "SHARED_GOAL_YIELD"))
        m["n_deadlock"] = float(np.sum(ep["outcome"] == "DEADLOCK"))
        if not completed.empty:
            m["time_ratio_mean"] = float(pd.to_numeric(completed["time_ratio"], errors="coerce").mean())
        else:
            m["time_ratio_mean"] = float(pd.to_numeric(ep["time_ratio"], errors="coerce").mean())
    else:
        m["n_episodes_total"] = 0.0
        m["n_completed"] = 0.0
        m["n_yield"] = 0.0
        m["n_deadlock"] = 0.0
        m["time_ratio_mean"] = math.nan

    return m


def discover_runs(results_dir: Path, default_c0: float = 0.10) -> List[RunData]:
    """Recursively discover run folders containing run_metadata.yaml."""
    if not results_dir.exists():
        return []
    runs: List[RunData] = []
    for meta_path in sorted(results_dir.rglob("run_metadata.yaml")):
        folder = meta_path.parent
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f) or {}
        except Exception as exc:
            print(f"[WARN] Failed reading {meta_path}: {exc}")
            continue
        exp = str(meta.get("experiment", "unknown"))
        method_key = classify_method(meta)
        is_live = bool(meta.get("use_bridge", False))

        rd = RunData(
            folder=folder,
            metadata=meta,
            experiment=exp,
            method_key=method_key,
            is_live=is_live,
            cbf=_find_csv(folder, "cbf_results"),
            status=_find_csv(folder, "ctrl_status"),
            episodes=_find_csv(folder, "episodes_summary"),
            events=_find_csv(folder, "events"),
            cmd_joints=_find_csv(folder, "commanded_joints"),
            joint_states=_find_csv(folder, "joint_states"),
            ref_traj=_find_csv(folder, "reference_trajectory"),
            human=_find_csv(folder, "human_positions"),
        )
        rd.metrics = compute_run_metrics(rd, default_c0=default_c0)
        runs.append(rd)
    return runs


# ==============================================================================
# Helper: Zone Shading & Aligned Time-Series Merge
# ==============================================================================

def _merge_cbf_status(run: RunData) -> pd.DataFrame:
    """Merge cbf_results and ctrl_status on time using nearest-neighbor alignment."""
    df = run.cbf.copy().sort_values("time")
    if run.status is not None and not run.status.empty and "status" in run.status.columns:
        df_st = run.status[["time", "status"]].copy().sort_values("time")
        df = pd.merge_asof(df, df_st, on="time", direction="nearest")
    else:
        df["status"] = 0.0
    if "cbf_active" not in df.columns:
        df["cbf_active"] = 0.0
    return df


def _draw_spans(ax: plt.Axes, t: np.ndarray, mask: np.ndarray, color: str, alpha: float, label: str) -> None:
    """Draw contiguous vertical shaded spans for a boolean mask without duplicate legend entries."""
    if t.size == 0 or not np.any(mask):
        return
    added = False
    in_seg = False
    start_x = 0.0
    for i in range(len(t)):
        if mask[i] and not in_seg:
            in_seg = True
            start_x = float(t[i])
        elif not mask[i] and in_seg:
            ax.axvspan(start_x, float(t[i]), color=color, alpha=alpha, lw=0, label=(label if not added else None))
            added = True
            in_seg = False
    if in_seg:
        ax.axvspan(start_x, float(t[-1]), color=color, alpha=alpha, lw=0, label=(label if not added else None))


def _shade_controller_zones(ax: plt.Axes, df: pd.DataFrame, t_min: float, t_max: float) -> None:
    """Shade CBF Active (yellow), Tube Recovery (orange), and QP Infeasible (red) zones."""
    sub = df[(df["time"] >= t_min) & (df["time"] <= t_max)]
    if sub.empty:
        return
    t = sub["time"].to_numpy(dtype=float)
    st = pd.to_numeric(sub["status"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ca = pd.to_numeric(sub["cbf_active"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    mask_infeas = st == 1.0
    mask_recov = st == 2.0
    mask_active = (ca > 0.5) & (st == 0.0)

    _draw_spans(ax, t, mask_active, COLOR_ZONE_ACTIVE, 0.25, "CBF Active")
    _draw_spans(ax, t, mask_recov, COLOR_ZONE_RECOV, 0.28, "Tube Recovery")
    _draw_spans(ax, t, mask_infeas, COLOR_ZONE_INFEAS, 0.30, "QP Infeasible (Braking)")


def _draw_redirection_markers(ax: plt.Axes, run: RunData, t_min: float, t_max: float) -> None:
    if run.events is None or run.events.empty or "event_type" not in run.events.columns:
        return
    ev = run.events[run.events["event_type"] == "REDIRECTION_TRIGGER"]
    first = True
    for tv in pd.to_numeric(ev["time"], errors="coerce").dropna().to_numpy(dtype=float):
        if t_min <= tv <= t_max:
            ax.axvline(
                tv,
                color="#111827",
                linestyle=":",
                linewidth=1.8,
                label=("Redirection Trigger" if first else None),
                zorder=8,
            )
            first = False


def _pick_zoom_window(run: RunData, df: pd.DataFrame, override: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    t_all = df["time"].to_numpy(dtype=float)
    t_lo, t_hi = float(t_all[0]), float(t_all[-1])
    if override is not None:
        return max(t_lo, override[0]), min(t_hi, override[1])
    # Prefer first infeasible event, else first redirection trigger, else minimum d_true_min
    center = None
    infeas = df[pd.to_numeric(df["status"], errors="coerce") == 1.0]
    if not infeas.empty:
        center = float(infeas["time"].iloc[0])
    elif run.events is not None and not run.events.empty and "event_type" in run.events.columns:
        redirs = run.events[run.events["event_type"] == "REDIRECTION_TRIGGER"]
        if not redirs.empty:
            center = float(pd.to_numeric(redirs["time"], errors="coerce").iloc[0])
    if center is None:
        d_col = "d_true_min" if "d_true_min" in df.columns else "d_min"
        vals = pd.to_numeric(df[d_col], errors="coerce").to_numpy(dtype=float)
        valid = np.where(np.isfinite(vals) & (np.abs(vals) < SENTINEL_DIST))[0]
        if valid.size:
            center = float(t_all[valid[int(np.argmin(vals[valid]))]])
        else:
            center = 0.5 * (t_lo + t_hi)
    half = min(1.5, 0.25 * max(t_hi - t_lo, 0.5))
    return max(t_lo, center - half), min(t_hi, center + half)


# ==============================================================================
# Uncertainty Calibration (from blind-human CSV)
# ==============================================================================

def compute_uncertainty_calibration(
    csv_path: Path,
    kp_idx: int,
    yaml_ctrl: Dict[str, Any],
    sigma_p_fixed: Optional[float] = 0.01,
) -> Optional[Dict[str, Any]]:
    """Compute Step 1 tracking residuals and Step 2 multi-horizon NNLS fit & coverage."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    k = f"keypoint{kp_idx:02d}"
    pos_cols = [f"{k}_x", f"{k}_y", f"{k}_z"]
    if not all(c in df.columns for c in pos_cols):
        return None

    # Deduplicate polled frames to unique sensor updates
    p_raw = df[pos_cols].to_numpy(dtype=float)
    changed = np.ones(len(df), dtype=bool)
    changed[1:] = np.any(np.abs(np.diff(p_raw, axis=0)) > 1e-12, axis=1) | ~np.all(np.isfinite(p_raw[1:]), axis=1)
    df_u = df[changed].reset_index(drop=True)
    if len(df_u) < 60:
        return None

    t = df_u["time"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt, 1e-6)

    pos = df_u[pos_cols].to_numpy(dtype=float)
    # Support both <base>_vel_<axis> and <base>_<axis>_vel
    vel_cols = [f"{k}_vel_{ax}" for ax in "xyz"]
    if not all(c in df_u.columns for c in vel_cols):
        vel_cols = [f"{k}_{ax}_vel" for ax in "xyz"]
    acc_cols = [f"{k}_acc_{ax}" for ax in "xyz"]
    if not all(c in df_u.columns for c in acc_cols):
        acc_cols = [f"{k}_{ax}_acc" for ax in "xyz"]

    has_vel = all(c in df_u.columns for c in vel_cols)
    has_acc = all(c in df_u.columns for c in acc_cols)
    vel = df_u[vel_cols].to_numpy(dtype=float) if has_vel else np.zeros_like(pos)
    acc = df_u[acc_cols].to_numpy(dtype=float) if has_acc else np.zeros_like(pos)

    fin = np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(vel), axis=1) & np.all(np.isfinite(acc), axis=1)
    dp = np.zeros(len(t))
    dp[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    clean = fin & (dp < 0.35)

    # Extract contiguous clean segments
    segs: List[Tuple[int, int]] = []
    start = None
    for i, flag in enumerate(clean):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= 45:
                segs.append((start, i))
            start = None
    if start is not None and len(clean) - start >= 45:
        segs.append((start, len(clean)))
    if not segs:
        return None

    fc = min(6.0, 0.4 * fs)
    b, a = butter(4, fc / (0.5 * fs), btype="low")
    target_taus = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    steps = sorted(set(max(1, int(round(tau / dt))) for tau in target_taus))
    taus = np.array([s * dt for s in steps])

    ep_list, ev_list, ea_list = [], [], []
    errs_by_step: Dict[int, List[np.ndarray]] = {s: [] for s in steps}

    for s_i, e_i in segs:
        ps, vs, acs, ts = pos[s_i:e_i], vel[s_i:e_i], acc[s_i:e_i], t[s_i:e_i]
        p_gt = filtfilt(b, a, ps, axis=0)
        v_gt = np.gradient(p_gt, ts, axis=0)
        a_gt = np.gradient(v_gt, ts, axis=0)
        sl = slice(10, -10)
        ep_list.append(ps[sl] - p_gt[sl])
        ev_list.append(vs[sl] - v_gt[sl])
        ea_list.append(acs[sl] - a_gt[sl])

        for stp in steps:
            if (e_i - s_i) <= 20 + stp:
                continue
            i0 = 10
            i1 = (e_i - s_i) - 10 - stp
            dt_v = (ts[i0 + stp : i1 + stp] - ts[i0:i1])[:, None]
            p_pred = ps[i0:i1] + vs[i0:i1] * dt_v + 0.5 * acs[i0:i1] * (dt_v ** 2)
            errs_by_step[stp].append(p_gt[i0 + stp : i1 + stp] - p_pred)

    ep_all, ev_all, ea_all = np.vstack(ep_list), np.vstack(ev_list), np.vstack(ea_list)
    beta = float(yaml_ctrl.get("beta", 2.326))
    t_f_bar = float(yaml_ctrl.get("T_f_bar", 0.30))
    yaml_sp = float(yaml_ctrl.get("sigma_p", 0.015))
    yaml_sv = float(yaml_ctrl.get("sigma_v", 0.045))
    yaml_sa = float(yaml_ctrl.get("sigma_a", 0.20))

    emp_std, emp_p99_1s, emp_p99_abs, emp_var = [], [], [], []
    valid_taus = []
    cov_yaml, errs_flat = [], []
    for stp, tau in zip(steps, taus):
        if not errs_by_step[stp]:
            continue
        E = np.vstack(errs_by_step[stp]).reshape(-1)
        valid_taus.append(tau)
        emp_std.append(float(np.std(E)))
        emp_var.append(float(np.var(E)))
        emp_p99_1s.append(float(np.percentile(E, 99.0)))
        emp_p99_abs.append(float(np.percentile(np.abs(E), 99.0)))
        errs_flat.append(E)
        m_y = beta * math.sqrt(yaml_sp ** 2 + (tau * yaml_sv) ** 2 + 0.25 * (tau ** 4) * (yaml_sa ** 2))
        cov_yaml.append(float(100.0 * np.mean(E <= m_y)))

    taus_arr = np.asarray(valid_taus, dtype=float)
    if sigma_p_fixed is not None:
        sp_fit = float(sigma_p_fixed)
        X2 = np.column_stack([taus_arr ** 2, 0.25 * (taus_arr ** 4)])
        y_rem = np.maximum(0.0, (np.asarray(emp_p99_1s) / beta) ** 2 - sp_fit ** 2)
        w2, _ = nnls(X2, y_rem)
        sv_fit, sa_fit = float(np.sqrt(w2[0])), float(np.sqrt(w2[1]))
    else:
        X = np.column_stack([np.ones_like(taus_arr), taus_arr ** 2, 0.25 * (taus_arr ** 4)])
        w_q99, _ = nnls(X, (np.asarray(emp_p99_1s) / beta) ** 2)
        sp_fit, sv_fit, sa_fit = [float(np.sqrt(v)) for v in w_q99]

    cov_fit = []
    margin_fit = []
    for tau, E in zip(taus_arr, errs_flat):
        m_f = beta * math.sqrt(sp_fit ** 2 + (tau * sv_fit) ** 2 + 0.25 * (tau ** 4) * (sa_fit ** 2))
        margin_fit.append(m_f)
        cov_fit.append(float(100.0 * np.mean(E <= m_f)))

    return {
        "csv_name": csv_path.name,
        "kp_idx": kp_idx,
        "n_unique_frames": int(len(df_u)),
        "fs_hz": fs,
        "beta": beta,
        "T_f_bar": t_f_bar,
        "step1_sigma_p": float(np.std(ep_all)),
        "step1_sigma_v": float(np.std(ev_all)),
        "step1_sigma_a": float(np.std(ea_all)),
        "yaml_params": (yaml_sp, yaml_sv, yaml_sa),
        "fit_params": (sp_fit, sv_fit, sa_fit),
        "sigma_p_fixed": (None if sigma_p_fixed is None else float(sigma_p_fixed)),
        "taus": taus_arr,
        "emp_std": np.asarray(emp_std),
        "emp_p99_1s": np.asarray(emp_p99_1s),
        "emp_p99_abs": np.asarray(emp_p99_abs),
        "margin_fit": np.asarray(margin_fit),
        "cov_fit": np.asarray(cov_fit),
        "cov_yaml": np.asarray(cov_yaml),
        "static_margin_fit": float(
            beta * math.sqrt(sp_fit ** 2 + (t_f_bar * sv_fit) ** 2 + 0.25 * (t_f_bar ** 4) * (sa_fit ** 2))
        ),
    }


# ==============================================================================
# Standalone Plot Generators (Strictly 1 Plot per PDF — NO Subplots!)
# ==============================================================================

def plot_calibration_figures(calib: Dict[str, Any], fig_dir: Path, use_tex: bool) -> None:
    taus = calib["taus"]
    beta = calib["beta"]
    sp, sv, sa = calib["fit_params"]
    tau_dense = np.linspace(0.0, max(float(taus[-1]), calib["T_f_bar"]), 200)
    margin_dense = beta * np.sqrt(sp ** 2 + (tau_dense * sv) ** 2 + 0.25 * (tau_dense ** 4) * (sa ** 2))
    static_m = calib["static_margin_fit"]

    # 1. Prediction error vs horizon
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(taus, calib["emp_std"], "o-", color="#64748b", lw=2.0, markersize=6, label="Empirical 1D Std")
    ax.plot(taus, calib["emp_p99_1s"], "s-", color="#d62728", lw=2.0, markersize=6, label="Empirical 99th pct. (1-sided)")
    ax.plot(tau_dense, margin_dense, "-", color="#1f77b4", lw=2.5, label=r"Calibrated $\beta\sigma_{\mathrm{eff}}(\tau)$")
    ax.axhline(static_m, color="#00B3FF", linestyle="--", lw=2.0, label=r"Static $\beta\sigma_{\mathrm{eff}}(\bar{T}_f)$")
    ax.set_xlabel(r"Prediction Horizon $\tau$ [s]")
    ax.set_ylabel("1D Position Error / Margin [m]")
    ax.set_title(_fmt_bold("Multi-Horizon Prediction Error and Calibrated Envelope", use_tex))
    ax.set_xlim(0.0, float(tau_dense[-1]) * 1.02)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, shadow=True)
    _save_pdf(fig, fig_dir / "fig_calib_prediction_error_vs_horizon.pdf")

    # 2. Empirical coverage vs horizon
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(taus, calib["cov_fit"], "o-", color="#1f77b4", lw=2.4, markersize=6.5, label=r"Calibrated $\beta\sigma_{\mathrm{eff}}(\tau)$")
    ax.plot(taus, calib["cov_yaml"], "s--", color="#d62728", lw=2.0, markersize=6, label="Uncalibrated Config Defaults")
    pct_sym = r"\%" if use_tex else "%"
    ax.axhline(99.0, color="black", linestyle=":", lw=1.8, label=rf"Target 99{pct_sym} Coverage ($\beta=2.326$)")
    ax.set_xlabel(r"Prediction Horizon $\tau$ [s]")
    pct_sym = r"\%" if use_tex else "%"
    ax.set_ylabel(rf"One-Sided Empirical Coverage [{pct_sym}]")
    ax.set_title(_fmt_bold("Empirical One-Sided Uncertainty Coverage", use_tex))
    ax.set_xlim(0.0, float(taus[-1]) * 1.05)
    y_min = max(0.0, min(float(np.min(calib["cov_yaml"])), float(np.min(calib["cov_fit"]))) - 5.0)
    ax.set_ylim(y_min, 101.5)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower left", frameon=True, shadow=True)
    _save_pdf(fig, fig_dir / "fig_calib_empirical_coverage.pdf")


def plot_exp1_figures(runs_exp1: List[RunData], fig_dir: Path, use_tex: bool, default_c0: float) -> None:
    if not runs_exp1:
        print("[SKIP] Exp 1 figures (no exp1_blind_replay runs found)")
        return

    by_method: Dict[str, RunData] = {}
    for r in runs_exp1:
        by_method[r.method_key] = r

    # 1. Approaching speed |v_r||| vs instantaneous surface distance d^0_true
    speed_methods = [m for m in ("proposed", "ssm_cbf", "ssm_meas_vel", "ssm_fixed") if m in by_method]
    if speed_methods:
        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        bins = np.linspace(0.0, 1.0, 21)
        centers = 0.5 * (bins[:-1] + bins[1:])
        for mk in speed_methods:
            df = by_method[mk].cbf
            if df is None or df.empty:
                continue
            d_col = "d_true_min" if "d_true_min" in df.columns else "d_min"
            d = pd.to_numeric(df[d_col], errors="coerce").to_numpy(dtype=float)
            vr = pd.to_numeric(df["v_r_min"], errors="coerce").to_numpy(dtype=float)
            # Approaching robot speed only (v_r_parallel < 0)
            mask = np.isfinite(d) & np.isfinite(vr) & (np.abs(d) < SENTINEL_DIST) & (vr < 0.0) & (d >= 0.0) & (d <= 1.0)
            if not np.any(mask):
                continue
            d_m, sp_m = d[mask], -vr[mask]
            med, q25, q75, cx = [], [], [], []
            for b0, b1, c in zip(bins[:-1], bins[1:], centers):
                sel = (d_m >= b0) & (d_m < b1)
                if np.sum(sel) >= 15:
                    cx.append(c)
                    med.append(float(np.median(sp_m[sel])))
                    q25.append(float(np.percentile(sp_m[sel], 25)))
                    q75.append(float(np.percentile(sp_m[sel], 75)))
            st = METHOD_STYLE[mk]
            if cx:
                ax.plot(cx, med, color=st["color"], linestyle=st["linestyle"], marker=st["marker"],
                        markersize=4.5, lw=2.2, label=st["label"])
                ax.fill_between(cx, q25, q75, color=st["color"], alpha=0.14)
        c0 = float(by_method[speed_methods[0]].metadata.get("C_0", default_c0))
        ax.axvline(c0, color=COLOR_C0, linestyle="--", lw=1.8, label=r"$C_0$")
        ax.set_xlabel(r"Instantaneous Surface Distance $d^0_{\mathrm{true}}$ [m]")
        ax.set_ylabel(r"Robot Approaching Speed $|v_{r\parallel}|$ [m/s]")
        ax.set_title(_fmt_bold("Approaching Speed vs. Separation Distance (Exp. 1)", use_tex))
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left", frameon=True, shadow=True)
        _save_pdf(fig, fig_dir / "fig_exp1_speed_vs_distance.pdf")

    # 2. Ablation & baseline throughput vs min clearance trade-off
    trade_methods = [m for m in METHOD_ORDER if m in by_method and m != "nominal"]
    if trade_methods:
        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        for mk in trade_methods:
            mt = by_method[mk].metrics
            x = mt.get("min_d_true", math.nan)
            y = mt.get("mean_scaling", math.nan)
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            st = METHOD_STYLE[mk]
            ax.scatter(x, y, s=130, color=st["color"], marker=st["marker"], edgecolor="black", linewidth=0.9, zorder=5, label=st["label"])
        c0 = float(by_method[trade_methods[0]].metadata.get("C_0", default_c0))
        ax.axvline(c0, color=COLOR_C0, linestyle="--", lw=2.0, label=r"Safety Threshold $C_0$")
        ax.axvline(0.0, color="black", linestyle="-", lw=1.8, label="Collision (0.0 m)")
        ax.set_xlabel(r"Minimum Surface Clearance $\min d^0_{\mathrm{true}}$ [m]")
        ax.set_ylabel(r"Mean Path-Scaling Factor $\bar{\dot{\xi}}$")
        ax.set_title(_fmt_bold("Safety–Productivity Trade-Off Across Methods (Exp. 1)", use_tex))
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="best", frameon=True, shadow=True)
        _save_pdf(fig, fig_dir / "fig_exp1_ablation_throughput_vs_clearance.pdf")


def _plot_exp2d_distance(run: RunData, df: pd.DataFrame, fig_dir: Path, use_tex: bool,
                         t_lo: float, t_hi: float, filename: str, default_c0: float) -> None:
    sub = df[(df["time"] >= t_lo) & (df["time"] <= t_hi)]
    if sub.empty:
        return
    t = sub["time"].to_numpy(dtype=float)
    c0 = float(run.metadata.get("C_0", default_c0))
    d_true = pd.to_numeric(sub["d_true_min"] if "d_true_min" in sub.columns else sub["d_min"], errors="coerce").to_numpy(dtype=float)
    h_min = pd.to_numeric(sub["h_min"], errors="coerce").to_numpy(dtype=float)
    d_min = h_min + c0
    margin = pd.to_numeric(sub["robust_margin"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "robust_margin" in sub.columns else np.zeros_like(t)
    c_dyn = c0 + margin

    d_true_plot = np.where(np.abs(d_true) < SENTINEL_DIST, d_true, np.nan)
    d_min_plot = np.where(np.abs(d_min) < SENTINEL_DIST, d_min, np.nan)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    _shade_controller_zones(ax, df, t_lo, t_hi)
    ax.fill_between(t, c0, c_dyn, color=COLOR_C_DYN, alpha=0.20, label=r"Uncertainty Band $\beta\sigma_{\mathrm{eff}}(\tau^*)$")
    ax.plot(t, c_dyn, color=COLOR_C_DYN, linestyle="--", lw=1.8, label=r"$C_0 + \beta\sigma_{\mathrm{eff}}(\tau^*)$")
    ax.axhline(c0, color=COLOR_C0, linestyle="--", lw=2.0, label=rf"$C_0 = {c0:.2f}$ m")
    ax.axhline(0.0, color="black", linestyle="-", lw=2.0, label="Collision (0.0 m)")
    ax.plot(t, d_true_plot, color=COLOR_D_TRUE, lw=2.2, label=r"Instantaneous $d^0_{\mathrm{true}}$")
    ax.plot(t, d_min_plot, color=COLOR_D_MIN, lw=1.9, linestyle="-.", label=r"Predicted $d_{\min}$")
    _draw_redirection_markers(ax, run, t_lo, t_hi)

    ax.set_xlim(t_lo, t_hi)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Distance [m]")
    ax.set_title(_fmt_bold("Human–Robot Separation Distance and Dynamic Margin", use_tex))
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, shadow=True, ncol=2, fontsize=10)
    _save_pdf(fig, fig_dir / filename)


def _plot_exp2d_kinematics_tau(run: RunData, df: pd.DataFrame, fig_dir: Path, use_tex: bool,
                               t_lo: float, t_hi: float, filename: str) -> None:
    sub = df[(df["time"] >= t_lo) & (df["time"] <= t_hi)]
    if sub.empty:
        return
    t = sub["time"].to_numpy(dtype=float)
    vr = pd.to_numeric(sub["v_r_min"], errors="coerce").to_numpy(dtype=float)
    vh = pd.to_numeric(sub["v_h_min"], errors="coerce").to_numpy(dtype=float)

    fig, ax1 = plt.subplots(figsize=(8.0, 5.0))
    _shade_controller_zones(ax1, df, t_lo, t_hi)
    ax1.plot(t, vr, color="#0b8909", lw=2.2, label=r"$v_{r\parallel}$")
    ax1.plot(t, vh, color="#d62728", lw=1.9, linestyle="--", label=r"$v_{h\parallel}$")
    ax1.axhline(0.0, color="black", lw=1.2, alpha=0.7)
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Projected Velocity [m/s]", color="#0b8909")
    ax1.tick_params(axis="y", labelcolor="#0b8909")
    ax1.set_xlim(t_lo, t_hi)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    if "tau_star" in sub.columns and "tau_branch_id" in sub.columns:
        tau = pd.to_numeric(sub["tau_star"], errors="coerce").to_numpy(dtype=float)
        bid = pd.to_numeric(sub["tau_branch_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)
        for b_id, (b_lbl, b_col) in TAU_BRANCH_LABELS.items():
            mask = bid == b_id
            if np.any(mask):
                ax2.scatter(t[mask], tau[mask], s=10, color=b_col, alpha=0.85, label=rf"$\tau^*$ ({b_lbl})")
    ax2.set_ylabel(r"Active Minimizer $\tau^*$ [s]", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    _draw_redirection_markers(ax1, run, t_lo, t_hi)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, shadow=True, ncol=2, fontsize=9.5)
    ax1.set_title(_fmt_bold(r"Critical-Pair Velocities and Active Minimizer $\tau^*$", use_tex))
    _save_pdf(fig, fig_dir / filename)


def _plot_exp2d_scaling_tube(run: RunData, df: pd.DataFrame, fig_dir: Path, use_tex: bool,
                             t_lo: float, t_hi: float, filename: str) -> None:
    sub = df[(df["time"] >= t_lo) & (df["time"] <= t_hi)]
    if sub.empty:
        return
    t = sub["time"].to_numpy(dtype=float)
    sc = pd.to_numeric(sub["scaling"], errors="coerce").to_numpy(dtype=float)

    fig, ax1 = plt.subplots(figsize=(8.0, 4.8))
    _shade_controller_zones(ax1, df, t_lo, t_hi)
    ax1.plot(t, sc, color="#1f77b4", lw=2.3, label=r"Path Scaling $\dot{\xi}$")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel(r"Path Scaling $\dot{\xi}$", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_xlim(t_lo, t_hi)
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    if "max_tube_ratio" in sub.columns:
        tr = pd.to_numeric(sub["max_tube_ratio"], errors="coerce").to_numpy(dtype=float)
        ax2.plot(t, tr, color="#d62728", lw=1.9, linestyle="-.", label=r"Max Tube Ratio $|e_i|/\delta_{\mathrm{nom},i}$")
        ax2.axhline(1.0, color="#d62728", lw=1.4, linestyle=":", label="Tube Limit (1.0)")
        ax2.set_ylim(0.0, max(1.2, float(np.nanmax(tr)) * 1.12 if np.any(np.isfinite(tr)) else 1.2))
    ax2.set_ylabel("Normalized Tube Utilization", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    _draw_redirection_markers(ax1, run, t_lo, t_hi)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, shadow=True, ncol=2, fontsize=9.5)
    ax1.set_title(_fmt_bold("Path Scaling and Joint-Space Tube Utilization", use_tex))
    _save_pdf(fig, fig_dir / filename)


def _plot_actuator_effort_comparison(runs_by_method: Dict[str, RunData], fig_dir: Path,
                                     use_tex: bool, filename: str, title: str) -> None:
    avail = [m for m in ("proposed", "ssm_cbf", "ssm_meas_vel", "ssm_fixed") if m in runs_by_method]
    if not avail:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    plotted = False
    for mk in avail:
        r = runs_by_method[mk]
        src, pref = (r.cmd_joints, "cmd_joint") if (r.cmd_joints is not None and not r.cmd_joints.empty) else (r.joint_states, "joint")
        if src is None or src.empty or "time" not in src.columns:
            continue
        cols = [f"{pref}_{i}_acceleration" for i in range(6)]
        if not all(c in src.columns for c in cols):
            continue
        t = src["time"].to_numpy(dtype=float)
        t = t - float(t[0])
        anorm = np.linalg.norm(src[cols].to_numpy(dtype=float), axis=1)
        st = METHOD_STYLE[mk]
        ax.plot(t, anorm, color=st["color"], linestyle=st["linestyle"], alpha=0.82 if mk != "proposed" else 0.95,
                lw=2.0 if mk == "proposed" else 1.3, label=st["label"])
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Time [s]")
    q_sym = r"\bm{q}" if use_tex else r"\mathbf{q}"
    ax.set_ylabel(rf"Joint Acceleration Norm $\|\ddot{{{q_sym}}}\|_2$ [rad/s$^2$]")
    ax.set_title(_fmt_bold(title, use_tex))
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, shadow=True)
    _save_pdf(fig, fig_dir / filename)


def plot_exp2_figures(runs: List[RunData], stations: Dict[str, Any], fig_dir: Path,
                      use_tex: bool, zoom_override: Optional[Tuple[float, float]], default_c0: float) -> None:
    # Prefer live runs; fall back to offline dry-runs only if no live runs exist
    def _pick(exp_name: str) -> Dict[str, RunData]:
        cands = [r for r in runs if r.experiment == exp_name]
        live = [r for r in cands if r.is_live]
        pool = live if live else cands
        out: Dict[str, RunData] = {}
        for r in pool:
            out[r.method_key] = r
        return out

    # --- Exp 2D (Signature deep-dive) ---
    d2 = _pick("exp2d_redirection")
    if "proposed" in d2 and d2["proposed"].cbf is not None and not d2["proposed"].cbf.empty:
        r2d = d2["proposed"]
        df = _merge_cbf_status(r2d)
        t_lo, t_hi = float(df["time"].min()), float(df["time"].max())
        z_lo, z_hi = _pick_zoom_window(r2d, df, zoom_override)
        _plot_exp2d_distance(r2d, df, fig_dir, use_tex, t_lo, t_hi, "fig_exp2d_distance_and_margin.pdf", default_c0)
        _plot_exp2d_distance(r2d, df, fig_dir, use_tex, z_lo, z_hi, "fig_exp2d_distance_and_margin_zoom.pdf", default_c0)
        _plot_exp2d_kinematics_tau(r2d, df, fig_dir, use_tex, t_lo, t_hi, "fig_exp2d_kinematics_and_tau.pdf")
        _plot_exp2d_kinematics_tau(r2d, df, fig_dir, use_tex, z_lo, z_hi, "fig_exp2d_kinematics_and_tau_zoom.pdf")
        _plot_exp2d_scaling_tube(r2d, df, fig_dir, use_tex, t_lo, t_hi, "fig_exp2d_control_scaling_tube.pdf")
        _plot_exp2d_scaling_tube(r2d, df, fig_dir, use_tex, z_lo, z_hi, "fig_exp2d_control_scaling_tube_zoom.pdf")
        _plot_actuator_effort_comparison(d2, fig_dir, use_tex, "fig_exp2d_actuator_effort.pdf",
                                         "Actuator Effort Comparison (Exp. 2D Redirection)")
    else:
        print("[SKIP] Exp 2D deep-dive figures (no proposed exp2d_redirection run found)")

    # --- Exp 2B (XY trajectories per controller + actuator effort) ---
    b2 = _pick("exp2b_crossing")
    if b2:
        for mk, r in b2.items():
            if r.cbf is None or r.cbf.empty:
                continue
            fig, ax = plt.subplots(figsize=(6.8, 6.2))
            st = METHOD_STYLE.get(mk, METHOD_STYLE["proposed"])
            if r.human is not None and "human_keypoint_7_x" in r.human.columns and "human_keypoint_7_y" in r.human.columns:
                hx = pd.to_numeric(r.human["human_keypoint_7_x"], errors="coerce")
                hy = pd.to_numeric(r.human["human_keypoint_7_y"], errors="coerce")
                ax.plot(hx, hy, color="gray", alpha=0.45, lw=1.2, label="Human Left Wrist")
            ax.plot(r.cbf["pos_ee_x"], r.cbf["pos_ee_y"], color=st["color"], lw=2.2, label="End-Effector Path")
            for sname, scfg in sorted(stations.items()):
                xyz = scfg["xyz"]
                ax.scatter(xyz[0], xyz[1], s=75, color="#111827", zorder=6)
                ax.text(xyz[0] + 0.015, xyz[1], sname, fontsize=10, fontweight="bold", va="center")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title(_fmt_bold(f"XY End-Effector Trajectory — {st['label']} (Exp. 2B)", use_tex))
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(loc="best", frameon=True, shadow=True)
            _save_pdf(fig, fig_dir / f"fig_exp2b_xy_trajectory_{mk}.pdf")
        _plot_actuator_effort_comparison(b2, fig_dir, use_tex, "fig_exp2b_actuator_effort.pdf",
                                         "Actuator Effort Comparison (Exp. 2B Crossing)")
    else:
        print("[SKIP] Exp 2B figures (no exp2b_crossing runs found)")

    # --- Exp 2C (Shared-target hold separation) ---
    c2 = _pick("exp2c_intrusion")
    if "proposed" in c2 and c2["proposed"].cbf is not None and not c2["proposed"].cbf.empty:
        r2c = c2["proposed"]
        df_c = _merge_cbf_status(r2c)
        _plot_exp2d_distance(r2c, df_c, fig_dir, use_tex, float(df_c["time"].min()), float(df_c["time"].max()),
                             "fig_exp2c_shared_target_distance.pdf", default_c0)
    else:
        print("[SKIP] Exp 2C figure (no proposed exp2c_intrusion run found)")


def _grouped_boxplot(
    data_by_class_method: Dict[str, Dict[str, np.ndarray]],
    methods: List[str],
    ylabel: str,
    title: str,
    out_path: Path,
    use_tex: bool,
    ref_line: Optional[Tuple[float, str, str]] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    n_m = len(methods)
    width = 0.72 / max(n_m, 1)
    x_base = np.arange(len(SCENARIO_CLASSES), dtype=float)
    legend_handles = []

    for j, mk in enumerate(methods):
        st = METHOD_STYLE[mk]
        offsets = x_base + (j - 0.5 * (n_m - 1)) * width
        vals_list = []
        pos_list = []
        for i, cls in enumerate(SCENARIO_CLASSES):
            arr = data_by_class_method.get(cls, {}).get(mk, np.zeros(0))
            if arr.size > 0:
                vals_list.append(arr)
                pos_list.append(offsets[i])
        if not vals_list:
            continue
        bp = ax.boxplot(
            vals_list,
            positions=pos_list,
            widths=width * 0.88,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            showfliers=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(st["color"])
            patch.set_alpha(0.65)
            patch.set_edgecolor("black")
        plt.setp(bp["whiskers"], color="black", alpha=0.8)
        plt.setp(bp["caps"], color="black", alpha=0.8)
        plt.setp(bp["medians"], color="black", linewidth=1.5)
        plt.setp(bp["means"], color="purple", linestyle="--", linewidth=2.0)
        legend_handles.append(mpatches.Patch(color=st["color"], alpha=0.65, label=st["label"]))

    legend_handles.append(plt.Line2D([0], [0], color="purple", linestyle="--", lw=2.0, label="Mean"))
    legend_handles.append(plt.Line2D([0], [0], color="black", lw=1.5, label="Median"))
    if ref_line is not None:
        ry, rcol, rlbl = ref_line
        ax.axhline(ry, color=rcol, linestyle="--", lw=1.8)
        legend_handles.append(plt.Line2D([0], [0], color=rcol, linestyle="--", lw=1.8, label=rlbl))

    ax.set_xticks(x_base)
    ax.set_xticklabels([c.capitalize() for c in SCENARIO_CLASSES])
    ax.set_ylabel(ylabel)
    ax.set_title(_fmt_bold(title, use_tex))
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    ax.legend(handles=legend_handles, loc="best", frameon=True, shadow=True, ncol=2)
    _save_pdf(fig, out_path)


def _method_boxplot(
    data_by_method: Dict[str, np.ndarray],
    methods: List[str],
    ylabel: str,
    title: str,
    out_path: Path,
    use_tex: bool,
) -> None:
    vals, labels, colors, handles = [], [], [], []
    for mk in methods:
        arr = data_by_method.get(mk, np.zeros(0))
        if arr.size == 0:
            continue
        st = METHOD_STYLE[mk]
        vals.append(arr)
        labels.append(st["label"])
        colors.append(st["color"])
        handles.append(
            mpatches.Patch(
                color=st["color"],
                alpha=0.65,
                label=f"{st['label']}\nMean: {np.mean(arr):.4f} | Std: {np.std(arr):.4f}",
            )
        )
    if not vals:
        return
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    bp = ax.boxplot(vals, patch_artist=True, labels=labels, showmeans=True, meanline=True, widths=0.52, showfliers=False)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
        patch.set_edgecolor("black")
    plt.setp(bp["whiskers"], color="black", alpha=0.8)
    plt.setp(bp["caps"], color="black", alpha=0.8)
    plt.setp(bp["medians"], color="black", linewidth=1.5)
    plt.setp(bp["means"], color="purple", linestyle="--", linewidth=2.2)
    handles.append(plt.Line2D([0], [0], color="purple", linestyle="--", lw=2.0, label="Mean Value"))
    handles.append(plt.Line2D([0], [0], color="black", lw=1.5, label="Median Value"))
    ax.set_ylabel(ylabel)
    ax.set_title(_fmt_bold(title, use_tex))
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    ax.legend(handles=handles, loc="best", frameon=True, shadow=True, fontsize=10.5)
    _save_pdf(fig, out_path)


def plot_exp3_figures(runs: List[RunData], fig_dir: Path, use_tex: bool, default_c0: float) -> None:
    cands = [r for r in runs if r.experiment == "exp3_stratified_live"]
    live = [r for r in cands if r.is_live]
    pool = live if live else cands
    if not pool:
        print("[SKIP] Exp 3 figures (no exp3_stratified_live runs found)")
        return

    methods = [m for m in ("proposed", "ssm_cbf", "ssm_meas_vel", "ssm_fixed") if any(r.method_key == m for r in pool)]
    tr_data: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in SCENARIO_CLASSES}
    cl_data: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in SCENARIO_CLASSES}
    err_data: Dict[str, np.ndarray] = {}
    acc_data: Dict[str, np.ndarray] = {}

    for mk in methods:
        m_runs = [r for r in pool if r.method_key == mk]
        ep_dfs = [r.episodes for r in m_runs if r.episodes is not None and not r.episodes.empty]
        if ep_dfs:
            ep_all = pd.concat(ep_dfs, ignore_index=True)
            for cls in SCENARIO_CLASSES:
                sub = ep_all[ep_all["scenario_class"] == cls]
                if not sub.empty:
                    tr_vals = pd.to_numeric(sub["time_ratio"], errors="coerce").dropna().to_numpy(dtype=float)
                    tr_data[cls][mk] = tr_vals
                    d_col = "d_true_min_m" if "d_true_min_m" in sub.columns else "h_min_m"
                    dv = pd.to_numeric(sub[d_col], errors="coerce").dropna().to_numpy(dtype=float)
                    cl_data[cls][mk] = dv[np.abs(dv) < 900.0]

        errs = []
        accs = []
        for r in m_runs:
            if r.cbf is not None and not r.cbf.empty:
                col = "cart_traj_error" if "cart_traj_error" in r.cbf.columns else "trajectory_error"
                errs.append(pd.to_numeric(r.cbf[col], errors="coerce").dropna().to_numpy(dtype=float))
            an = _compute_accel_norm(r.cmd_joints, "cmd_joint")
            if an.size == 0:
                an = _compute_accel_norm(r.joint_states, "joint")
            if an.size:
                accs.append(an)
        if errs:
            err_data[mk] = np.concatenate(errs)
        if accs:
            acc_data[mk] = np.concatenate(accs)

    _grouped_boxplot(tr_data, methods, r"Episode Time Ratio $T_{\mathrm{actual}}/T_{\mathrm{nom}}$",
                     "Time Ratio by Scenario Class (Exp. 3)", fig_dir / "fig_exp3_time_ratio_by_class.pdf", use_tex)
    c0 = float(pool[0].metadata.get("C_0", default_c0))
    _grouped_boxplot(cl_data, methods, r"Minimum Surface Clearance $d^0_{\mathrm{true}}$ [m]",
                     "Minimum Clearance by Scenario Class (Exp. 3)", fig_dir / "fig_exp3_clearance_by_class.pdf",
                     use_tex, ref_line=(c0, COLOR_C0, rf"$C_0 = {c0:.2f}$ m"))
    _method_boxplot(err_data, methods, "Cartesian Tracking Error [m]",
                    "Trajectory Tracking Error Distribution (Exp. 3)", fig_dir / "fig_exp3_tracking_error_boxplot.pdf", use_tex)
    q_sym = r"\bm{q}" if use_tex else r"\mathbf{q}"
    _method_boxplot(acc_data, methods, rf"Joint Acceleration Norm $\|\ddot{{{q_sym}}}\|_2$ [rad/s$^2$]",
                    "Actuator Effort Distribution (Exp. 3)", fig_dir / "fig_exp3_actuator_effort_boxplot.pdf", use_tex)


def plot_realtime_cdf(runs: List[RunData], fig_dir: Path, use_tex: bool) -> None:
    live = [r for r in runs if r.is_live and r.cbf is not None and not r.cbf.empty]
    pool = live if live else [r for r in runs if r.cbf is not None and not r.cbf.empty]
    if not pool:
        print("[SKIP] Real-time CDF figure (no runs with timing telemetry found)")
        return

    qp_vals, loop_vals = [], []
    for r in pool:
        if "qp_solve_ms" in r.cbf.columns:
            qp_vals.append(pd.to_numeric(r.cbf["qp_solve_ms"], errors="coerce").dropna().to_numpy(dtype=float))
        if "loop_total_ms" in r.cbf.columns:
            loop_vals.append(pd.to_numeric(r.cbf["loop_total_ms"], errors="coerce").dropna().to_numpy(dtype=float))
    if not qp_vals and not loop_vals:
        print("[SKIP] Real-time CDF figure (timing columns absent)")
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    if qp_vals:
        q_all = np.sort(np.concatenate(qp_vals))
        ax.plot(q_all, np.linspace(0.0, 100.0, len(q_all)), color="#1f77b4", lw=2.3, label="QP Solve Time")
    if loop_vals:
        l_all = np.sort(np.concatenate(loop_vals))
        ax.plot(l_all, np.linspace(0.0, 100.0, len(l_all)), color="#d62728", lw=2.1, linestyle="--", label="Total Control Cycle")
    ax.axvline(2.0, color="black", linestyle=":", lw=2.0, label="500 Hz Deadline (2.0 ms)")
    ax.set_xlabel("Execution Time [ms]")
    pct_sym = r"\%" if use_tex else "%"
    ax.set_ylabel(rf"Cumulative Probability [{pct_sym}]")
    ax.set_title(_fmt_bold("Real-Time Control Loop Latency CDF (500 Hz)", use_tex))
    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 101.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, shadow=True)
    _save_pdf(fig, fig_dir / "fig_realtime_solve_time_cdf.pdf")


# ==============================================================================
# Overleaf-Ready LaTeX Tables Generator
# ==============================================================================

def _fnum(val: float, fmt: str = ".3f") -> str:
    return "--" if (val is None or not math.isfinite(val)) else format(val, fmt)


def _mean_std_str(vals: List[float], fmt: str = ".2f") -> str:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return "--"
    if len(clean) == 1:
        return format(clean[0], fmt)
    return rf"${np.mean(clean):{fmt}} \pm {np.std(clean):{fmt}}$"


def _fmt_latex_weight(val: float) -> str:
    """Format a scalar QP weight nicely for IEEE LaTeX tables."""
    if val is None or not math.isfinite(val):
        return "--"
    if val == 0.0:
        return "0"
    mag = abs(val)
    if 0.01 <= mag < 1000.0:
        return f"{val:.2f}" if mag >= 1.0 else f"{val:.3f}"
    exp = int(math.floor(math.log10(mag)))
    mant = val / (10.0 ** exp)
    return rf"${mant:.2f} \times 10^{{{exp}}}$"


def _fmt_joint_bounds(arr: np.ndarray, unit: str) -> str:
    """Compactly format 6-DOF symmetric joint bounds."""
    vals = np.asarray(arr, dtype=float).reshape(-1)
    if vals.size == 6 and np.allclose(vals[:3], vals[0], atol=1e-3) and np.allclose(vals[3:], vals[3], atol=1e-3):
        return rf"$\pm {vals[0]:.2f}$ (J1--3), $\pm {vals[3]:.2f}$ (J4--6)~{unit}"
    return rf"$\pm {float(np.min(vals)):.2f}$--${float(np.max(vals)):.2f}$~{unit}"


def write_overleaf_tables(
    section_dirs: Dict[str, Path],
    prog_cfg: Dict[str, Any],
    calib: Optional[Dict[str, Any]],
    runs: List[RunData],
) -> Dict[str, Path]:
    ctrl = prog_cfg.get("controller", {})
    cfg = ControllerConfig()
    populate_controller_config(cfg, ctrl)
    csv_meta: Optional[Dict[str, Any]] = None
    try:
        csv_meta = populate_controller_from_params_config(cfg, ctrl, verbose=False)
    except Exception:
        csv_meta = None

    c0 = float(cfg.C_0 if cfg.C_0 is not None else cfg.C)
    beta = float(cfg.beta)
    t_f_bar = float(cfg.T_f_bar)
    sp = float(cfg.sigma_p)
    sv = float(cfg.sigma_v)
    sa = float(cfg.sigma_a)
    static_m = float(cfg.static_robust_margin)
    c_ssm = float(cfg.effective_ssm_margin)
    d_miss_mm = float(cfg.missed_cycle_margin * 1000.0)
    c_rob = float(cfg.effective_C0)
    deadline_ms = float(cfg.effective_qp_deadline_s * 1000.0)
    n_capsules = max(len(cfg.robot_links) - 1, 1) if cfg.use_capsules else len(cfg.robot_links)
    delta_deg = float(
        csv_meta["delta_deg"]
        if (csv_meta and csv_meta.get("delta_deg") is not None)
        else ctrl.get("delta_deg", 6.0)
    )
    optuna_note = (
        f"% Active QP weights loaded from {Path(csv_meta['source_file']).name} "
        f"(rank={csv_meta.get('rank')}, trial={csv_meta.get('trial_number')})."
        if csv_meta
        else "% Active QP weights read directly from YAML controller section."
    )
    miss_str = (
        rf"{d_miss_mm:.1f}~mm / {c_rob:.3f}~m"
        if cfg.enable_deadline_fallback
        else rf"disabled / {c_rob:.3f}~m"
    )
    miss_bounds_str = (
        rf"{cfg.missed_cycle_v_r_bar:.1f}, {cfg.missed_cycle_v_h_bar:.1f}~m/s; "
        rf"{cfg.missed_cycle_a_r_bar:.1f}, {cfg.missed_cycle_a_h_bar:.1f}~m/s$^2$"
    )
    hz = 1.0 / cfg.Tc if cfg.Tc > 0.0 else 0.0

    def _write_table(sec_key: str, filename: str, table_label: str, body_lines: List[str]) -> Path:
        header = [
            f"% Auto-generated IEEE T-ASE {table_label} (requires \\usepackage{{booktabs}})",
            "% Copy-paste this table environment into Overleaf.",
            "",
        ]
        target = section_dirs[sec_key] / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
        print(f"[OK] Saved {target}")
        return target

    table_paths: Dict[str, Path] = {}

    # --- Table I: Parameters (Section V-A) ---
    t1_lines = [
        "% --- TABLE I: HARDWARE, SAFETY, UNCERTAINTY, AND QP CONTROLLER PARAMETERS ---",
        optuna_note,
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controller, Safety, Capsule, Uncertainty, Missed-Cycle Fallback, and Joint-Limit Parameters}",
        r"\label{tab:params}",
        r"\begin{tabular}{ll|ll}",
        r"\toprule",
        r"\multicolumn{2}{c|}{\textbf{Safety, Geometry \& Uncertainty}} & \multicolumn{2}{c}{\textbf{Task-Scaling QP \& Kinematic Limits}} \\",
        r"\midrule",
        rf"Control period $\Delta t$ & {cfg.Tc*1000:.1f}~ms ({hz:.0f}~Hz) & CBF decay gain $\gamma$ & {_fmt_latex_weight(cfg.gamma)} \\",
        rf"Reaction time $T_r$ & {cfg.Tr:.2f}~s & Position weight $\lambda_{{\mathrm{{pos}}}}$ & {_fmt_latex_weight(cfg.lambda_pos)} \\",
        rf"Braking decel. $a_s$ & {cfg.a_s:.2f}~m/s$^2$ & Velocity weight $\lambda_{{\mathrm{{vel}}}}$ & {_fmt_latex_weight(cfg.lambda_vel)} \\",
        rf"Static clearance $C$ & {c0:.2f}~m & Scaling weight $\lambda_{{\mathrm{{scaling}}}}$ & {_fmt_latex_weight(cfg.lambda_scaling)} \\",
        rf"Missed-cycle $\Delta d_{{\mathrm{{miss}}}}$ / $C^{{\mathrm{{rob}}}}$ & {miss_str} & Accel. weight $\lambda_{{\mathrm{{acc}}}}$ & {_fmt_latex_weight(cfg.lambda_acc)} \\",
        rf"Bounds $\bar{{v}}_r,\bar{{v}}_h$; $\bar{{a}}_r,\bar{{a}}_h$ & {miss_bounds_str} & Ref. path scaling $\dot{{\bar{{\xi}}}}$ & 1.0 \\",
        rf"Capsules $k$ / keypoints $m$ & {n_capsules} ($r_r={cfg.robot_capsule_radius:.3f}$\,m) / 18 ($r_h={cfg.human_capsule_radius:.3f}$\,m) & Max scaling accel. $\ddot{{\xi}}_{{\max}}$ & {cfg.DDtrajectory_time_max:.2f}~s$^{{-2}}$ \\",
        rf"Confidence $\beta$ / horizon $\bar{{T}}_f$ & {beta:.3f} (99\% 1-sided) / {t_f_bar:.2f}~s & Tube profile $\delta_{{\mathrm{{nom}}}}$ & $[1,1,2,2,4,4]\cdot {delta_deg:.1f}^\circ$ \\",
        rf"$\sigma_p / \sigma_v / \sigma_a$ & {sp:.3f}\,m / {sv:.3f}\,m/s / {sa:.2f}\,m/s$^2$ & Joint vel. limits $\dot{{q}}_{{\max}}$ & {_fmt_joint_bounds(cfg.Dq_max, 'rad/s')} \\",
        rf"Static $\beta\sigma_{{\mathrm{{eff}}}}(\bar{{T}}_f)$ / legacy $\hat{{v}}_h$ & {static_m:.3f}~m ($C_{{\mathrm{{ssm}}}}={c_ssm:.3f}$\,m) / {cfg.ssm_human_max_speed:.1f}~m/s & Joint accel. limits $\ddot{{q}}_{{\max}}$ & {_fmt_joint_bounds(cfg.DDq_max, 'rad/s$^2$')} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    table_paths["V-A"] = _write_table("V-A", "table_I_params.txt", "Table I (Section V-A)", t1_lines)

    # --- Table II: Uncertainty Calibration (Section V-B) ---
    calib_note = (
        f"% Calibrated on {calib['csv_name']} (kp {calib['kp_idx']}, "
        f"{'fixed sigma_p=' + format(calib['sigma_p_fixed'], '.3f') + ' m' if calib.get('sigma_p_fixed') is not None else 'free 3-param NNLS'})."
        if calib is not None
        else "% Calibrated row pending (--blind-human-csv not provided)."
    )
    t2_lines = [
        "% --- TABLE II: EMPIRICAL UNCERTAINTY CALIBRATION ---",
        calib_note,
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Empirical Calibration of $\Sigma_\psi$ and One-Sided Prediction Coverage ($\beta = " + f"{beta:.3f}" + r"$)}",
        r"\label{tab:calibration}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Parameter Set & $\sigma_p$ [m] & $\sigma_v$ [m/s] & $\sigma_a$ [m/s$^2$] & Cov.\ @0.15\,s [\%] & Cov.\ @0.30\,s [\%] \\",
        r"\midrule",
    ]
    if calib is not None:
        taus = calib["taus"]
        i_mid = int(np.argmin(np.abs(taus - 0.15)))
        i_end = int(np.argmin(np.abs(taus - 0.30)))
        ysp, ysv, ysa = calib["yaml_params"]
        fsp, fsv, fsa = calib["fit_params"]
        t2_lines.append(rf"Uncalibrated defaults & {ysp:.3f} & {ysv:.3f} & {ysa:.2f} & {calib['cov_yaml'][i_mid]:.1f} & {calib['cov_yaml'][i_end]:.1f} \\")
        t2_lines.append(rf"Calibrated (99\% fit) & {fsp:.3f} & {fsv:.3f} & {fsa:.2f} & {calib['cov_fit'][i_mid]:.1f} & {calib['cov_fit'][i_end]:.1f} \\")
    else:
        t2_lines.append(r"% TODO: pass --blind-human-csv to populate Table II")
        t2_lines.append(r"Calibrated (99\% fit) & -- & -- & -- & -- & -- \\")
    t2_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    table_paths["V-B"] = _write_table("V-B", "table_II_calibration.txt", "Table II (Section V-B)", t2_lines)

    # --- Table III: Exp 1 Offline Benchmark & Ablations (Section V-C) ---
    exp1 = [r for r in runs if r.experiment == "exp1_blind_replay"]
    e1_map = {r.method_key: r for r in exp1}
    nom_run = e1_map.get("nominal")
    nom_note = (
        f"Unfiltered nominal replay caused {int(nom_run.metrics.get('n_collision_events', 0))} collision event(s) "
        f"({nom_run.metrics.get('pct_collision', 0.0):.2f}\\% of cycles below 0.0~m)."
        if nom_run is not None
        else "% TODO: run --exp exp1_blind_replay --controller nominal for dataset hazard sanity check."
    )
    t3_lines = [
        "% --- TABLE III: EXPERIMENT 1 (OFFLINE BLIND-HUMAN REPLAY) ---",
        f"% Nominal sanity check: {nom_note}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Experiment 1 — Offline Blind-Human Replay: Comparative Benchmark and Uncertainty Ablations}",
        r"\label{tab:exp1}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & Ep. & $\overline{T_{\mathrm{act}}/T_{\mathrm{nom}}}$ & $\bar{\dot{\xi}}$ & $\min d^0_{\mathrm{true}}$ [m] & $d^0_{\mathrm{true}} < C_0$ [\%] & Cart.\ Err.\ [m] & Peak $\|\ddot{\bm{q}}\|_2$ & Fallback [\%] \\",
        r"\midrule",
    ]
    for mk in ("ssm_fixed", "ssm_meas_vel", "ssm_cbf", "pred_no_unc", "pred_static_unc", "proposed"):
        lbl = METHOD_STYLE[mk]["latex"]
        if mk in e1_map:
            mt = e1_map[mk].metrics
            t3_lines.append(
                rf"{lbl} & {int(mt.get('n_completed', 0))} & {_fnum(mt.get('time_ratio_mean', math.nan), '.2f')} "
                rf"& {_fnum(mt.get('mean_scaling', math.nan), '.2f')} & {_fnum(mt.get('min_d_true', math.nan), '.3f')} "
                rf"& {_fnum(mt.get('pct_below_c0', math.nan), '.2f')} & {_fnum(mt.get('cart_err_mean', math.nan), '.4f')} "
                rf"& {_fnum(mt.get('acc_norm_peak', math.nan), '.2f')} & {_fnum(mt.get('unfeasible_pct', math.nan), '.3f')} \\"
            )
        else:
            t3_lines.append(rf"{lbl} & -- & -- & -- & -- & -- & -- & -- & -- \\")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    table_paths["V-C"] = _write_table("V-C", "table_III_exp1.txt", "Table III (Section V-C)", t3_lines)

    # --- Table IV: Exp 2A-2D Real-Robot Stress Tests (Section V-D) ---
    t4_lines = [
        "% --- TABLE IV: EXPERIMENT 2A-2D (REAL-ROBOT STRESS TESTS) ---",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Experiment 2 — Real-Robot Controlled Stress Tests (Mean $\pm$ Std Across Repeats)}",
        r"\label{tab:exp2}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Scenario & Method & $T_{\mathrm{act}}/T_{\mathrm{nom}}$ & $\min d^0_{\mathrm{true}}$ [m] & $\min h$ [m] & Peak $\|\ddot{\bm{q}}\|_2$ & Fallback [\%] \\",
        r"\midrule",
    ]
    for exp_id, exp_lbl in (
        ("exp2a_disjoint", "2A Disjoint"),
        ("exp2b_crossing", "2B Crossing"),
        ("exp2c_intrusion", "2C Shared Target"),
        ("exp2d_redirection", "2D Redirection"),
    ):
        cands = [r for r in runs if r.experiment == exp_id]
        live = [r for r in cands if r.is_live]
        pool = live if live else cands
        for mk in ("ssm_meas_vel", "ssm_cbf", "proposed"):
            m_runs = [r for r in pool if r.method_key == mk]
            lbl = METHOD_STYLE[mk]["latex"]
            if m_runs:
                t4_lines.append(
                    rf"{exp_lbl} & {lbl} "
                    rf"& {_mean_std_str([r.metrics.get('time_ratio_mean', math.nan) for r in m_runs], '.2f')} "
                    rf"& {_mean_std_str([r.metrics.get('min_d_true', math.nan) for r in m_runs], '.3f')} "
                    rf"& {_mean_std_str([r.metrics.get('min_h', math.nan) for r in m_runs], '.3f')} "
                    rf"& {_mean_std_str([r.metrics.get('acc_norm_peak', math.nan) for r in m_runs], '.2f')} "
                    rf"& {_mean_std_str([r.metrics.get('unfeasible_pct', math.nan) for r in m_runs], '.3f')} \\"
                )
            else:
                t4_lines.append(rf"{exp_lbl} & {lbl} & -- & -- & -- & -- & -- \\")
        if exp_id != "exp2d_redirection":
            t4_lines.append(r"\midrule")
    t4_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    table_paths["V-D"] = _write_table("V-D", "table_IV_exp2.txt", "Table IV (Section V-D)", t4_lines)

    # --- Table V: Exp 3 Aggregate (Section V-E) ---
    cands3 = [r for r in runs if r.experiment == "exp3_stratified_live"]
    live3 = [r for r in cands3 if r.is_live]
    pool3 = live3 if live3 else cands3
    t5_lines = [
        "% --- TABLE V: EXPERIMENT 3 (REAL-ROBOT 6-STATION COLLABORATION) ---",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Experiment 3 — Real-Robot Continuous 6-Station Collaboration Aggregate Metrics}",
        r"\label{tab:exp3}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & Completed & Yield / Deadlock & $\bar{\dot{\xi}}$ & $\min d^0_{\mathrm{true}}$ [m] & $\min h$ [m] & Err.\ Mean / P95 [m] & Peak $\|\ddot{\bm{q}}\|_2$ & Fallback [\%] \\",
        r"\midrule",
    ]
    for mk in ("ssm_meas_vel", "ssm_cbf", "proposed"):
        m_runs = [r for r in pool3 if r.method_key == mk]
        lbl = METHOD_STYLE[mk]["latex"]
        if m_runs:
            n_comp = int(sum(r.metrics.get("n_completed", 0) for r in m_runs))
            n_y = int(sum(r.metrics.get("n_yield", 0) for r in m_runs))
            n_d = int(sum(r.metrics.get("n_deadlock", 0) for r in m_runs))
            d_min_all = min((r.metrics.get("min_d_true", math.inf) for r in m_runs if math.isfinite(r.metrics.get("min_d_true", math.nan))), default=math.nan)
            h_min_all = min((r.metrics.get("min_h", math.inf) for r in m_runs if math.isfinite(r.metrics.get("min_h", math.nan))), default=math.nan)
            t5_lines.append(
                rf"{lbl} & {n_comp} & {n_y} / {n_d} "
                rf"& {_fnum(float(np.nanmean([r.metrics.get('mean_scaling', math.nan) for r in m_runs])), '.2f')} "
                rf"& {_fnum(d_min_all, '.3f')} & {_fnum(h_min_all, '.3f')} "
                rf"& {_fnum(float(np.nanmean([r.metrics.get('cart_err_mean', math.nan) for r in m_runs])), '.4f')} / "
                rf"{_fnum(float(np.nanmean([r.metrics.get('cart_err_p95', math.nan) for r in m_runs])), '.4f')} "
                rf"& {_fnum(float(np.nanmean([r.metrics.get('acc_norm_peak', math.nan) for r in m_runs])), '.2f')} "
                rf"& {_fnum(float(np.nanmean([r.metrics.get('unfeasible_pct', math.nan) for r in m_runs])), '.3f')} \\"
            )
        else:
            t5_lines.append(rf"{lbl} & -- & -- & -- & -- & -- & -- & -- & -- \\")
    t5_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    table_paths["V-E"] = _write_table("V-E", "table_V_exp3.txt", "Table V (Section V-E)", t5_lines)

    # --- Table VI: Real-Time Timing (Section V-F) ---
    live_all = [r for r in runs if r.is_live and r.cbf is not None and not r.cbf.empty]
    pool_t = live_all if live_all else [r for r in runs if r.cbf is not None and not r.cbf.empty]
    t6_lines = [
        "% --- TABLE VI: REAL-TIME 500 HZ COMPUTATIONAL FEASIBILITY ---",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Real-Time Execution Latency Summary ({deadline_ms:.1f}\,ms Cycle Budget)}}",
        r"\label{tab:timing}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Metric & Mean [ms] & P95 [ms] & P99 [ms] & Max [ms] & Miss [\%] \\",
        r"\midrule",
    ]
    for col, lbl in (("qp_solve_ms", "QP Solve Time"), ("loop_total_ms", "Total Loop Cycle")):
        arrs = [pd.to_numeric(r.cbf[col], errors="coerce").dropna().to_numpy(dtype=float) for r in pool_t if col in r.cbf.columns]
        if arrs:
            vals = np.concatenate(arrs)
            miss_pct = float(100.0 * np.mean(vals > deadline_ms)) if col == "loop_total_ms" else 0.0
            miss_str = f"{miss_pct:.4f}" if col == "loop_total_ms" else "--"
            t6_lines.append(
                rf"{lbl} & {np.mean(vals):.3f} & {np.percentile(vals, 95):.3f} & {np.percentile(vals, 99):.3f} & {np.max(vals):.3f} & {miss_str} \\"
            )
        else:
            t6_lines.append(rf"{lbl} & -- & -- & -- & -- & -- \\")
    t6_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    table_paths["V-F"] = _write_table("V-F", "table_VI_timing.txt", "Table VI (Section V-F)", t6_lines)

    return table_paths


# ==============================================================================
# Main Entry Point
# ==============================================================================

def generate_all(
    *,
    results_dir: Path,
    output_dir: Path,
    config_file: str = "hri_validation_program.yaml",
    blind_human_csv: Optional[Path] = None,
    calib_kp: int = 7,
    calib_sigma_p: Optional[float] = 0.01,
    use_tex: bool = True,
    zoom_window: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    tex_active = configure_matplotlib(use_tex=use_tex)
    prog_cfg = load_yaml(config_file)
    stations = prog_cfg.get("stations", {})
    ctrl_cfg = prog_cfg.get("controller", {})
    default_c0 = float(ctrl_cfg.get("C_0", 0.10))

    section_dirs = {k: output_dir / dirname for k, dirname in SECTION_DIRS.items()}
    for d in section_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    calib: Optional[Dict[str, Any]] = None
    if blind_human_csv is not None:
        calib = compute_uncertainty_calibration(
            blind_human_csv, calib_kp, ctrl_cfg, sigma_p_fixed=calib_sigma_p
        )
        if calib is not None:
            plot_calibration_figures(calib, section_dirs["V-B"], tex_active)
        else:
            print(f"[SKIP] Calibration figures (could not calibrate from {blind_human_csv})")
    else:
        print("[SKIP] Calibration figures (no --blind-human-csv provided)")

    runs = discover_runs(results_dir, default_c0=default_c0)
    print(f"[INFO] Discovered {len(runs)} run folder(s) under {results_dir}")

    plot_exp1_figures([r for r in runs if r.experiment == "exp1_blind_replay"], section_dirs["V-C"], tex_active, default_c0)
    plot_exp2_figures(runs, stations, section_dirs["V-D"], tex_active, zoom_window, default_c0)
    plot_exp3_figures(runs, section_dirs["V-E"], tex_active, default_c0)
    plot_realtime_cdf(runs, section_dirs["V-F"], tex_active)

    table_paths = write_overleaf_tables(section_dirs, prog_cfg, calib, runs)
    return {
        "runs": runs,
        "calib": calib,
        "output_dir": output_dir,
        "section_dirs": section_dirs,
        "table_paths": table_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate standalone IEEE T-ASE PDF figures and per-section Overleaf LaTeX table .txt files from HRI validation runs."
    )
    parser.add_argument("--results-dir", default="results", help="Root folder of logged runs.")
    parser.add_argument("--output-dir", default="images", help="Root output folder for Section_V-A/ .. Section_V-F/ PDFs and table .txt files.")
    parser.add_argument("--config", default="hri_validation_program.yaml", help="YAML config filename in config/.")
    parser.add_argument("--blind-human-csv", default=None, help="Optional recorded blind-human CSV for uncertainty calibration.")
    parser.add_argument("--calib-kp", type=int, default=7, help="Human keypoint index for calibration (default: 7 LEFT_WRIST).")
    parser.add_argument(
        "--calib-sigma-p",
        type=float,
        default=0.01,
        help="Fixed physical position noise sigma_p [m] for calibration NNLS (pass < 0 for free 3-parameter fit).",
    )
    parser.add_argument("--no-usetex", action="store_true", help="Disable matplotlib LaTeX rendering.")
    parser.add_argument("--zoom-window", nargs=2, type=float, default=None, metavar=("T_MIN", "T_MAX"),
                        help="Optional manual time window [s] for Exp 2D zoom plots.")
    args = parser.parse_args()

    bh_csv = resolve_path(args.blind_human_csv) if args.blind_human_csv else None
    calib_sp = None if args.calib_sigma_p < 0.0 else float(args.calib_sigma_p)
    zoom = (float(args.zoom_window[0]), float(args.zoom_window[1])) if args.zoom_window else None
    generate_all(
        results_dir=Path(args.results_dir),
        output_dir=Path(args.output_dir),
        config_file=args.config,
        blind_human_csv=bh_csv,
        calib_kp=args.calib_kp,
        calib_sigma_p=calib_sp,
        use_tex=(not args.no_usetex),
        zoom_window=zoom,
    )


if __name__ == "__main__":
    main()
