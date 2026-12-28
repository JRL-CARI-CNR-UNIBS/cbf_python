"""Compare offline `zed_skeleton_kinematics` filter settings on a recorded skeleton CSV.

Loads parameter lists from a YAML config file (default: `config/zed_kinematics_sweep.yaml`),
replays the exact Savitzky-Golay + causal one-pole velocity EMA filter from
`zed_skeleton_kinematics/skeleton_kinematics_node.py` for each configuration, prints a
metrics table, and saves two-subplot (velocity & acceleration) comparison figures for
the requested keypoint (default: keypoint 7).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd

from cbf_python.utils.config_loader import get_package_root, load_yaml, resolve_path
from cbf_python.utils.zed_kinematics_filter import (
    ZedFilterConfig,
    find_latest_blind_human_csv,
    resolve_kinematics_columns,
    run_zed_kinematics_on_trajectory,
)


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def expand_filter_configs(sweep_cfg: Dict[str, Any]) -> List[ZedFilterConfig]:
    """Expand parameter lists in `sweep_cfg` into a list of `ZedFilterConfig`.

    Supports:
      - `sweep_mode == "zip"`: pairs lists element-wise; length-1 lists broadcast.
        Raises `ValueError` if two lists have different lengths > 1.
      - `sweep_mode == "grid"`: Cartesian product of all parameter lists.
    """
    mode = str(sweep_cfg.get("sweep_mode", "zip")).strip().lower()
    if mode not in {"zip", "grid"}:
        raise ValueError(f"Unsupported sweep_mode {mode!r}; expected 'zip' or 'grid'.")

    filter_types = _as_list(sweep_cfg.get("filter_type", ["savgol"]))
    kf_sigma_meas_list = _as_list(sweep_cfg.get("kf_sigma_meas", [0.01]))
    kf_sigma_a_list = _as_list(sweep_cfg.get("kf_sigma_a", [4.0]))
    kf_tau_a_list = _as_list(sweep_cfg.get("kf_tau_a", [0.08]))
    window_sizes = _as_list(sweep_cfg.get("window_size", [25]))
    poly_orders = _as_list(sweep_cfg.get("poly_order", [2]))
    f_cutoffs = _as_list(sweep_cfg.get("f_cutoff", sweep_cfg.get("fcutoff_hz", [-1.0])))
    max_gaps = _as_list(sweep_cfg.get("max_gap_sec", [0.25]))
    max_jumps = _as_list(sweep_cfg.get("max_jump_m", [0.35]))
    acc_cutoffs = _as_list(sweep_cfg.get("acc_cutoff_hz", [-1.0]))
    acc_max_norms = _as_list(sweep_cfg.get("acc_max_norm", [None]))

    param_lists = {
        "filter_type": filter_types,
        "kf_sigma_meas": kf_sigma_meas_list,
        "kf_sigma_a": kf_sigma_a_list,
        "kf_tau_a": kf_tau_a_list,
        "window_size": window_sizes,
        "poly_order": poly_orders,
        "f_cutoff": f_cutoffs,
        "max_gap_sec": max_gaps,
        "max_jump_m": max_jumps,
        "acc_cutoff_hz": acc_cutoffs,
        "acc_max_norm": acc_max_norms,
    }
    for name, vals in param_lists.items():
        if len(vals) == 0:
            raise ValueError(f"Sweep parameter list '{name}' must not be empty.")

    if mode == "grid":
        combos = list(itertools.product(
            filter_types, kf_sigma_meas_list, kf_sigma_a_list, kf_tau_a_list,
            window_sizes, poly_orders, f_cutoffs, max_gaps, max_jumps, acc_cutoffs, acc_max_norms
        ))
    else:
        lengths = {name: len(vals) for name, vals in param_lists.items() if len(vals) > 1}
        unique_lens = set(lengths.values())
        if len(unique_lens) > 1:
            raise ValueError(
                f"Mismatched parameter list lengths in zip mode: {lengths}. "
                "Use equal lengths or length-1 lists for broadcasting, or switch sweep_mode to 'grid'."
            )
        target_len = next(iter(unique_lens), 1)

        def _bcast(vals: List[Any]) -> List[Any]:
            return vals * target_len if len(vals) == 1 else vals

        combos = list(zip(
            _bcast(filter_types),
            _bcast(kf_sigma_meas_list),
            _bcast(kf_sigma_a_list),
            _bcast(kf_tau_a_list),
            _bcast(window_sizes),
            _bcast(poly_orders),
            _bcast(f_cutoffs),
            _bcast(max_gaps),
            _bcast(max_jumps),
            _bcast(acc_cutoffs),
            _bcast(acc_max_norms),
        ))

    configs: List[ZedFilterConfig] = []
    for ftype, kf_r, kf_sa, kf_tau, w, p, fc, gap, jump, afc, amax in combos:
        configs.append(
            ZedFilterConfig(
                filter_type=str(ftype),
                kf_sigma_meas=float(kf_r),
                kf_sigma_a=float(kf_sa),
                kf_tau_a=float(kf_tau),
                window_size=int(w),
                poly_order=int(p),
                fcutoff_hz=float(fc),
                max_gap_sec=float(gap),
                max_jump_m=float(jump),
                acc_cutoff_hz=float(afc),
                acc_max_norm=None if amax is None else float(amax),
            )
        )
    return configs


def _extract_clean_segments(
    ts: np.ndarray,
    pos: np.ndarray,
    max_gap_sec: float = 0.25,
    max_jump_m: float = 0.35,
    min_len: int = 30,
) -> List[Tuple[int, int]]:
    """Find contiguous valid segments free of NaNs, zero vectors, dropouts, and jumps."""
    n = ts.size
    valid = np.all(np.isfinite(pos), axis=1) & np.isfinite(ts)
    valid &= np.any(np.abs(pos) >= 1e-12, axis=1)

    break_before = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not valid[i] or not valid[i - 1]:
            break_before[i] = True
            continue
        dt = ts[i] - ts[i - 1]
        jump = float(np.linalg.norm(pos[i] - pos[i - 1]))
        if dt <= 0.0 or dt > max_gap_sec or jump > max_jump_m:
            break_before[i] = True

    segs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i in range(n):
        if valid[i] and (start is None or break_before[i]):
            if start is not None and i - start >= min_len:
                segs.append((start, i))
            start = i
        elif not valid[i] and start is not None:
            if i - start >= min_len:
                segs.append((start, i))
            start = None
    if start is not None and n - start >= min_len:
        segs.append((start, n))
    return segs


def _compute_raw_numerical_derivatives(
    ts: np.ndarray,
    pos: np.ndarray,
    max_gap_sec: float,
    max_jump_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Compute unfiltered numerical velocity and acceleration via `np.gradient` on raw positions."""
    n = ts.size
    p_ref = np.full((n, 3), np.nan, dtype=np.float64)
    v_ref = np.full((n, 3), np.nan, dtype=np.float64)
    a_ref = np.full((n, 3), np.nan, dtype=np.float64)
    clean_mask = np.zeros(n, dtype=bool)

    segs = _extract_clean_segments(ts, pos, max_gap_sec=max_gap_sec, max_jump_m=max_jump_m, min_len=30)
    edge_trim = 2
    for s_i, e_i in segs:
        seg_t = ts[s_i:e_i]
        seg_p = pos[s_i:e_i]
        if e_i - s_i <= 2 * edge_trim + 2:
            continue
        vg = np.gradient(seg_p, seg_t, axis=0)
        ag = np.gradient(vg, seg_t, axis=0)
        p_ref[s_i:e_i] = seg_p
        v_ref[s_i:e_i] = vg
        a_ref[s_i:e_i] = ag
        clean_mask[s_i + edge_trim : e_i - edge_trim] = True

    return p_ref, v_ref, a_ref, clean_mask, segs


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).reshape(-1)
    b_flat = np.asarray(b, dtype=np.float64).reshape(-1)
    valid = np.isfinite(a_flat) & np.isfinite(b_flat)
    if np.count_nonzero(valid) < 3:
        return float("nan")
    aa = a_flat[valid]
    bb = b_flat[valid]
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _prediction_error_p99(
    ts: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    p_ref: np.ndarray,
    segs: Sequence[Tuple[int, int]],
    horizon_s: float,
    edge_trim: int = 8,
    min_warmup: int = 25,
) -> float:
    """One-sided 99th percentile of 1D Cartesian prediction error over `horizon_s`."""
    dt_pos = np.diff(ts)
    dt_pos = dt_pos[np.isfinite(dt_pos) & (dt_pos > 0.0)]
    if not dt_pos.size:
        return float("nan")
    dt_med = float(np.median(dt_pos))
    step = max(1, int(round(horizon_s / max(dt_med, 1e-6))))

    errs: List[np.ndarray] = []
    for s_i, e_i in segs:
        if (e_i - s_i) <= max(edge_trim, min_warmup) + edge_trim + step + 2:
            continue
        i0 = s_i + max(edge_trim, min_warmup)
        i1 = e_i - edge_trim - step
        dt_v = (ts[i0 + step : i1 + step] - ts[i0:i1])[:, None]
        p_pred = pos[i0:i1] + vel[i0:i1] * dt_v + 0.5 * acc[i0:i1] * (dt_v ** 2)
        err = p_ref[i0 + step : i1 + step] - p_pred
        if np.all(np.isfinite(err)):
            errs.append(err.reshape(-1))
        else:
            fin = np.isfinite(err)
            if np.any(fin):
                errs.append(err[fin])
    if not errs:
        return float("nan")
    return float(np.percentile(np.concatenate(errs), 99.0))


def _compute_metrics(
    ts: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    p_ref: np.ndarray,
    v_ref: np.ndarray,
    a_ref: np.ndarray,
    clean_mask: np.ndarray,
    segs: Sequence[Tuple[int, int]],
) -> Dict[str, float]:
    mask = clean_mask & np.all(np.isfinite(vel), axis=1) & np.all(np.isfinite(acc), axis=1)
    v_norm = np.linalg.norm(vel[mask], axis=1) if np.any(mask) else np.array([np.nan])
    a_norm = np.linalg.norm(acc[mask], axis=1) if np.any(mask) else np.array([np.nan])
    return {
        "v_corr": _safe_corr(vel[mask], v_ref[mask]),
        "a_corr": _safe_corr(acc[mask], a_ref[mask]),
        "v_p95": float(np.nanpercentile(v_norm, 95.0)),
        "v_max": float(np.nanmax(v_norm)),
        "a_p95": float(np.nanpercentile(a_norm, 95.0)),
        "a_max": float(np.nanmax(a_norm)),
        "p99_015": _prediction_error_p99(ts, pos, vel, acc, p_ref, segs, 0.15),
        "p99_030": _prediction_error_p99(ts, pos, vel, acc, p_ref, segs, 0.30),
    }


def _robust_ylim(series_list: Sequence[np.ndarray], signed: bool) -> Optional[Tuple[float, float]]:
    vals = []
    for s in series_list:
        fin = s[np.isfinite(s)]
        if fin.size:
            vals.append(fin)
    if not vals:
        return None
    all_v = np.concatenate(vals)
    if signed:
        p995 = float(np.percentile(np.abs(all_v), 99.5))
        raw_max = float(np.max(np.abs(all_v)))
        if p995 > 1e-6 and raw_max > 5.0 * p995:
            lim = 1.25 * p995
            return (-lim, lim)
    else:
        p995 = float(np.percentile(all_v, 99.5))
        raw_max = float(np.max(all_v))
        if p995 > 1e-6 and raw_max > 5.0 * p995:
            return (-0.05 * p995, 1.25 * p995)
    return None


def _get_pyplot(show_plot: bool):
    """Import `matplotlib.pyplot`, selecting Agg for headless runs or an interactive backend for `--show`."""
    if not show_plot and "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    elif show_plot and matplotlib.get_backend().lower() == "agg":
        for backend in ("QtAgg", "Qt5Agg", "TkAgg", "GTK3Agg"):
            try:
                matplotlib.use(backend, force=True)
                import matplotlib.pyplot as plt
                plt.switch_backend(backend)
                return plt
            except Exception:
                continue

    import matplotlib.pyplot as plt
    return plt


def _plot_two_subplot_comparison(
    plt: Any,
    ts: np.ndarray,
    v_ref: np.ndarray,
    a_ref: np.ndarray,
    results: Sequence[Tuple[ZedFilterConfig, np.ndarray, np.ndarray]],
    kp_idx: int,
    mode: str,
    out_path: Path,
    t_window: Optional[Tuple[float, float]] = None,
    show_plot: bool = False,
) -> Path:
    """Create a 2-subplot figure (velocity top, acceleration bottom) for keypoint `kp_idx`."""
    if t_window is not None:
        t0, t1 = t_window
        mask = (ts >= t0) & (ts <= t1)
    else:
        mask = np.ones(ts.size, dtype=bool)
    if not np.any(mask):
        mask = np.ones(ts.size, dtype=bool)

    t_plot = ts[mask]
    fig, (ax_v, ax_a) = plt.subplots(2, 1, figsize=(11.0, 6.8), sharex=True)
    cmap = plt.get_cmap("tab10")

    v_series_for_ylim: List[np.ndarray] = []
    a_series_for_ylim: List[np.ndarray] = []

    if mode == "x":
        vr_p = v_ref[mask, 0]
        ar_p = a_ref[mask, 0]
        v_ylabel = r"Velocity $v_x$ [m/s]"
        a_ylabel = r"Acceleration $a_x$ [m/s$^2$]"
        title = f"Keypoint {kp_idx:02d} — ZED Skeleton Filter Comparison (X-axis)"
        signed = True
    else:
        vr_p = np.linalg.norm(v_ref[mask], axis=1)
        ar_p = np.linalg.norm(a_ref[mask], axis=1)
        v_ylabel = r"Speed $\|v\|_2$ [m/s]"
        a_ylabel = r"Acceleration norm $\|a\|_2$ [m/s$^2$]"
        title = f"Keypoint {kp_idx:02d} — ZED Skeleton Filter Comparison (Norm)"
        signed = False

    ax_v.plot(
        t_plot, vr_p, color="black", linestyle=":", linewidth=1.6, alpha=0.9,
        label="Raw numerical derivative", zorder=10,
    )
    ax_a.plot(
        t_plot, ar_p, color="black", linestyle=":", linewidth=1.6, alpha=0.9,
        label="Raw numerical derivative", zorder=10,
    )
    v_series_for_ylim.append(vr_p)
    a_series_for_ylim.append(ar_p)

    for idx, (cfg, vel, acc) in enumerate(results):
        color = cmap(idx % 10)
        if mode == "x":
            vp = vel[mask, 0]
            ap = acc[mask, 0]
        else:
            vp = np.linalg.norm(vel[mask], axis=1)
            ap = np.linalg.norm(acc[mask], axis=1)
        lbl = cfg.label()
        if idx == 0:
            lbl += " (first)"
        ax_v.plot(t_plot, vp, color=color, linewidth=1.3, alpha=0.88, label=lbl)
        ax_a.plot(t_plot, ap, color=color, linewidth=1.2, alpha=0.85, label=lbl)
        v_series_for_ylim.append(vp)
        a_series_for_ylim.append(ap)

    v_ylim = _robust_ylim(v_series_for_ylim, signed=signed)
    a_ylim = _robust_ylim(a_series_for_ylim, signed=signed)
    if v_ylim is not None:
        ax_v.set_ylim(*v_ylim)
    if a_ylim is not None:
        ax_a.set_ylim(*a_ylim)

    ax_v.set_ylabel(v_ylabel, fontsize=11)
    ax_a.set_ylabel(a_ylabel, fontsize=11)
    ax_a.set_xlabel("Time [s]", fontsize=11)
    ax_v.set_title(title, fontsize=12, fontweight="bold")
    ax_v.grid(True, linestyle=":", alpha=0.6)
    ax_a.grid(True, linestyle=":", alpha=0.6)
    ax_v.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.9)
    ax_a.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    if not show_plot:
        plt.close(fig)
    return out_path


def run_comparison(
    csv_path: Path,
    sweep_cfg: Dict[str, Any],
    kp_idx: int,
    output_dir: Path,
    t_window: Optional[Tuple[float, float]] = None,
    show_plot: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """Run all expanded filter configs on `kp_idx` and write 2-subplot comparison plots."""
    df = pd.read_csv(csv_path)
    pos_cols, _, _ = resolve_kinematics_columns(list(df.columns), kp_idx)
    if not all(c in df.columns for c in pos_cols):
        raise ValueError(f"Missing position columns {pos_cols} in {csv_path}")

    ts = df["time"].to_numpy(dtype=np.float64)
    pos = df[pos_cols].to_numpy(dtype=np.float64)
    configs = expand_filter_configs(sweep_cfg)

    ref_gap = max(c.max_gap_sec for c in configs)
    ref_jump = min(c.max_jump_m for c in configs)
    p_ref, v_ref, a_ref, clean_mask, segs = _compute_raw_numerical_derivatives(
        ts, pos, max_gap_sec=ref_gap, max_jump_m=ref_jump
    )

    results: List[Tuple[ZedFilterConfig, np.ndarray, np.ndarray]] = []
    rows: List[Dict[str, Any]] = []
    for cfg in configs:
        vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)
        results.append((cfg, vel, acc))
        m = _compute_metrics(ts, pos, vel, acc, p_ref, v_ref, a_ref, clean_mask, segs)
        rows.append({"label": cfg.label(), **m})

    plt = _get_pyplot(show_plot)
    out_x = _plot_two_subplot_comparison(
        plt, ts, v_ref, a_ref, results, kp_idx, mode="x",
        out_path=output_dir / f"kp{kp_idx:02d}_filter_comparison_x.png",
        t_window=t_window, show_plot=show_plot,
    )
    out_norm = _plot_two_subplot_comparison(
        plt, ts, v_ref, a_ref, results, kp_idx, mode="norm",
        out_path=output_dir / f"kp{kp_idx:02d}_filter_comparison_norm.png",
        t_window=t_window, show_plot=show_plot,
    )
    if show_plot:
        plt.show()
        plt.close("all")
    return rows, [out_x, out_norm]


def _print_metrics_table(rows: Sequence[Dict[str, Any]], csv_path: Path, kp_idx: int) -> None:
    print(f"\nZED Skeleton Kinematics Filter Sweep — {csv_path.name} (keypoint {kp_idx:02d})")
    header = (
        f"{'Config':<34} | {'v_corr':>6} | {'a_corr':>6} | "
        f"{'||v|| P95/max':>13} | {'||a|| P95/max':>13} | {'P99@0.15s':>9} | {'P99@0.30s':>9}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        v_str = f"{r['v_p95']:5.2f}/{r['v_max']:5.2f}"
        a_str = f"{r['a_p95']:5.2f}/{r['a_max']:5.2f}"
        print(
            f"{r['label']:<34} | {r['v_corr']:>6.3f} | {r['a_corr']:>6.3f} | "
            f"{v_str:>13} | {a_str:>13} | {r['p99_015']:>8.3f}m | {r['p99_030']:>8.3f}m"
        )
    print("-" * len(header))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep zed_skeleton_kinematics filter configs from YAML and plot keypoint velocity/acceleration."
    )
    parser.add_argument(
        "--config", type=str, default="zed_kinematics_sweep.yaml",
        help="Path or config/ name of the YAML sweep file.",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Input skeleton CSV path, or 'latest' to auto-pick newest blind_human_*.csv.",
    )
    parser.add_argument("--kp", type=int, default=None, help="Keypoint index to evaluate (default from YAML: 7).")
    parser.add_argument(
        "--time-window", type=float, nargs=2, metavar=("T0", "T1"), default=None,
        help="Plot time window [T0, T1] in seconds.",
    )
    parser.add_argument("--full", action="store_true", help="Plot the full recording duration.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save comparison PNGs.")
    parser.add_argument("--show", action="store_true", help="Display figures interactively.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sweep_cfg = load_yaml(args.config)
    root = get_package_root()

    if args.csv is None:
        raw_csv = str(sweep_cfg.get("input_csv", "latest"))
    else:
        raw_csv = args.csv

    if raw_csv.strip().lower() == "latest":
        csv_path = find_latest_blind_human_csv(root / "cbf_python" / "skeleton_vectors")
    else:
        csv_path = resolve_path(raw_csv)

    kp_idx = int(sweep_cfg.get("keypoint_index", 7)) if args.kp is None else int(args.kp)
    output_dir = Path(args.output_dir) if args.output_dir else (root / str(sweep_cfg.get("output_dir", "results/zed_filter_sweep")))
    show_plot = bool(args.show or sweep_cfg.get("show_plot", False))

    if args.full:
        t_window = None
    elif args.time_window is not None:
        t_window = (float(args.time_window[0]), float(args.time_window[1]))
    elif sweep_cfg.get("time_window_s") is not None:
        tw = sweep_cfg["time_window_s"]
        t_window = (float(tw[0]), float(tw[1]))
    else:
        t_window = None

    rows, paths = run_comparison(
        csv_path=csv_path,
        sweep_cfg=sweep_cfg,
        kp_idx=kp_idx,
        output_dir=output_dir,
        t_window=t_window,
        show_plot=show_plot,
    )
    _print_metrics_table(rows, csv_path, kp_idx)
    print("\nSaved figures:")
    for p in paths:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
