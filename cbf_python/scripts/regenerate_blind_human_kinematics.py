"""Regenerate a `blind_human_*.csv` file by re-running the ZED skeleton kinematics filter.

Preserves timestamps, `is_world_frame`, and all keypoint position columns verbatim, writes
a new CSV (never overwriting the source file), verifies `PoseReader` compatibility, and
prints before-vs-after keypoint 7 diagnostics and uncertainty-calibration metrics.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cbf_python.bridges.human_pose_reader import PoseReader
from cbf_python.scripts.generate_paper_plots_and_tables import compute_uncertainty_calibration
from cbf_python.utils.config_loader import get_package_root, load_yaml, resolve_path
from cbf_python.utils.zed_kinematics_filter import (
    ZedFilterConfig,
    find_latest_blind_human_csv,
    resolve_kinematics_columns,
    run_zed_kinematics_on_dataframe,
)


def _summarize_kp(df: pd.DataFrame, kp_idx: int) -> dict:
    _, vel_cols, acc_cols = resolve_kinematics_columns(list(df.columns), kp_idx)
    vel = df[vel_cols].to_numpy(dtype=np.float64)
    acc = df[acc_cols].to_numpy(dtype=np.float64)
    fin = np.all(np.isfinite(vel), axis=1) & np.all(np.isfinite(acc), axis=1)
    vn = np.linalg.norm(vel[fin], axis=1)
    an = np.linalg.norm(acc[fin], axis=1)
    return {
        "v_med": float(np.median(vn)),
        "v_p95": float(np.percentile(vn, 95.0)),
        "v_max": float(np.max(vn)),
        "a_med": float(np.median(an)),
        "a_p95": float(np.percentile(an, 95.0)),
        "a_max": float(np.max(an)),
    }


def _load_ctrl_yaml_for_calib() -> dict:
    try:
        full_cfg = load_yaml("hri_validation_program.yaml")
        return dict(full_cfg.get("controller", {}))
    except Exception:
        return {"beta": 2.326, "T_f_bar": 0.30, "sigma_p": 0.015, "sigma_v": 0.045, "sigma_a": 0.20}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate a blind_human_*.csv by re-running the ZED skeleton kinematics filter."
    )
    parser.add_argument(
        "--input-csv", type=str, default=None,
        help="Source blind_human CSV (defaults to latest non-regenerated CSV in cbf_python/skeleton_vectors/).",
    )
    parser.add_argument(
        "--output-csv", type=str, default=None,
        help="Destination CSV path (default: <input_dir>/<input_stem>_regen_<tag>.csv).",
    )
    parser.add_argument(
        "--config", type=str, default="zed_kinematics_sweep.yaml",
        help="YAML config providing default `regenerate:` parameters.",
    )
    parser.add_argument(
        "--filter-type", type=str, choices=["savgol", "kf"], default=None,
        help="Filter backend: 'kf' (Singer Kalman filter) or 'savgol' (Savitzky-Golay + EMA).",
    )
    parser.add_argument("--kf-sigma-meas", type=float, default=None)
    parser.add_argument("--kf-sigma-a", type=float, default=None)
    parser.add_argument("--kf-tau-a", type=float, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--poly-order", type=int, default=None)
    parser.add_argument("--fcutoff-hz", type=float, default=None)
    parser.add_argument("--max-gap-sec", type=float, default=None)
    parser.add_argument("--max-jump-m", type=float, default=None)
    parser.add_argument("--acc-cutoff-hz", type=float, default=None)
    parser.add_argument("--acc-max-norm", type=float, default=None)
    parser.add_argument("--kp", type=int, default=7, help="Keypoint index for before/after summary (default: 7).")
    parser.add_argument(
        "--mirror-params", action="store_true",
        help="Also copy the regenerated CSV to cbf_python_params/skeleton_vectors/.",
    )
    return parser


def _build_filter_config(args: argparse.Namespace) -> ZedFilterConfig:
    sweep_cfg = load_yaml(args.config)
    regen_cfg = dict(sweep_cfg.get("regenerate", {}))

    def _pick(cli_val, *keys, default):
        if cli_val is not None:
            return cli_val
        for k in keys:
            if k in regen_cfg and regen_cfg[k] is not None:
                return regen_cfg[k]
        return default

    amax_raw = args.acc_max_norm if args.acc_max_norm is not None else regen_cfg.get("acc_max_norm", None)
    return ZedFilterConfig(
        filter_type=str(_pick(args.filter_type, "filter_type", default="savgol")),
        kf_sigma_meas=float(_pick(args.kf_sigma_meas, "kf_sigma_meas", default=0.01)),
        kf_sigma_a=float(_pick(args.kf_sigma_a, "kf_sigma_a", default=4.0)),
        kf_tau_a=float(_pick(args.kf_tau_a, "kf_tau_a", default=0.08)),
        window_size=int(_pick(args.window_size, "window_size", default=7)),
        poly_order=int(_pick(args.poly_order, "poly_order", default=2)),
        fcutoff_hz=float(_pick(args.fcutoff_hz, "fcutoff_hz", "f_cutoff", default=8.0)),
        max_gap_sec=float(_pick(args.max_gap_sec, "max_gap_sec", default=0.25)),
        max_jump_m=float(_pick(args.max_jump_m, "max_jump_m", default=0.35)),
        acc_cutoff_hz=float(_pick(args.acc_cutoff_hz, "acc_cutoff_hz", default=-1.0)),
        acc_max_norm=None if amax_raw is None else float(amax_raw),
    )


def regenerate_csv(
    input_csv: Path,
    output_csv: Path,
    cfg: ZedFilterConfig,
    kp_idx: int = 7,
    mirror_params: bool = False,
) -> Path:
    """Regenerate kinematics columns from `input_csv` into `output_csv`."""
    in_resolved = input_csv.resolve()
    out_resolved = output_csv.resolve()
    if out_resolved == in_resolved:
        raise ValueError(f"Refusing to overwrite source CSV: {in_resolved}")

    df_in = pd.read_csv(in_resolved)
    df_out = run_zed_kinematics_on_dataframe(df_in, cfg)

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_resolved, index=False)

    # Verify PoseReader loads the regenerated file cleanly.
    reader = PoseReader(str(out_resolved))
    total_t = reader.getTotalTime()
    sample_t = min(max(0.5 * total_t, 0.0), total_t)
    pos_s, vel_s, acc_s = reader.getHumanPose(sample_t)

    print(f"Input : {in_resolved}")
    print(f"Output: {out_resolved}")
    print(f"Filter: {cfg.label()}")
    print(
        f"PoseReader OK: n_keypoints={reader.n_keypoints}, total_time={total_t:.2f}s, "
        f"sample shapes=({pos_s.shape}, {vel_s.shape}, {acc_s.shape})"
    )

    if mirror_params:
        root = get_package_root()
        mirror_dir = root / "cbf_python_params" / "skeleton_vectors"
        mirror_dir.mkdir(parents=True, exist_ok=True)
        mirror_path = mirror_dir / out_resolved.name
        if mirror_path.resolve() != out_resolved:
            shutil.copy2(out_resolved, mirror_path)
            print(f"Mirrored to: {mirror_path}")

    s_before = _summarize_kp(df_in, kp_idx)
    s_after = _summarize_kp(df_out, kp_idx)
    print(f"\nKeypoint {kp_idx:02d} summary (all finite samples):")
    print(
        f"  BEFORE: ||v|| med/P95/max = {s_before['v_med']:.3f}/{s_before['v_p95']:.3f}/{s_before['v_max']:.3f} m/s | "
        f"||a|| med/P95/max = {s_before['a_med']:.3f}/{s_before['a_p95']:.3f}/{s_before['a_max']:.3f} m/s^2"
    )
    print(
        f"  AFTER : ||v|| med/P95/max = {s_after['v_med']:.3f}/{s_after['v_p95']:.3f}/{s_after['v_max']:.3f} m/s | "
        f"||a|| med/P95/max = {s_after['a_med']:.3f}/{s_after['a_p95']:.3f}/{s_after['a_max']:.3f} m/s^2"
    )

    ctrl_yaml = _load_ctrl_yaml_for_calib()
    c_before = compute_uncertainty_calibration(in_resolved, kp_idx, ctrl_yaml)
    c_after = compute_uncertainty_calibration(out_resolved, kp_idx, ctrl_yaml)
    if c_before is not None and c_after is not None:
        print(f"\nUncertainty calibration (keypoint {kp_idx:02d}):")
        for tag, c in (("BEFORE", c_before), ("AFTER ", c_after)):
            sp, sv, sa = c["fit_params"]
            cov_y = c["cov_yaml"]
            cov_f = c["cov_fit"]
            print(
                f"  {tag}: step1=({c['step1_sigma_p']:.4f}, {c['step1_sigma_v']:.4f}, {c['step1_sigma_a']:.4f}) | "
                f"fit99=({sp:.4f}, {sv:.4f}, {sa:.4f}) | static_m={c['static_margin_fit']:.3f}m | "
                f"cov_yaml@min/max={cov_y.min():.1f}/{cov_y.max():.1f}% | "
                f"cov_fit@min/max={cov_f.min():.1f}/{cov_f.max():.1f}%"
            )

    return out_resolved


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = get_package_root()

    if args.input_csv is None:
        input_csv = find_latest_blind_human_csv(root / "cbf_python" / "skeleton_vectors")
    else:
        input_csv = resolve_path(args.input_csv)

    cfg = _build_filter_config(args)
    if args.output_csv is None:
        output_csv = input_csv.parent / f"{input_csv.stem}_regen_{cfg.filename_tag()}.csv"
    else:
        output_csv = Path(args.output_csv)
        if not output_csv.is_absolute():
            output_csv = Path.cwd() / output_csv

    regenerate_csv(
        input_csv=input_csv,
        output_csv=output_csv,
        cfg=cfg,
        kp_idx=int(args.kp),
        mirror_params=bool(args.mirror_params),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
