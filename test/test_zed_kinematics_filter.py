"""Tests for offline ZED skeleton kinematics filter, sweep comparison, and regeneration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cbf_python.bridges.human_pose_reader import PoseReader
from cbf_python.scripts.compare_zed_kinematics_filter import (
    expand_filter_configs,
    run_comparison,
)
from cbf_python.scripts.regenerate_blind_human_kinematics import regenerate_csv
from cbf_python.utils.zed_kinematics_filter import (
    ZedFilterConfig,
    detect_keypoint_ids,
    run_zed_kinematics_on_trajectory,
)


def _make_synthetic_df(n_frames: int = 120, dt: float = 1.0 / 30.0) -> pd.DataFrame:
    ts = np.arange(n_frames, dtype=np.float64) * dt
    data = {"time": ts, "is_world_frame": np.ones(n_frames, dtype=int)}
    for kp in (0, 7):
        x = 0.5 + 0.3 * np.sin(2.0 * np.pi * 0.4 * ts + 0.1 * kp)
        y = 1.0 + 0.2 * np.cos(2.0 * np.pi * 0.3 * ts)
        z = 1.2 + 0.05 * ts
        data[f"keypoint{kp:02d}_x"] = x
        data[f"keypoint{kp:02d}_y"] = y
        data[f"keypoint{kp:02d}_z"] = z
        data[f"keypoint{kp:02d}_vel_x"] = np.zeros(n_frames)
        data[f"keypoint{kp:02d}_vel_y"] = np.zeros(n_frames)
        data[f"keypoint{kp:02d}_vel_z"] = np.zeros(n_frames)
        data[f"keypoint{kp:02d}_acc_x"] = np.zeros(n_frames)
        data[f"keypoint{kp:02d}_acc_y"] = np.zeros(n_frames)
        data[f"keypoint{kp:02d}_acc_z"] = np.zeros(n_frames)
    return pd.DataFrame(data)


def test_exact_quadratic_derivative_recovery():
    ts = np.linspace(0.0, 2.0, 61)
    p0 = np.array([1.0, -0.5, 2.0])
    v0 = np.array([0.4, -0.2, 0.1])
    a0 = np.array([0.8, 0.3, -0.5])
    pos = p0 + ts[:, None] * v0 + 0.5 * (ts[:, None] ** 2) * a0

    cfg = ZedFilterConfig(window_size=7, poly_order=2, fcutoff_hz=-1.0)
    vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)

    # First two samples are warmup (< poly_order + 1).
    assert np.allclose(vel[:2], 0.0)
    assert np.allclose(acc[:2], 0.0)

    expected_vel = v0 + ts[:, None] * a0
    np.testing.assert_allclose(vel[2:], expected_vel[2:], atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(acc[2:], np.broadcast_to(a0, acc[2:].shape), atol=1e-6, rtol=1e-5)


def test_jump_gap_and_invalid_resets():
    dt = 1.0 / 30.0
    ts = np.arange(30, dtype=np.float64) * dt
    pos = np.column_stack([0.2 * ts, np.ones_like(ts), np.full_like(ts, 1.5)])

    # Inject a jump at idx 10, a NaN at idx 18, and a time gap at idx 24.
    pos[10:] += np.array([1.0, 0.0, 0.0])
    pos[18] = np.nan
    pos[20] = np.array([0.0, 0.0, 0.0])
    ts[24:] += 0.5

    cfg = ZedFilterConfig(window_size=7, poly_order=2, fcutoff_hz=8.0, max_gap_sec=0.25, max_jump_m=0.35)
    vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)

    # Immediately after jump reset, history must rebuild for poly_order + 1 = 3 samples.
    assert np.allclose(vel[10:12], 0.0)
    assert np.allclose(acc[10:12], 0.0)
    assert np.allclose(vel[18], 0.0)
    assert np.allclose(vel[20], 0.0)
    # After gap reset at idx 24, history must rebuild again.
    assert np.allclose(vel[24:26], 0.0)
    assert np.allclose(acc[24:26], 0.0)
    assert np.linalg.norm(vel[-1]) > 0.05


def test_optional_acc_filter_and_clamp():
    ts = np.arange(40, dtype=np.float64) * (1.0 / 30.0)
    pos = np.column_stack([0.5 * 10.0 * ts ** 2, np.zeros_like(ts), np.zeros_like(ts)])
    cfg = ZedFilterConfig(
        window_size=5, poly_order=2, fcutoff_hz=-1.0,
        max_jump_m=1.0, acc_cutoff_hz=5.0, acc_max_norm=3.0,
    )
    _, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)
    norms = np.linalg.norm(acc[2:], axis=1)
    assert np.all(norms <= 3.0 + 1e-9)
    assert np.isclose(norms[-1], 3.0, atol=1e-6)


def test_expand_filter_configs_zip_grid_and_error():
    zipped = expand_filter_configs({
        "sweep_mode": "zip",
        "window_size": [25, 11, 7],
        "poly_order": [2],
        "f_cutoff": [35.0, 8.0, 5.0],
    })
    assert len(zipped) == 3
    assert [(c.window_size, c.poly_order, c.fcutoff_hz) for c in zipped] == [
        (25, 2, 35.0),
        (11, 2, 8.0),
        (7, 2, 5.0),
    ]

    gridded = expand_filter_configs({
        "sweep_mode": "grid",
        "window_size": [11, 7],
        "poly_order": [2],
        "f_cutoff": [8.0, 5.0],
    })
    assert len(gridded) == 4

    with pytest.raises(ValueError, match="Mismatched"):
        expand_filter_configs({
            "sweep_mode": "zip",
            "window_size": [25, 11, 7],
            "f_cutoff": [35.0, 8.0],
        })


def test_compare_script_writes_figures(tmp_path: Path):
    df = _make_synthetic_df()
    csv_path = tmp_path / "synthetic.csv"
    df.to_csv(csv_path, index=False)

    sweep_cfg = {
        "sweep_mode": "zip",
        "window_size": [15, 7],
        "poly_order": [2],
        "f_cutoff": [35.0, 8.0],
        "reference_butter_hz": 4.0,
    }
    out_dir = tmp_path / "plots"
    rows, paths = run_comparison(csv_path, sweep_cfg, kp_idx=7, output_dir=out_dir, t_window=(0.5, 3.0))

    assert len(rows) == 2
    assert len(paths) == 2
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 10_000


def test_regenerate_preserves_columns_and_posereader_loads(tmp_path: Path):
    df = _make_synthetic_df()
    in_csv = tmp_path / "blind_human_20261228_000000.csv"
    out_csv = tmp_path / "blind_human_20261228_000000_regen_w7_p2_fc8.csv"
    df.to_csv(in_csv, index=False)

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        regenerate_csv(in_csv, in_csv, ZedFilterConfig(window_size=7, fcutoff_hz=8.0))

    cfg = ZedFilterConfig(window_size=7, poly_order=2, fcutoff_hz=8.0)
    regenerate_csv(in_csv, out_csv, cfg, kp_idx=7)

    df_out = pd.read_csv(out_csv)
    assert list(df_out.columns) == list(df.columns)
    assert detect_keypoint_ids(list(df_out.columns)) == [0, 7]
    df_in_disk = pd.read_csv(in_csv)
    for col in ("time", "is_world_frame", "keypoint00_x", "keypoint07_x", "keypoint07_y", "keypoint07_z"):
        np.testing.assert_allclose(df_out[col].to_numpy(), df_in_disk[col].to_numpy(), atol=1e-12, rtol=1e-12)
    assert np.linalg.norm(df_out[["keypoint07_vel_x", "keypoint07_vel_y", "keypoint07_vel_z"]].to_numpy()) > 0.1

    reader = PoseReader(str(out_csv))
    assert reader.n_keypoints == 2
    pos, vel, acc = reader.getHumanPose(1.0)
    assert pos.shape == (2, 3)
    assert vel.shape == (2, 3)
    assert acc.shape == (2, 3)


def test_singer_kf_tracking_and_no_clipping():
    dt = 1.0 / 30.0
    ts = np.arange(150, dtype=np.float64) * dt
    omega = 2.0 * np.pi * 0.5
    amp = 0.6  # peak speed ~1.88 m/s, peak accel ~5.92 m/s^2 (above 3 m/s^2, unclipped)
    pos = np.column_stack([amp * np.sin(omega * ts), np.zeros_like(ts), np.ones_like(ts)])
    vel_true = np.column_stack([amp * omega * np.cos(omega * ts), np.zeros_like(ts), np.zeros_like(ts)])

    cfg = ZedFilterConfig(filter_type="kf", kf_sigma_meas=0.01, kf_sigma_a=4.0, kf_tau_a=0.08)
    assert cfg.label() == "kf(tau=0.08s, sa=4, R=0.01m)"
    assert cfg.filename_tag() == "kf_tau0p08_sa4_r0p01"

    vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)
    assert np.allclose(vel[0], 0.0)
    assert np.allclose(acc[0], 0.0)
    assert np.all(np.isfinite(vel)) and np.all(np.isfinite(acc))
    # Smooth velocity tracking and linear (unclipped) acceleration response
    assert np.corrcoef(vel[15:, 0], vel_true[15:, 0])[0, 1] > 0.98
    peak_a_1 = float(np.max(np.abs(acc[15:, 0])))
    _, acc_2 = run_zed_kinematics_on_trajectory(ts, 2.0 * pos, cfg)
    peak_a_2 = float(np.max(np.abs(acc_2[15:, 0])))
    assert peak_a_2 > 3.5
    assert np.isclose(peak_a_2 / peak_a_1, 2.0, rtol=1e-6)

    with pytest.raises(ValueError, match="Unsupported filter_type"):
        ZedFilterConfig(filter_type="invalid")


def test_singer_kf_jump_gap_and_invalid_resets():
    dt = 1.0 / 30.0
    ts = np.arange(35, dtype=np.float64) * dt
    pos = np.column_stack([0.2 * ts, np.ones_like(ts), np.full_like(ts, 1.5)])

    # Inject a jump at idx 10, a NaN at idx 18, a zero vector at idx 20, and a time gap at idx 25.
    pos[10:] += np.array([1.0, 0.0, 0.0])
    pos[18] = np.nan
    pos[20] = np.array([0.0, 0.0, 0.0])
    ts[25:] += 0.5

    cfg = ZedFilterConfig(
        filter_type="kf", kf_sigma_meas=0.01, kf_sigma_a=4.0, kf_tau_a=0.08,
        max_gap_sec=0.25, max_jump_m=0.35,
    )
    vel, acc = run_zed_kinematics_on_trajectory(ts, pos, cfg)

    assert np.allclose(vel[10], 0.0) and np.allclose(acc[10], 0.0)
    assert np.allclose(vel[18], 0.0) and np.allclose(acc[18], 0.0)
    assert np.allclose(vel[20], 0.0) and np.allclose(acc[20], 0.0)
    assert np.allclose(vel[25], 0.0) and np.allclose(acc[25], 0.0)
    assert np.linalg.norm(vel[-1]) > 0.05


def test_expand_filter_configs_mixed_savgol_and_kf():
    zipped = expand_filter_configs({
        "sweep_mode": "zip",
        "filter_type": ["kf", "savgol"],
        "kf_sigma_meas": [0.01],
        "kf_sigma_a": [4.0],
        "kf_tau_a": [0.08],
        "window_size": [7],
        "poly_order": [2],
        "f_cutoff": [8.0],
    })
    assert len(zipped) == 2
    assert [c.filter_type for c in zipped] == ["kf", "savgol"]
    assert zipped[0].kf_tau_a == pytest.approx(0.08)
    assert zipped[1].window_size == 7

    gridded = expand_filter_configs({
        "sweep_mode": "grid",
        "filter_type": ["kf", "savgol"],
        "kf_tau_a": [0.06, 0.08],
    })
    assert len(gridded) == 4


def test_regenerate_with_kf(tmp_path: Path):
    df = _make_synthetic_df()
    in_csv = tmp_path / "blind_human_20261228_000001.csv"
    cfg = ZedFilterConfig(filter_type="kf", kf_sigma_meas=0.01, kf_sigma_a=4.0, kf_tau_a=0.08)
    out_csv = tmp_path / f"blind_human_20261228_000001_regen_{cfg.filename_tag()}.csv"
    df.to_csv(in_csv, index=False)

    regenerate_csv(in_csv, out_csv, cfg, kp_idx=7)

    df_out = pd.read_csv(out_csv)
    assert list(df_out.columns) == list(df.columns)
    assert np.all(np.isfinite(df_out[["keypoint07_acc_x", "keypoint07_acc_y", "keypoint07_acc_z"]].to_numpy()))
    assert np.linalg.norm(df_out[["keypoint07_acc_x", "keypoint07_acc_y", "keypoint07_acc_z"]].to_numpy()) > 0.5

    reader = PoseReader(str(out_csv))
    assert reader.n_keypoints == 2
    pos, vel, acc = reader.getHumanPose(1.0)
    assert pos.shape == (2, 3) and vel.shape == (2, 3) and acc.shape == (2, 3)
