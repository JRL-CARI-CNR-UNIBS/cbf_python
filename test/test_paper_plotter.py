"""Tests for IEEE T-ASE standalone figure and Overleaf LaTeX table generator."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from cbf_python.experiments.hri_logger_node import HriLoggerNode, format_run_dirname
from cbf_python.scripts.generate_paper_plots_and_tables import (
    compute_uncertainty_calibration,
    generate_all,
    main as plotter_main,
)
from cbf_python.utils.hri_data_logger import (
    EVENT_CSV_HEADER,
    cbf_results_header,
    commanded_joints_header,
    ctrl_status_header,
    human_positions_header,
    joint_states_header,
    reference_trajectory_header,
)
from cbf_python.utils.waypoint_task_manager import EPISODE_CSV_HEADER


def _write_synthetic_run(
    root: Path,
    exp: str,
    controller: str,
    *,
    use_bridge: bool,
    cbf_mode: str = "predictive",
    unc_mode: str = "dynamic",
    ssm_meas: bool = False,
    n_steps: int = 120,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    tag = f"{exp}_{controller}_{cbf_mode}_{unc_mode}_{'live' if use_bridge else 'sim'}_{seed}"
    folder = root / tag
    folder.mkdir(parents=True, exist_ok=True)

    meta = {
        "experiment": exp,
        "controller": controller,
        "cbf_mode": cbf_mode,
        "cbf_uncertainty_mode": unc_mode,
        "ssm_use_measured_velocity": ssm_meas,
        "use_bridge": use_bridge,
        "C_0": 0.10,
        "beta": 2.326,
        "T_f_bar": 0.30,
        "sigma_p": 0.015,
        "sigma_v": 0.045,
        "sigma_a": 0.20,
        "Tr": 0.15,
        "a_s": 2.5,
    }
    (folder / "run_metadata.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")

    t = np.linspace(0.0, 6.0, n_steps)
    rt = 1700000000.0 + t
    d_true = 0.28 + 0.18 * np.sin(1.2 * t) + rng.normal(0.0, 0.005, n_steps)
    if controller == "nominal":
        d_true[40:55] = -0.02
    margin = 0.03 + 0.06 * (0.5 + 0.5 * np.sin(0.9 * t))
    h_min = d_true - 0.10 - 0.05 * np.maximum(0.0, -np.cos(1.2 * t))
    vr = -0.35 * np.cos(1.2 * t)
    vh = 0.25 * np.sin(1.0 * t)
    ah = 0.4 * np.cos(1.0 * t)
    tau_star = np.clip(0.15 + 0.10 * np.sin(0.7 * t), 0.002, 0.30)
    tau_bid = rng.integers(0, 5, size=n_steps)
    cbf_act = ((d_true - 0.10) < (margin + 0.05)).astype(float)
    status = np.zeros(n_steps)
    if exp == "exp2d_redirection" and controller == "optimal":
        status[55:60] = 1.0
        status[60:72] = 2.0

    cbf_rows = np.column_stack([
        t, rt, h_min, d_true - 0.02, d_true, margin, tau_star, tau_bid,
        0.02 * np.abs(np.sin(t)), 0.015 * np.abs(np.sin(t)),
        0.4 + 0.7 * (status == 2.0),
        0.30 + 0.05 * np.cos(t), -0.5 + 0.8 * (t / 6.0), 1.33 + 0.02 * np.sin(t),
        0.05 * np.sin(t), 0.13 * np.ones(n_steps), 0.01 * np.cos(t),
        vr, vh, ah,
        np.clip(0.85 - 0.4 * cbf_act, 0.05, 1.0),
        cbf_act, cbf_act * 1.5,
        rng.integers(0, 3, size=n_steps),
        rng.integers(0, 12, size=n_steps),
        np.clip(0.25 + rng.normal(0.0, 0.06, n_steps), 0.05, 1.2),
        np.clip(0.55 + rng.normal(0.0, 0.12, n_steps), 0.15, 2.2),
        np.zeros(n_steps),
    ])
    pd.DataFrame(cbf_rows, columns=cbf_results_header()).to_csv(folder / "cbf_results_000.csv", index=False)

    pd.DataFrame(np.column_stack([t, rt, status]), columns=ctrl_status_header()).to_csv(
        folder / "ctrl_status_000.csv", index=False
    )

    j_data = np.zeros((n_steps, 1 + 18))
    j_data[:, 0] = rt
    for j in range(6):
        j_data[:, 1 + 3 * j] = 0.2 * np.sin(t + j)
        j_data[:, 2 + 3 * j] = 0.2 * np.cos(t + j)
        j_data[:, 3 + 3 * j] = rng.normal(0.0, 0.8 if controller == "optimal" else 1.6, n_steps)
    pd.DataFrame(j_data, columns=commanded_joints_header(6)).to_csv(folder / "commanded_joints_000.csv", index=False)
    pd.DataFrame(j_data, columns=joint_states_header(6)).to_csv(folder / "joint_states_000.csv", index=False)
    pd.DataFrame(j_data, columns=reference_trajectory_header(6)).to_csv(folder / "reference_trajectory_000.csv", index=False)

    hum = np.full((n_steps, 2 + 60), np.nan)
    hum[:, 0] = t
    hum[:, 1] = rt
    hum[:, 2 + 7 * 3] = 0.55 - 0.2 * np.sin(t)
    hum[:, 2 + 7 * 3 + 1] = -0.1 + 0.15 * np.cos(t)
    hum[:, 2 + 7 * 3 + 2] = 1.35
    pd.DataFrame(hum, columns=human_positions_header(20)).to_csv(folder / "human_positions_000.csv", index=False)

    ep_rows = []
    for i, cls in enumerate(("disjoint", "crossing", "opposing", "shared")):
        ep_rows.append({
            "episode_id": i + 1,
            "experiment": exp,
            "scenario_class": cls,
            "P_r_start": "P1",
            "P_r_goal": "P6" if cls != "shared" else "P3",
            "P_h_goal": "P3",
            "T_nom_s": 3.0,
            "T_actual_s": 3.0 + (0.2 if controller == "optimal" else 0.9) * (i + 1),
            "time_ratio": round(1.0 + (0.07 if controller == "optimal" else 0.30) * (i + 1), 3),
            "h_min_m": 0.05 if controller != "nominal" else -0.04,
            "d_true_min_m": 0.16 if controller != "nominal" else -0.02,
            "min_scaling": 0.45,
            "max_eps_rad": 0.0,
            "max_tube_ratio": 0.82,
            "cbf_active_pct": 18.0,
            "unfeasible_steps": 0,
            "outcome": "SHARED_GOAL_YIELD" if cls == "shared" else "COMPLETED",
        })
    pd.DataFrame(ep_rows, columns=EPISODE_CSV_HEADER).to_csv(folder / "episodes_summary_000.csv", index=False)

    ev_rows = [{
        "time": 2.4,
        "ros_time": 1700000002.4,
        "event_type": "REDIRECTION_TRIGGER" if exp == "exp2d_redirection" else "EXPERIMENT_START",
        "r_start": "P1",
        "r_goal": "P6",
        "h_goal": "P3",
        "human_phase": "REACH",
        "detail": "test",
    }]
    pd.DataFrame(ev_rows, columns=EVENT_CSV_HEADER).to_csv(folder / "events_000.csv", index=False)
    return folder


def test_generate_all_standalone_plots_and_latex_tables(tmp_path):
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "paper_out"

    # Exp 1 (all 7 modes)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "optimal", use_bridge=False, unc_mode="dynamic", seed=1)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "ssm_cbf", use_bridge=False, cbf_mode="ssm_cbf", seed=2)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "ssm_meas_vel", use_bridge=False, ssm_meas=True, seed=3)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "ssm", use_bridge=False, ssm_meas=False, seed=4)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "optimal", use_bridge=False, unc_mode="none", seed=5)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "optimal", use_bridge=False, unc_mode="static", seed=6)
    _write_synthetic_run(res_dir, "exp1_blind_replay", "nominal", use_bridge=False, seed=7)

    # Exp 2A-2D & Exp 3 (live)
    for exp in ("exp2a_disjoint", "exp2b_crossing", "exp2c_intrusion", "exp2d_redirection", "exp3_stratified_live"):
        _write_synthetic_run(res_dir, exp, "optimal", use_bridge=True, unc_mode="dynamic", seed=10)
        _write_synthetic_run(res_dir, exp, "ssm_cbf", use_bridge=True, cbf_mode="ssm_cbf", seed=11)
        _write_synthetic_run(res_dir, exp, "ssm_meas_vel", use_bridge=True, ssm_meas=True, seed=12)

    # Verify zero multi-panel subplots are ever created
    orig_subplots = plt.subplots

    def _single_plot_only(*args, **kwargs):
        nrows = args[0] if len(args) >= 1 else kwargs.get("nrows", 1)
        ncols = args[1] if len(args) >= 2 else kwargs.get("ncols", 1)
        assert nrows == 1 and ncols == 1, f"Expected standalone single plot, got ({nrows}, {ncols})"
        return orig_subplots(*args, **kwargs)

    with patch("cbf_python.scripts.generate_paper_plots_and_tables.plt.subplots", side_effect=_single_plot_only):
        out = generate_all(
            results_dir=res_dir,
            output_dir=out_dir,
            config_file="hri_validation_program.yaml",
            blind_human_csv=None,
            use_tex=False,
        )

    expected_pdfs_by_section = {
        "Section_V-C": [
            "fig_exp1_speed_vs_distance.pdf",
            "fig_exp1_ablation_throughput_vs_clearance.pdf",
        ],
        "Section_V-D": [
            "fig_exp2d_distance_and_margin.pdf",
            "fig_exp2d_distance_and_margin_zoom.pdf",
            "fig_exp2d_kinematics_and_tau.pdf",
            "fig_exp2d_kinematics_and_tau_zoom.pdf",
            "fig_exp2d_control_scaling_tube.pdf",
            "fig_exp2d_control_scaling_tube_zoom.pdf",
            "fig_exp2d_actuator_effort.pdf",
            "fig_exp2b_xy_trajectory_proposed.pdf",
            "fig_exp2b_actuator_effort.pdf",
            "fig_exp2c_shared_target_distance.pdf",
        ],
        "Section_V-E": [
            "fig_exp3_time_ratio_by_class.pdf",
            "fig_exp3_clearance_by_class.pdf",
            "fig_exp3_tracking_error_boxplot.pdf",
            "fig_exp3_actuator_effort_boxplot.pdf",
        ],
        "Section_V-F": [
            "fig_realtime_solve_time_cdf.pdf",
        ],
    }
    for sec_folder, names in expected_pdfs_by_section.items():
        for name in names:
            p = out_dir / sec_folder / name
            assert p.exists() and p.stat().st_size > 1000, f"Missing or empty PDF: {p}"

    expected_tables = [
        ("V-A", "Section_V-A", "table_I_params.txt", "tab:params"),
        ("V-B", "Section_V-B", "table_II_calibration.txt", "tab:calibration"),
        ("V-C", "Section_V-C", "table_III_exp1.txt", "tab:exp1"),
        ("V-D", "Section_V-D", "table_IV_exp2.txt", "tab:exp2"),
        ("V-E", "Section_V-E", "table_V_exp3.txt", "tab:exp3"),
        ("V-F", "Section_V-F", "table_VI_timing.txt", "tab:timing"),
    ]
    for sec_key, sec_folder, fname, lbl in expected_tables:
        tp = out["table_paths"][sec_key]
        assert tp == out_dir / sec_folder / fname
        assert tp.exists(), f"Missing table file: {tp}"
        txt = tp.read_text(encoding="utf-8")
        assert rf"\label{{{lbl}}}" in txt
        assert txt.count(r"\begin{table") == txt.count(r"\end{table") == 1

    t1_txt = out["table_paths"]["V-A"].read_text(encoding="utf-8")
    for token in (
        r"\Delta t",
        r"\Delta d_{\mathrm{miss}}",
        r"C^{\mathrm{rob}}",
        r"\bar{v}_r",
        r"\gamma",
        r"\lambda_{\mathrm{pos}}",
        r"\lambda_{\mathrm{vel}}",
        r"\lambda_{\mathrm{scaling}}",
        r"\lambda_{\mathrm{acc}}",
        r"\ddot{\xi}_{\max}",
        r"\delta_{\mathrm{nom}}",
        r"\dot{q}_{\max}",
        r"\ddot{q}_{\max}",
    ):
        assert token in t1_txt, f"Missing {token} in table_I_params.txt"


def test_generate_all_empty_results_dir_graceful(tmp_path):
    out_dir = tmp_path / "out_empty"
    out = generate_all(
        results_dir=tmp_path / "does_not_exist",
        output_dir=out_dir,
        config_file="hri_validation_program.yaml",
        blind_human_csv=None,
        use_tex=False,
    )
    expected_tables = {
        "V-A": out_dir / "Section_V-A" / "table_I_params.txt",
        "V-B": out_dir / "Section_V-B" / "table_II_calibration.txt",
        "V-C": out_dir / "Section_V-C" / "table_III_exp1.txt",
        "V-D": out_dir / "Section_V-D" / "table_IV_exp2.txt",
        "V-E": out_dir / "Section_V-E" / "table_V_exp3.txt",
        "V-F": out_dir / "Section_V-F" / "table_VI_timing.txt",
    }
    assert out["table_paths"] == expected_tables
    for tp in expected_tables.values():
        assert tp.exists()
        txt = tp.read_text(encoding="utf-8")
        assert txt.count(r"\begin{table") == txt.count(r"\end{table") == 1


def test_plotter_cli_defaults_output_dir_to_images(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate_paper_plots_and_tables"])
    with patch("cbf_python.scripts.generate_paper_plots_and_tables.generate_all") as mock_gen:
        plotter_main()
        assert mock_gen.call_count == 1
        kwargs = mock_gen.call_args.kwargs
        assert kwargs["results_dir"] == Path("results")
        assert kwargs["output_dir"] == Path("images")
        assert kwargs["calib_sigma_p"] == pytest.approx(0.01)


def test_compute_uncertainty_calibration_fixed_sigma_p(tmp_path):
    rng = np.random.default_rng(42)
    t = np.arange(0.0, 10.0, 1.0 / 30.0)
    x = 0.3 + 0.15 * np.sin(1.8 * t) + rng.normal(0.0, 0.005, len(t))
    y = 0.2 * np.cos(1.3 * t) + rng.normal(0.0, 0.005, len(t))
    z = 1.3 + 0.05 * np.sin(0.9 * t) + rng.normal(0.0, 0.005, len(t))
    vx = 0.15 * 1.8 * np.cos(1.8 * t) + rng.normal(0.0, 0.05, len(t))
    vy = -0.2 * 1.3 * np.sin(1.3 * t) + rng.normal(0.0, 0.05, len(t))
    vz = 0.05 * 0.9 * np.cos(0.9 * t) + rng.normal(0.0, 0.05, len(t))
    ax = -0.15 * (1.8 ** 2) * np.sin(1.8 * t) + rng.normal(0.0, 0.3, len(t))
    ay = -0.2 * (1.3 ** 2) * np.cos(1.3 * t) + rng.normal(0.0, 0.3, len(t))
    az = -0.05 * (0.9 ** 2) * np.sin(0.9 * t) + rng.normal(0.0, 0.3, len(t))

    csv_path = tmp_path / "synth_human.csv"
    pd.DataFrame({
        "time": t,
        "keypoint07_x": x, "keypoint07_y": y, "keypoint07_z": z,
        "keypoint07_vel_x": vx, "keypoint07_vel_y": vy, "keypoint07_vel_z": vz,
        "keypoint07_acc_x": ax, "keypoint07_acc_y": ay, "keypoint07_acc_z": az,
    }).to_csv(csv_path, index=False)

    res = compute_uncertainty_calibration(
        csv_path, 7, {"beta": 2.326, "T_f_bar": 0.30, "sigma_p": 0.015, "sigma_v": 0.045, "sigma_a": 0.20},
        sigma_p_fixed=0.01,
    )
    assert res is not None
    sp, sv, sa = res["fit_params"]
    assert sp == pytest.approx(0.01)
    assert np.isfinite(sv) and sv >= 0.0
    assert np.isfinite(sa) and sa >= 0.0
    assert res["sigma_p_fixed"] == pytest.approx(0.01)
    assert np.all(res["cov_fit"] >= 97.5)


@pytest.mark.parametrize(
    "exp,exp_tag",
    [
        ("exp1_blind_replay", "1"),
        ("exp2a_disjoint", "2a"),
        ("exp2b_crossing", "2b"),
        ("exp2c_intrusion", "2c"),
        ("exp2d_redirection", "2d"),
        ("exp3_stratified_live", "3"),
    ],
)
@pytest.mark.parametrize(
    "ctrl_meta,expected_method",
    [
        ({"controller": "optimal", "cbf_mode": "predictive", "cbf_uncertainty_mode": "dynamic"}, "proposed"),
        ({"controller": "optimal", "cbf_mode": "predictive", "cbf_uncertainty_mode": "none"}, "pred_cbf_no_unc"),
        ({"controller": "optimal", "cbf_mode": "predictive", "cbf_uncertainty_mode": "static"}, "pred_cbf_static"),
        ({"controller": "ssm_cbf", "cbf_mode": "ssm_cbf"}, "ssm_cbf"),
        ({"controller": "optimal", "cbf_mode": "ssm_cbf"}, "ssm_cbf"),
        ({"controller": "ssm_cbf_fixed", "cbf_mode": "ssm_cbf_fixed"}, "ssm_cbf_fixed"),
        ({"controller": "optimal", "cbf_mode": "ssm_cbf_fixed"}, "ssm_cbf_fixed"),
        ({"controller": "ssm_meas_vel", "ssm_use_measured_velocity": True, "cbf_mode": "ssm_cbf"}, "ssm_meas_vel"),
        ({"controller": "ssm", "ssm_use_measured_velocity": True}, "ssm_meas_vel"),
        ({"controller": "ssm", "ssm_use_measured_velocity": False, "cbf_mode": "ssm_cbf"}, "ssm_fixed"),
        ({"controller": "nominal", "cbf_mode": "ssm_cbf"}, "nominal"),
    ],
)
def test_format_run_dirname_all_experiments_and_methods(exp, exp_tag, ctrl_meta, expected_method):
    meta = {"experiment": exp, **ctrl_meta}
    assert format_run_dirname(meta, "20261225_143012") == f"experiment_{exp_tag}_{expected_method}_20261225_143012"


def test_format_run_dirname_fallback():
    assert format_run_dirname({}, "20261225_143012") == "experiment_unknown_unknown_20261225_143012"


def test_hri_logger_node_creates_standardized_run_folder(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    rclpy.init()
    node = HriLoggerNode(output_dir=tmp_path)
    try:
        node._pending_meta = {
            "experiment": "exp2d_redirection",
            "controller": "optimal",
            "cbf_mode": "predictive",
            "cbf_uncertainty_mode": "dynamic",
            "use_bridge": True,
        }
        node._open_run_files()
        run_dir = node._run_dir
        assert run_dir is not None
        assert run_dir.parent == tmp_path
        assert run_dir.name.startswith("experiment_2d_proposed_")
        assert (run_dir / "run_metadata.yaml").exists()
        assert len(list(run_dir.glob("*.csv"))) == 8
    finally:
        node.close_run_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_hri_logger_node_clears_metadata_and_handles_out_of_order_start(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from std_msgs.msg import Bool, String

    if not rclpy.ok():
        rclpy.init()
    node = HriLoggerNode(output_dir=tmp_path, metadata_wait_timeout_s=5.0)
    try:
        # Run 1: metadata arrives before test_start=True
        meta1 = {
            "experiment": "exp1_blind_replay",
            "controller": "optimal",
            "cbf_mode": "predictive",
            "cbf_uncertainty_mode": "dynamic",
            "run_id": "run-1",
        }
        node._on_metadata(String(data=json.dumps(meta1)))
        node._on_test_start(Bool(data=True))
        dir1 = node._run_dir
        assert dir1 is not None
        assert dir1.name.startswith("experiment_1_proposed_")
        assert node._active is True

        # Stop Run 1 -> stale metadata must be purged
        node._on_test_start(Bool(data=False))
        assert node._active is False
        assert node._pending_meta == {}
        assert node._has_fresh_meta is False

        # Stale TRANSIENT_LOCAL replay of run-1 metadata must be ignored
        node._on_metadata(String(data=json.dumps(meta1)))
        assert node._pending_meta == {}
        assert node._has_fresh_meta is False

        # Run 2 (out-of-order): test_start=True arrives BEFORE metadata
        node._on_test_start(Bool(data=True))
        assert node._active is False
        assert node._awaiting_metadata is True
        assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1

        meta2 = {
            "experiment": "exp1_blind_replay",
            "controller": "ssm_cbf",
            "cbf_mode": "ssm_cbf",
            "cbf_uncertainty_mode": "dynamic",
            "run_id": "run-2",
        }
        node._on_metadata(String(data=json.dumps(meta2)))
        dir2 = node._run_dir
        assert node._active is True
        assert node._awaiting_metadata is False
        assert dir2 is not None
        assert dir2.name.startswith("experiment_1_ssm_cbf_")
        loaded_meta2 = yaml.safe_load((dir2 / "run_metadata.yaml").read_text(encoding="utf-8"))
        assert loaded_meta2["controller"] == "ssm_cbf"
        assert loaded_meta2["run_id"] == "run-2"

        node._on_test_start(Bool(data=False))
        assert node._pending_meta == {}
    finally:
        node.close_run_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_hri_logger_node_legacy_start_without_metadata_timeout(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from std_msgs.msg import Bool

    if not rclpy.ok():
        rclpy.init()
    node = HriLoggerNode(output_dir=tmp_path, metadata_wait_timeout_s=0.05)
    try:
        node._on_test_start(Bool(data=True))
        assert node._active is False
        assert node._awaiting_metadata is True
        node._on_metadata_wait_timeout()
        assert node._active is True
        assert node._awaiting_metadata is False
        assert node._run_dir is not None
        assert node._run_dir.name.startswith("experiment_unknown_unknown_")
    finally:
        node.close_run_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
