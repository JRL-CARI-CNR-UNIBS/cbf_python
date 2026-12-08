"""Tests for the GPR Optuna multi-scenario grid optimization and dataset builder pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from cbf_python.controllers.base_optimal_controller import ControllerConfig
from cbf_python.controllers.kernels.ssm_cbf_acc import h_and_jacobian_numba
from cbf_python.optimization import run_optimization_gpr
from cbf_python.scripts import build_gpr_dataset
from cbf_python.utils.config_loader import load_yaml, populate_controller_config
from cbf_python.utils.obstacle_generators import compute_required_d


@pytest.mark.parametrize("h_target", [-0.04, 0.0, 0.22])
@pytest.mark.parametrize("v_h", [-0.4, 0.0, 0.8])
def test_compute_required_d_inverts_h_and_jacobian(h_target, v_h):
    """Verify compute_required_d exactly inverts h_and_jacobian_numba with tc=0.002."""
    v_r = -0.70
    a_h = 0.0
    Tr = 0.15
    a_s = 2.5
    C = 0.10
    tc = 0.002

    d_req = compute_required_d(h=h_target, v_r=v_r, v_h=v_h, a_h=a_h, Tr=Tr, a_s=a_s, C=C, tc=tc)
    h_eval, _ = h_and_jacobian_numba(d_req, v_r, v_h, a_h, Tr, a_s, C, 1e-12, tc)
    assert h_eval == pytest.approx(h_target, abs=1e-6)


def test_all_configs_soft_tube_false_and_unified_confidence():
    """Verify use_soft_tube is false and confidence parameters are unified across all YAML configs."""
    defaults = load_yaml("controller_defaults.yaml")
    run_common = load_yaml("run.yaml")["common"]["controller"]
    opt_ctrl = load_yaml("optimization.yaml")["controller"]
    gpr_ctrl = load_yaml("optimization_gpr.yaml")["controller"]
    hri_ctrl = load_yaml("hri_validation_program.yaml")["controller"]

    expected_links = ["forearm_link", "wrist_1_link", "wrist_2_link", "tool0"]

    for name, cfg_dict in [
        ("controller_defaults.yaml", defaults),
        ("run.yaml", run_common),
        ("optimization.yaml", opt_ctrl),
        ("optimization_gpr.yaml", gpr_ctrl),
        ("hri_validation_program.yaml", hri_ctrl),
    ]:
        assert cfg_dict.get("use_soft_tube") is False, f"{name} must have use_soft_tube=false"
        assert cfg_dict.get("beta") == pytest.approx(2.326), f"{name} beta mismatch"
        assert cfg_dict.get("sigma_p") == pytest.approx(0.015), f"{name} sigma_p mismatch"
        assert cfg_dict.get("sigma_v") == pytest.approx(0.045), f"{name} sigma_v mismatch"
        assert cfg_dict.get("sigma_a") == pytest.approx(0.20), f"{name} sigma_a mismatch"
        assert cfg_dict.get("robot_links") == expected_links, f"{name} robot_links mismatch"


def test_run_multi_scenario_slice_calibration_and_horizon():
    """Verify 4-scenario 0.50s ensemble calibrates both h_target and v_rel_target across all postures."""
    base_defaults = load_yaml("controller_defaults.yaml")
    opt_cfg = load_yaml("optimization_gpr.yaml")
    cfg = ControllerConfig(Tc=0.002)
    populate_controller_config(cfg, {"use_soft_tube": False, **base_defaults, **opt_cfg.get("controller", {})})

    assert cfg.use_soft_tube is False
    assert cfg.use_capsules is True

    h_target = 0.15
    v_rel_target = -0.50
    res = run_optimization_gpr.run_multi_scenario_slice(
        cfg=cfg,
        h_target=h_target,
        v_rel_target=v_rel_target,
        scenarios=opt_cfg["episode"]["scenarios"],
        duration=float(opt_cfg["episode"]["duration"]),
        alpha_cart_error=float(opt_cfg["episode"]["alpha_cart_error"]),
    )

    assert res["failed"] is False
    assert res["n_scenarios"] == 4
    assert res["h_initial_err_max"] < 1e-3
    assert res["v_rel_initial_err_max"] < 1e-2
    assert res["normalized_jerk"] >= 0.0
    assert isinstance(res["unfeasible_count"], int)
    assert res["unfeasible_count"] >= 0


def test_end_to_end_gpr_optimization_and_dataset_builder(tmp_path: Path):
    """Run a 2-cell x 2-trial Optuna SQLite smoke test and build GPR datasets in hard & smooth modes."""
    db_path = tmp_path / "gpr_smoke.db"
    opt_yaml = tmp_path / "opt_gpr_smoke.yaml"
    builder_yaml = tmp_path / "builder_smoke.yaml"
    out_hard_csv = tmp_path / "gpr_hard.csv"
    out_smooth_csv = tmp_path / "gpr_smooth.csv"

    base_opt = load_yaml("optimization_gpr.yaml")
    base_opt["database"] = {
        "url": "",
        "use_sqlite_fallback": True,
        "sqlite_path": str(db_path),
    }
    base_opt["study"]["name_prefix"] = "gpr_slice_smoke"
    base_opt["study"]["n_trials"] = 2
    base_opt["study"]["n_jobs"] = 1
    base_opt["episode"]["duration"] = 0.10
    base_opt["episode"]["scenarios"] = base_opt["episode"]["scenarios"][:2]
    base_opt["grid"] = {
        "h_values": [0.06, 0.32],
        "v_rel_values": [-0.5],
    }
    opt_yaml.write_text(yaml.safe_dump(base_opt), encoding="utf-8")

    run_optimization_gpr.main(argv=["--config", str(opt_yaml), "--sqlite"])

    base_builder = load_yaml("dataset_builder.yaml")
    base_builder["database"] = {
        "use_sqlite": True,
        "sqlite_path": str(db_path),
        "url": "",
        "study_prefix": "gpr_slice_smoke",
    }
    base_builder["grid_selection"]["min_h"] = -1.0
    base_builder["grid_selection"]["max_h"] = 2.0
    base_builder["grid_selection"]["min_v_rel"] = -2.0
    base_builder["grid_selection"]["max_v_rel"] = 2.0
    builder_yaml.write_text(yaml.safe_dump(base_builder), encoding="utf-8")

    # Hard switching mode via --mode hard
    build_gpr_dataset.main(argv=["--config", str(builder_yaml), "--output", str(out_hard_csv), "--mode", "hard"])
    df_hard = pd.read_csv(out_hard_csv)
    assert len(df_hard) == 2
    for col in [
        "study_name",
        "h_target",
        "v_rel_target",
        "lambda_pos",
        "lambda_vel",
        "lambda_acc",
        "lambda_scaling",
        "gamma",
        "delta_deg",
        "metric_performance",
        "metric_safety_index_min",
        "metric_normalized_jerk",
        "metric_tv_cart",
        "metric_unfeasible_count",
        "log_lambda_pos",
        "log_lambda_vel",
        "log_lambda_acc",
        "log_lambda_scaling",
        "log_gamma",
    ]:
        assert col in df_hard.columns
    assert df_hard["delta_deg"].notna().all()
    assert np.allclose(df_hard["delta_deg"].to_numpy(), 4.5)
    assert np.allclose(df_hard["v_rel_target"].to_numpy(), -0.5)
    assert df_hard["metric_normalized_jerk"].notna().all()

    # Smooth switching mode via --mode smooth
    build_gpr_dataset.main(argv=["--config", str(builder_yaml), "--output", str(out_smooth_csv), "--mode", "smooth"])
    df_smooth = pd.read_csv(out_smooth_csv)
    assert len(df_smooth) == 2
    assert np.allclose(df_smooth["v_rel_target"].to_numpy(), -0.5)
    assert df_smooth["metric_normalized_jerk"].notna().all()


def test_select_lexicographic_trial_legacy_tv_cart_and_outlier_filtering():
    """Verify backward compatibility with legacy values_tv_cart studies and penalty filtering."""
    df_legacy = pd.DataFrame(
        [
            {
                "values_performance": -10.0,
                "values_safety_index_min": -10.0,
                "values_tv_cart": 1000.0,
                "user_attrs_unfeasible_count": 1000,
                "params_lambda_pos": 100.0,
            },
            {
                "values_performance": 0.85,
                "values_safety_index_min": 0.12,
                "values_tv_cart": 8.0,
                "user_attrs_unfeasible_count": 2,
                "params_lambda_pos": 1500.0,
            },
            {
                "values_performance": 0.90,
                "values_safety_index_min": 0.05,
                "values_tv_cart": 15.0,
                "user_attrs_unfeasible_count": 5,
                "params_lambda_pos": 2500.0,
            },
        ]
    )
    lex_cfg = load_yaml("dataset_builder.yaml")["lexicographic"]

    lex_cfg_hard = {**lex_cfg, "hard_switching": True}
    best_prox = build_gpr_dataset.select_lexicographic_trial(df_legacy, h_target=0.05, lex_cfg=lex_cfg_hard)
    assert best_prox["params_lambda_pos"] == 1500.0

    lex_cfg_smooth = {**lex_cfg, "hard_switching": False}
    best_smooth = build_gpr_dataset.select_lexicographic_trial(df_legacy, h_target=0.35, lex_cfg=lex_cfg_smooth)
    assert best_smooth["values_performance"] > -9.9
