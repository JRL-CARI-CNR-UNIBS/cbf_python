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

    # Verify lambda_scaling is fixed via episode.lambda_scaling and tau_exact+acc_ratio parameterization is used
    import optuna
    smoke_study = optuna.load_study(
        study_name="gpr_slice_smoke_h_p0.060_vrel_m0.50",
        storage=f"sqlite:///{db_path}",
    )
    t0 = smoke_study.trials[0]
    assert "lambda_scaling" not in t0.params
    assert "lambda_pos" not in t0.params
    assert "lambda_acc" not in t0.params
    assert "tau_exact" in t0.params
    assert "acc_ratio" in t0.params
    assert t0.user_attrs["lambda_scaling"] == pytest.approx(1.0)
    assert t0.user_attrs["is_oscillatory"] is False
    assert t0.user_attrs["damping_zeta"] == pytest.approx(1.0)
    assert t0.user_attrs["tau_exact_s"] == pytest.approx(t0.params["tau_exact"], rel=1e-6)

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
    for col in ["log_ratio_pos", "log_ratio_vel", "log_ratio_acc"]:
        assert col in df_smooth.columns

    # Coherent mode via --mode coherent (default config strategy)
    out_coherent_csv = tmp_path / "gpr_coherent.csv"
    build_gpr_dataset.main(argv=["--config", str(builder_yaml), "--output", str(out_coherent_csv), "--mode", "coherent"])
    df_coh = pd.read_csv(out_coherent_csv)
    assert len(df_coh) == 2
    for col in [
        "log_ratio_pos",
        "log_ratio_vel",
        "log_ratio_acc",
        "log_gamma",
        "h_eff",
        "w_safe",
        "cell_min_unfeasible",
        "cell_feasible",
        "safety_iqr",
        "pool_size",
        "std_log_ratio_pos",
        "std_log_ratio_vel",
        "std_log_ratio_acc",
        "std_log_gamma",
    ]:
        assert col in df_coh.columns
    assert np.allclose(df_coh["lambda_scaling"].to_numpy(), 1.0)
    assert np.allclose(df_coh["log_ratio_pos"].to_numpy(), df_coh["log_lambda_pos"].to_numpy())
    assert "tau_exact_s" in df_coh.columns
    assert df_coh["tau_exact_s"].notna().all()


def test_fixed_and_legacy_lambda_scaling_compatibility():
    """Verify build_cell_candidate_pool supports both user_attrs (fixed) and params (legacy) lambda_scaling."""
    coh_cfg = {
        "infeas_tol_abs": 2,
        "infeas_tol_rel": 0.05,
        "use_pareto_front": False,
        "safety_floor": None,
        "max_normalized_jerk": 10.0,
        "pool_epsilon": 1.0,
        "min_pool_size": 1,
    }
    df_new = pd.DataFrame(
        {
            "values_performance": [0.8, 0.9],
            "values_safety_index_min": [0.1, 0.12],
            "values_normalized_jerk": [1.0, 1.1],
            "user_attrs_unfeasible_count": [0, 0],
            "params_lambda_pos": [100.0, 200.0],
            "params_lambda_vel": [0.5, 1.0],
            "params_lambda_acc": [1e-7, 1e-6],
            "params_gamma": [2.0, 4.0],
            "user_attrs_lambda_scaling": [1.0, 1.0],
        }
    )
    pool_new = build_gpr_dataset.build_cell_candidate_pool(df_new, h_target=0.1, v_rel_target=-0.3, coh_cfg=coh_cfg)
    assert np.allclose(pool_new["Z"][:, 0], np.log10([100.0, 200.0]))

    df_legacy = df_new.drop(columns=["user_attrs_lambda_scaling"]).copy()
    df_legacy["params_lambda_scaling"] = [10.0, 10.0]
    pool_legacy = build_gpr_dataset.build_cell_candidate_pool(
        df_legacy, h_target=0.1, v_rel_target=-0.3, coh_cfg=coh_cfg
    )
    assert np.allclose(pool_legacy["Z"][:, 0], np.log10([10.0, 20.0]))


def test_unified_feasibility_band_when_umin_zero_and_positive():
    """Verify feasibility band applies for both u_min == 0 (abs tol) and u_min > 0 (rel tol)."""
    coh_cfg = {
        "infeas_tol_abs": 2,
        "infeas_tol_rel": 0.05,
        "use_pareto_front": False,
        "safety_floor": None,
        "max_normalized_jerk": 10.0,
        "pool_epsilon": 1.0,
        "min_pool_size": 1,
    }

    def _make_df(unfeas_values):
        n = len(unfeas_values)
        return pd.DataFrame(
            {
                "values_performance": [0.8] * n,
                "values_safety_index_min": [0.1] * n,
                "values_normalized_jerk": [1.0] * n,
                "user_attrs_unfeasible_count": unfeas_values,
                "params_lambda_pos": [1000.0] * n,
                "params_lambda_vel": [1.0] * n,
                "params_lambda_acc": [1e-6] * n,
                "params_lambda_scaling": [10.0] * n,
                "params_gamma": [2.0] * n,
            }
        )

    # u_min == 0 -> band is [0, 2]; trial with 3 must be excluded
    pool_zero = build_gpr_dataset.build_cell_candidate_pool(
        _make_df([0, 1, 2, 3, 10]), h_target=0.2, v_rel_target=-0.3, coh_cfg=coh_cfg
    )
    assert pool_zero["cell_feasible"] is True
    assert pool_zero["cell_min_unfeasible"] == 0
    assert set(pool_zero["pool_df"]["user_attrs_unfeasible_count"].tolist()) == {0, 1, 2}

    # u_min == 100 -> tol = max(2, 5.0) = 5.0, band is [100, 105]; trial with 106 must be excluded
    pool_pos = build_gpr_dataset.build_cell_candidate_pool(
        _make_df([100, 102, 105, 106, 120]), h_target=0.0, v_rel_target=-1.1, coh_cfg=coh_cfg
    )
    assert pool_pos["cell_feasible"] is False
    assert pool_pos["cell_min_unfeasible"] == 100
    assert set(pool_pos["pool_df"]["user_attrs_unfeasible_count"].tolist()) == {100, 102, 105}


def test_c2_empty_fallback_preserves_smoothness_gate():
    """Verify both legacy and coherent modes relax to quantile instead of dropping smoothness."""
    rows = []
    for i, jerk in enumerate([3.0, 3.2, 3.5, 4.0, 8.0, 9.5]):
        rows.append(
            {
                "values_performance": 0.5 + 0.08 * i,  # Highest-jerk trial is fastest
                "values_safety_index_min": 0.15,
                "values_normalized_jerk": jerk,
                "user_attrs_unfeasible_count": 0,
                "params_lambda_pos": 1000.0,
                "params_lambda_vel": 1.0,
                "params_lambda_acc": 1e-6,
                "params_lambda_scaling": 10.0,
                "params_gamma": 2.0,
            }
        )
    df = pd.DataFrame(rows)

    # Legacy hard proximity (max_normalized_jerk=2.5 < min jerk 3.0)
    lex_cfg = load_yaml("dataset_builder.yaml")["lexicographic"]
    best_hard = build_gpr_dataset.select_lexicographic_trial(
        df, h_target=0.05, lex_cfg={**lex_cfg, "hard_switching": True}
    )
    assert best_hard["values_normalized_jerk"] <= 4.0

    # Legacy smooth (base_max_normalized_jerk=2.0 < min jerk 3.0)
    best_smooth = build_gpr_dataset.select_lexicographic_trial(
        df, h_target=0.05, lex_cfg={**lex_cfg, "hard_switching": False}
    )
    assert best_smooth["values_normalized_jerk"] <= 4.0

    # Coherent mode (max_normalized_jerk=2.5 < min jerk 3.0 -> relaxes to q=0.30)
    coh_cfg = {
        "infeas_tol_abs": 2,
        "infeas_tol_rel": 0.05,
        "use_pareto_front": False,
        "safety_floor": 0.0,
        "max_normalized_jerk": 2.5,
        "fallback_smooth_quantile": 0.30,
        "pool_epsilon": 1.0,
        "min_pool_size": 1,
    }
    pool = build_gpr_dataset.build_cell_candidate_pool(df, h_target=0.05, v_rel_target=-0.5, coh_cfg=coh_cfg)
    assert pool["pool_df"]["values_normalized_jerk"].max() <= 3.5


def test_filter_grid_studies_pins_upper_endpoints():
    """Verify subsampling retains the upper boundary points on both h and v_rel axes."""
    coords = {f"s_{h}_{v}": (h, v) for h in [0.0, 0.1, 0.2, 0.3] for v in [-1.0, -0.5, 0.0, 0.5]}
    selected = build_gpr_dataset.filter_grid_studies(
        coords,
        {
            "min_h": -1.0,
            "max_h": 1.0,
            "min_v_rel": -2.0,
            "max_v_rel": 2.0,
            "subsample_h_step": 2,
            "subsample_v_rel_step": 2,
        },
    )
    hs = sorted(set(h for h, _ in selected.values()))
    vs = sorted(set(v for _, v in selected.values()))
    assert hs == [0.0, 0.2, 0.3]
    assert vs == [-1.0, 0.0, 0.5]


def test_spatial_coherence_smooths_flat_plateaus():
    """Verify ICM selection aligns adjacent cells across flat utility plateaus."""
    hs = [0.0, 0.1, 0.2]
    vs = [-0.5, 0.0, 0.5]
    cell_pools = {}
    for hi, h in enumerate(hs):
        for vi, v in enumerate(vs):
            # Alternate which candidate wins tiny tie-breaking noise without regularization
            if (hi, vi) in ((0, 0), (2, 2)):
                # Strong anchor cells fixed at z0 = 0.0 (corner 0,0) and 0.2 (corner 2,2)
                anchor = 0.0 if (hi, vi) == (0, 0) else 0.2
                Z = np.array([[anchor, 0.0, -5.0, 0.5]])
                utility = np.array([1.0])
            else:
                # Flat utility plateau with wild noise option (3.0) barely ahead of smooth option (0.1)
                wild = 3.0 if (hi + vi) % 2 == 0 else -3.0
                Z = np.array([[wild, 0.0, -5.0, 0.5], [0.1, 0.0, -5.0, 0.5]])
                utility = np.array([0.995, 0.990])
            cell_pools[(h, v)] = {
                "pool_df": pd.DataFrame(),
                "utility": utility,
                "Z": Z,
                "z_std": np.std(Z, axis=0),
            }

    argmax_sel = {k: int(np.argmax(p["utility"])) for k, p in cell_pools.items()}
    icm_sel = build_gpr_dataset.select_spatially_coherent_grid(
        cell_pools, spatial_reg_weight=0.05, icm_sweeps=20
    )

    def _mean_adj_diff(sel_map):
        grid = np.array([[cell_pools[(h, v)]["Z"][sel_map[(h, v)], 0] for v in vs] for h in hs])
        dh = np.abs(np.diff(grid, axis=0)).mean()
        dv = np.abs(np.diff(grid, axis=1)).mean()
        return 0.5 * (dh + dv)

    assert _mean_adj_diff(icm_sel) < 0.1 * _mean_adj_diff(argmax_sel)


def test_diagnostics_plot_saves_png(tmp_path: Path):
    """Verify save_diagnostics_plot writes a valid PNG file in headless mode."""
    rows = []
    for h in [0.0, 0.1, 0.2]:
        for v in [-0.5, 0.0, 0.5]:
            rows.append(
                {
                    "h_target": h,
                    "v_rel_target": v,
                    "log_ratio_pos": 2.0 + h,
                    "log_ratio_vel": -1.0 + 0.5 * v,
                    "log_ratio_acc": -6.0,
                    "log_gamma": 0.5 + 0.3 * h,
                    "metric_safety_index_min": h,
                    "metric_unfeasible_count": 0 if v >= 0 else 5,
                    "cell_feasible": bool(v >= 0),
                }
            )
    df = pd.DataFrame(rows)
    loo = build_gpr_dataset.compute_gpr_loo_diagnostics(df)
    plot_path = tmp_path / "diag.png"
    build_gpr_dataset.save_diagnostics_plot(df, str(plot_path), loo_metrics=loo)
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1000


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


def test_resolve_tau_exact_range_regimes():
    """Verify regime-aware tau_exact bounds and fallback to global tau_exact bounds."""
    ranges = load_yaml("optimization_gpr.yaml")["ranges"]
    assert run_optimization_gpr._resolve_tau_exact_range(0.15, -0.5, ranges) == pytest.approx((0.1, 1.5))
    assert run_optimization_gpr._resolve_tau_exact_range(-0.04, 0.4, ranges) == pytest.approx((0.1, 1.5))
    assert run_optimization_gpr._resolve_tau_exact_range(0.03, -0.5, ranges) == pytest.approx((0.1, 4.0))
    assert run_optimization_gpr._resolve_tau_exact_range(-0.04, -1.1, ranges) == pytest.approx((0.1, 4.0))
    assert run_optimization_gpr._resolve_tau_exact_range(0.06, -0.5, ranges) == pytest.approx((0.1, 3.0))

    global_only = {"tau_exact": [0.2, 2.5]}
    assert run_optimization_gpr._resolve_tau_exact_range(0.15, -0.5, global_only) == pytest.approx((0.2, 2.5))
    assert run_optimization_gpr._resolve_tau_exact_range(0.03, -0.5, global_only) == pytest.approx((0.2, 2.5))
    assert run_optimization_gpr._resolve_tau_exact_range(0.06, -0.5, global_only) == pytest.approx((0.2, 2.5))


def test_tau_exact_user_attrs_dataset_compatibility():
    """Verify build_gpr_dataset handles tau_exact studies identically to legacy studies."""
    coh_cfg = {
        "infeas_tol_abs": 2,
        "infeas_tol_rel": 0.05,
        "use_pareto_front": False,
        "safety_floor": None,
        "max_normalized_jerk": 10.0,
        "pool_epsilon": 1.0,
        "min_pool_size": 1,
    }
    df_legacy = pd.DataFrame(
        {
            "values_performance": [0.80, 0.90],
            "values_safety_index_min": [0.10, 0.12],
            "values_normalized_jerk": [1.0, 1.1],
            "user_attrs_unfeasible_count": [0, 0],
            "params_lambda_pos": [150.0, 300.0],
            "params_lambda_vel": [0.5, 1.0],
            "params_lambda_acc": [1e-7, 5e-7],
            "params_gamma": [2.0, 4.0],
            "user_attrs_lambda_scaling": [1.0, 1.0],
        }
    )
    df_tau = pd.DataFrame(
        {
            "values_performance": [0.80, 0.90],
            "values_safety_index_min": [0.10, 0.12],
            "values_normalized_jerk": [1.0, 1.1],
            "user_attrs_unfeasible_count": [0, 0],
            "params_tau_exact": [0.8, 0.5],
            "params_acc_ratio": [0.01, 0.05],
            "params_lambda_vel": [0.5, 1.0],
            "params_gamma": [2.0, 4.0],
            "user_attrs_lambda_pos": [150.0, 300.0],
            "user_attrs_lambda_acc": [1e-7, 5e-7],
            "user_attrs_lambda_scaling": [1.0, 1.0],
            "user_attrs_tau_exact_s": [0.8, 0.5],
            "user_attrs_is_oscillatory": [False, False],
            "user_attrs_damping_zeta": [1.0, 1.0],
        }
    )

    pool_legacy = build_gpr_dataset.build_cell_candidate_pool(
        df_legacy, h_target=0.1, v_rel_target=-0.3, coh_cfg=coh_cfg
    )
    pool_tau = build_gpr_dataset.build_cell_candidate_pool(
        df_tau, h_target=0.1, v_rel_target=-0.3, coh_cfg=coh_cfg
    )
    assert np.allclose(pool_tau["Z"], pool_legacy["Z"])

    lex_cfg = load_yaml("dataset_builder.yaml")["lexicographic"]
    for hard_flag in (True, False):
        cfg = {**lex_cfg, "hard_switching": hard_flag}
        best_leg = build_gpr_dataset.select_lexicographic_trial(df_legacy, h_target=0.1, lex_cfg=cfg)
        best_tau = build_gpr_dataset.select_lexicographic_trial(df_tau, h_target=0.1, lex_cfg=cfg)
        row_leg = build_gpr_dataset._build_dataset_row("s_leg", 0.1, -0.3, best_leg, log_transform=True)
        row_tau = build_gpr_dataset._build_dataset_row("s_tau", 0.1, -0.3, best_tau, log_transform=True)
        for key in ("lambda_pos", "lambda_vel", "lambda_acc", "gamma", "log_ratio_pos", "log_ratio_vel", "log_ratio_acc"):
            assert row_tau[key] == pytest.approx(row_leg[key])

    # Standalone raw Series without params_lambda_pos / params_lambda_acc
    row_raw = build_gpr_dataset._build_dataset_row("s_raw", 0.1, -0.3, df_tau.iloc[0], log_transform=True)
    assert row_raw["lambda_pos"] == pytest.approx(150.0)
    assert row_raw["lambda_acc"] == pytest.approx(1e-7)
    assert row_raw["tau_exact_s"] == pytest.approx(0.8)
    assert row_raw["is_oscillatory"] is False
    assert row_raw["damping_zeta"] == pytest.approx(1.0)
