"""Unit and integration tests for the pure-NumPy/SciPy ARD GPR trainer and plotter."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from cbf_python.scripts import train_gpr_model as tgm


def _make_synthetic_df(noise_std: float = 0.03, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hs = np.linspace(-0.04, 0.65, 6)
    vs = np.linspace(-1.5, 0.4, 5)
    rows = []
    for h in hs:
        for v in vs:
            rows.append(
                {
                    "h_target": float(h),
                    "v_rel_target": float(v),
                    "log_ratio_pos": float(1.5 + 0.8 * np.sin(3.0 * h) - 0.3 * v + rng.normal(0, noise_std)),
                    "log_ratio_vel": float(-1.0 + 0.5 * v - 0.7 * h + rng.normal(0, noise_std)),
                    "log_ratio_acc": float(-6.0 + 0.9 * np.exp(-2.0 * h) + 0.2 * v + rng.normal(0, noise_std)),
                    "log_gamma": float(0.4 + 0.7 * np.tanh(4.0 * (h - 0.1)) - 0.2 * v + rng.normal(0, noise_std)),
                    "std_log_ratio_pos": 0.1,
                    "std_log_ratio_vel": 0.1,
                    "std_log_ratio_acc": 0.1,
                    "std_log_gamma": 0.05 if v < 0 else 0.8,
                    "cell_feasible": bool(v >= -0.8),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kernel", ["matern32", "matern52", "rbf", "auto"])
def test_ard_gp_kernels_and_loo_on_synthetic_2d(kernel):
    """Verify all supported ARD kernels fit a smooth 2D surface with high LOO R^2 and valid CIs."""
    df = _make_synthetic_df(noise_std=0.02, seed=42)
    model = tgm.GPRControllerModel.fit_from_dataframe(df, kernel=kernel)
    for col, _, _ in tgm.TARGET_SPECS:
        gp = model.models[col]
        assert gp.loo_r2 > 0.90, f"{kernel}/{col} LOO R^2 too low: {gp.loo_r2}"
        assert 0.50 <= gp.loo_ci95_coverage <= 1.0
        _, std = gp.predict(np.array([[0.0, 0.0]]))
        assert float(std[0]) > 0.0


def test_model_save_load_roundtrip_and_controller_params(tmp_path: Path):
    """Verify pickle-free .npz roundtrip reproduces predictions and valid linear-space QP weights."""
    df = _make_synthetic_df(noise_std=0.03, seed=7)
    model = tgm.GPRControllerModel.fit_from_dataframe(df, kernel="matern32")
    archive = tmp_path / "gpr_test.npz"
    model.save(archive)
    loaded = tgm.GPRControllerModel.load(archive)

    hs = np.array([0.05, 0.20, 0.50])
    vs = np.array([-0.8, -0.2, 0.3])
    p1 = model.predict_log(hs, vs)
    p2 = loaded.predict_log(hs, vs)
    for col, _, _ in tgm.TARGET_SPECS:
        assert np.allclose(p1[col][0], p2[col][0], atol=1e-10)
        assert np.allclose(p1[col][1], p2[col][1], atol=1e-10)

    params = loaded.predict_controller_params(h=0.15, v_rel=-0.4, lambda_scaling_ref=2.5)
    assert params["lambda_scaling"] == pytest.approx(2.5)
    for name in ("lambda_pos", "lambda_vel", "lambda_acc", "gamma"):
        val = params[name]
        lo = params[f"{name}_ci95_low"]
        hi = params[f"{name}_ci95_high"]
        assert val > 0.0
        assert lo <= val <= hi


def test_heteroscedastic_noise_increases_local_uncertainty():
    """Verify hetero_weight > 0 raises posterior uncertainty at high-variance points."""
    df = _make_synthetic_df(noise_std=0.02, seed=11)
    model = tgm.GPRControllerModel.fit_from_dataframe(df, kernel="matern32", hetero_weight=1.0)
    # In _make_synthetic_df, std_log_gamma is 0.05 for v < 0 and 0.8 for v >= 0
    _, std_low = model.predict_log(h=0.20, v_rel=-0.6)["log_gamma"]
    _, std_high = model.predict_log(h=0.20, v_rel=0.4)["log_gamma"]
    assert float(std_high.ravel()[0]) > float(std_low.ravel()[0])


@pytest.mark.parametrize("h_warp", ["asinh", "log", "none"])
def test_h_warp_roundtrip_and_negative_domain_safety(tmp_path: Path, h_warp: str):
    """Verify h-axis warping saves/loads cleanly and handles deep negative h without NaN/Inf."""
    df = _make_synthetic_df(noise_std=0.02, seed=19)
    model = tgm.GPRControllerModel.fit_from_dataframe(
        df, kernel="matern32", h_warp=h_warp, h_warp_scale=0.10
    )
    archive = tmp_path / f"model_{h_warp}.npz"
    model.save(archive)
    loaded = tgm.GPRControllerModel.load(archive)

    assert loaded.h_warp == h_warp
    assert loaded.h_warp_scale == pytest.approx(0.10)

    hs = np.array([-0.30, -0.04, 0.05, 0.30, 0.65])
    vs = np.array([-1.2, -0.5, 0.0, 0.2, 0.4])
    p1 = model.predict_log(hs, vs)
    p2 = loaded.predict_log(hs, vs)
    for col, _, _ in tgm.TARGET_SPECS:
        assert np.all(np.isfinite(p1[col][0]))
        assert np.all(np.isfinite(p1[col][1]))
        assert np.allclose(p1[col][0], p2[col][0], atol=1e-10)
        assert np.allclose(p1[col][1], p2[col][1], atol=1e-10)


def test_cli_end_to_end_saves_model_and_plots(tmp_path: Path):
    """Verify CLI trains, saves .npz archive, and writes per-parameter PNG figures into plot_dir."""
    df = _make_synthetic_df(noise_std=0.03, seed=3)
    csv_path = tmp_path / "dataset.csv"
    df.to_csv(csv_path, index=False)
    model_path = tmp_path / "model.npz"
    plot_dir = tmp_path / "imgs" / "gpr"

    tgm.main(
        argv=[
            "--csv",
            str(csv_path),
            "--model-out",
            str(model_path),
            "--plot-dir",
            str(plot_dir),
            "--kernel",
            "matern32",
        ]
    )
    assert model_path.exists()
    expected = [f"{col}_vs_h.png" for col, _, _ in tgm.TARGET_SPECS]
    expected += [f"{col}_vs_vrel.png" for col, _, _ in tgm.TARGET_SPECS]
    expected.append("surfaces_2d.png")
    for fname in expected:
        p = plot_dir / fname
        assert p.exists(), f"Missing plot: {p}"
        assert p.stat().st_size > 1000
