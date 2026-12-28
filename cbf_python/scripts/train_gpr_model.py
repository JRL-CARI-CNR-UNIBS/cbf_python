"""
Train Gaussian Process Regression (GPR) Models and Plot Learned Curves.

What this script does (the big picture)
---------------------------------------
It reads the clean table created by `build_gpr_dataset.py` (for example, 80 rows
covering our `(h, v_rel)` grid) and learns **4 smooth surfaces** that predict the
controller parameters for ANY `(h, v_rel)` value — including points between the
grid cells:
  1. `log_ratio_pos = log10(lambda_pos / lambda_scaling)`
  2. `log_ratio_vel = log10(lambda_vel / lambda_scaling)`
  3. `log_ratio_acc = log10(lambda_acc / lambda_scaling)`
  4. `log_gamma     = log10(gamma)`

Why a Gaussian Process (GP)?
  - It fits a smooth surface through noisy data points.
  - Along with every prediction (the line), it also tells us **how sure it is**
    (the shaded 95% confidence band: narrow near measured grid points, wider in
    big gaps where data is sparse).

This script uses pure NumPy + SciPy (no `scikit-learn` needed), saves the trained
models into a single portable `.npz` file (no fragile Python pickle), and writes
clean per-parameter plots into `imgs/gpr/`.
"""

from __future__ import annotations
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from cbf_python.utils.config_loader import resolve_path


# The 4 outputs we train: (target column, optional per-cell uncertainty column, nice plot label).
TARGET_SPECS: List[Tuple[str, str, str]] = [
    ("log_ratio_pos", "std_log_ratio_pos", r"$\log_{10}(\lambda_{\mathrm{pos}} / \lambda_{\mathrm{scale}})$"),
    ("log_ratio_vel", "std_log_ratio_vel", r"$\log_{10}(\lambda_{\mathrm{vel}} / \lambda_{\mathrm{scale}})$"),
    ("log_ratio_acc", "std_log_ratio_acc", r"$\log_{10}(\lambda_{\mathrm{acc}} / \lambda_{\mathrm{scale}})$"),
    ("log_gamma", "std_log_gamma", r"$\log_{10}(\gamma)$"),
]

VALID_KERNELS = ("matern32", "matern52", "rbf")
VALID_H_WARPS = ("asinh", "log", "none")


def warp_h(h: np.ndarray, h_warp: str = "asinh", h_warp_scale: float = 0.10) -> np.ndarray:
    """Stretch the non-uniform `h` axis so GP smoothness matches our grid spacing.

    Our grid packs points tightly near `h = 0` (where parameters change fast) and
    spaces them widely at large `h = 0.45..0.65` (where parameters are nearly flat).
    A plain GP sees that wide gap as "far away" and creates fake bumps and huge
    uncertainty bubbles. Warping `h` smoothly before feeding it to the GP lets it
    bend sharply near `h = 0` while staying calm and steady at large `h`.

    - `"asinh"` (default): smooth, works for ALL real `h` (positive and negative).
    - `"log"`            : `log(max(h + scale, 1e-3))`.
    - `"none"`           : raw linear `h` (no warp).
    """
    arr = np.asarray(h, dtype=np.float64)
    scale = max(float(h_warp_scale), 1e-6)
    if h_warp == "none":
        return arr
    if h_warp == "asinh":
        return np.arcsinh(arr / scale)
    if h_warp == "log":
        return np.log(np.maximum(arr + scale, 1e-3))
    raise ValueError(f"Unsupported h_warp '{h_warp}'. Use one of {VALID_H_WARPS}.")


# ==============================================================================
# Building blocks: similarity function ("kernel") and safe matrix factorization
# ==============================================================================

def eval_ard_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    sf2: float,
    length_scales: np.ndarray,
    kernel_type: str = "matern32",
) -> np.ndarray:
    """Measure how similar every point in X1 is to every point in X2.

    A GP believes: "two similar `(h, v_rel)` situations should have similar
    controller parameters." This function puts a number on "how similar":
      - `sf2` ("signal variance") sets how big the output swings can be.
      - `length_scales` (`ell_h`, `ell_v`) control how quickly similarity drops
        off along `h` and `v_rel` *separately* (that's what "ARD" means). Small
        length-scale = curve can bend sharply; large length-scale = smooth/flat.
      - `kernel_type` picks the curve shape:
          * `rbf`      : infinitely smooth (very gentle curves).
          * `matern32` : allows sharper bends (like gamma jumping near h=0)
                         without wavy overshoot. (Default choice.)
          * `matern52` : right in between `matern32` and `rbf`.
    """
    # Divide each axis by its own length-scale before computing Euclidean distance.
    ells = np.maximum(np.asarray(length_scales, dtype=np.float64), 1e-6)
    X1s = X1 / ells
    X2s = X2 / ells
    r = cdist(X1s, X2s, metric="euclidean")

    if kernel_type == "rbf":
        return float(sf2) * np.exp(-0.5 * r * r)
    if kernel_type == "matern32":
        sr = np.sqrt(3.0) * r
        return float(sf2) * (1.0 + sr) * np.exp(-sr)
    if kernel_type == "matern52":
        sr = np.sqrt(5.0) * r
        return float(sf2) * (1.0 + sr + (5.0 / 3.0) * r * r) * np.exp(-sr)
    raise ValueError(f"Unsupported kernel_type '{kernel_type}'. Use one of {VALID_KERNELS}.")


def _stable_cholesky(K: np.ndarray) -> Tuple[np.ndarray, float]:
    """Safely compute the Cholesky factor (like a matrix square root) of K.

    GP math needs to solve systems of the form `K * alpha = y`. Factoring `K`
    with Cholesky is fast and accurate. If two data points are nearly identical
    or noise is tiny, rounding errors can make `K` barely fail; adding a tiny
    "jitter" number to the diagonal fixes that cleanly without changing the curve.
    """
    n = K.shape[0]
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            c, _ = cho_factor(K + jitter * np.eye(n), lower=True, check_finite=False)
            return c, jitter
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("Cholesky factorization failed even with jitter=1e-2.")


# ==============================================================================
# Single-output Gaussian Process (one smooth surface over 2D `(h, v_rel)`)
# ==============================================================================

@dataclass
class ARDGaussianProcess:
    """Stores one trained GP model plus its quality scores."""

    kernel_type: str
    X_train_std: np.ndarray          # Training inputs after centering & scaling
    y_mean: float                    # Average output value (curve drifts here far from data)
    sf2: float                       # Signal variance (how much the true curve moves)
    sn2: float                       # Noise variance (how much scatter sits around the curve)
    length_scales: np.ndarray        # [ell_h, ell_v]: bendiness along each axis
    alpha: np.ndarray                # Precomputed weights `K^-1 * (y - y_mean)` for fast prediction
    L: np.ndarray                    # Precomputed Cholesky factor for fast uncertainty computation
    hetero_var: np.ndarray           # Optional extra noise variance per training point
    log_marginal_likelihood: float   # Overall "how well the GP fits" score used during training
    loo_r2: float                    # Leave-one-out R^2 (1.0=perfect, 0.0=flat average)
    loo_rmse: float                  # Leave-one-out root-mean-square error (in log10 units)
    loo_mae: float                   # Leave-one-out mean absolute error (in log10 units)
    loo_ci95_coverage: float         # Fraction of held-out points that landed inside the 95% band

    @property
    def snr(self) -> float:
        """Signal-to-noise ratio: how strong the real pattern is compared to noise."""
        return float(self.sf2 / max(self.sn2, 1e-12))

    @classmethod
    def fit(
        cls,
        X_std: np.ndarray,
        y: np.ndarray,
        kernel_type: str = "matern32",
        hetero_var: Optional[np.ndarray] = None,
    ) -> "ARDGaussianProcess":
        """Learn the best smoothness and noise settings for one target column."""
        X_std = np.asarray(X_std, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X_std.shape

        # Optional per-point extra noise variance (higher on ambiguous/flat-plateau cells).
        if hetero_var is None:
            hv = np.zeros(n, dtype=np.float64)
        else:
            hv = np.maximum(np.asarray(hetero_var, dtype=np.float64), 0.0)

        # Center `y` around zero by subtracting its average. That way, if the robot ever
        # goes far outside the training grid, the GP gently falls back to `y_mean`.
        y_mean = float(np.mean(y))
        yc = y - y_mean
        y_var = float(np.var(yc))

        # Edge case: if every training value is practically identical, return a flat model.
        if y_var < 1e-12:
            K = (1e-6) * np.eye(n)
            L, _ = _stable_cholesky(K)
            alpha = np.zeros(n, dtype=np.float64)
            return cls(
                kernel_type=kernel_type,
                X_train_std=X_std.copy(),
                y_mean=y_mean,
                sf2=1e-6,
                sn2=1e-6,
                length_scales=np.ones(d, dtype=np.float64),
                alpha=alpha,
                L=L,
                hetero_var=hv,
                log_marginal_likelihood=0.0,
                loo_r2=1.0,
                loo_rmse=0.0,
                loo_mae=0.0,
                loo_ci95_coverage=1.0,
            )

        # Set sensible search limits (in log space) for `[sf2, ell_h, ell_v, sn2]`,
        # anchored to the actual spread of `y` so the optimizer stays well-behaved.
        log_yvar = float(np.log(y_var))
        bounds = (
            [(log_yvar - 6.0, log_yvar + 4.0)]
            + [(-2.5, 3.0)] * d
            + [(log_yvar - 10.0, log_yvar + 2.0)]
        )

        # The optimizer tries to minimize this score ("negative log marginal likelihood").
        # In simple terms, it balances two goals automatically:
        #   - fit the observed data closely (`yc @ alpha`), AND
        #   - avoid overly wiggly/complicated curves (`sum(log(diag(L)))`).
        def nll(theta: np.ndarray) -> float:
            sf2 = float(np.exp(theta[0]))
            ells = np.exp(theta[1 : 1 + d])
            sn2 = float(np.exp(theta[1 + d]))
            K = eval_ard_kernel(X_std, X_std, sf2, ells, kernel_type)
            K[np.diag_indices(n)] += sn2 + hv + 1e-6
            try:
                L, _ = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve((L, True), yc, check_finite=False)
            val = 0.5 * float(yc @ alpha) + float(np.sum(np.log(np.diag(L))))
            return val if np.isfinite(val) else 1e12

        # Run 6 different starting guesses (short/long length-scales, low/high noise)
        # because optimization can get stuck in a mediocre valley if started once.
        restarts = [
            np.array([log_yvar] + [0.0] * d + [log_yvar - 2.0]),
            np.array([log_yvar] + [-0.6] * d + [log_yvar - 1.5]),
            np.array([log_yvar] + [0.6] * d + [log_yvar - 1.0]),
            np.array([log_yvar - 0.5] + [-0.8, 0.4][:d] + [log_yvar - 2.5]),
            np.array([log_yvar - 0.5] + [0.4, -0.8][:d] + [log_yvar - 2.5]),
            np.array([log_yvar + 0.5] + [0.2] * d + [log_yvar - 3.5]),
        ]

        best_res = None
        for init in restarts:
            init_clipped = np.array(
                [np.clip(val, lo, hi) for val, (lo, hi) in zip(init, bounds)],
                dtype=np.float64,
            )
            res = minimize(nll, init_clipped, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        # Extract the winning settings and build the final training matrices once.
        sf2 = float(np.exp(best_res.x[0]))
        ells = np.exp(best_res.x[1 : 1 + d]).astype(np.float64)
        sn2 = float(np.exp(best_res.x[1 + d]))

        K = eval_ard_kernel(X_std, X_std, sf2, ells, kernel_type)
        K[np.diag_indices(n)] += sn2 + hv
        L, jitter = _stable_cholesky(K)
        alpha = cho_solve((L, True), yc, check_finite=False)

        lml = (
            -0.5 * float(yc @ alpha)
            - float(np.sum(np.log(np.diag(L))))
            - 0.5 * n * float(np.log(2.0 * np.pi))
        )

        # Honest accuracy check ("Leave-One-Out Cross-Validation"):
        # Uses a well-known matrix shortcut to compute exactly what the GP would
        # predict for every point IF that point had been hidden from training —
        # without having to retrain the GP 80 separate times.
        K_inv = cho_solve((L, True), np.eye(n), check_finite=False)
        diag_inv = np.maximum(np.diag(K_inv), 1e-12)
        loo_err = alpha / diag_inv
        loo_var = 1.0 / diag_inv
        loo_std = np.sqrt(np.maximum(loo_var, 1e-12))

        ss_tot = max(1e-12, float(np.sum(yc * yc)))
        loo_r2 = 1.0 - float(np.sum(loo_err * loo_err)) / ss_tot
        loo_rmse = float(np.sqrt(np.mean(loo_err * loo_err)))
        loo_mae = float(np.mean(np.abs(loo_err)))
        # Good calibration means ~95% of held-out points fall within +/- 1.96 std.
        loo_ci95_cov = float(np.mean(np.abs(loo_err) <= 1.96 * loo_std))

        return cls(
            kernel_type=kernel_type,
            X_train_std=X_std.copy(),
            y_mean=y_mean,
            sf2=sf2,
            sn2=sn2 + jitter,
            length_scales=ells,
            alpha=alpha,
            L=L,
            hetero_var=hv,
            log_marginal_likelihood=lml,
            loo_r2=loo_r2,
            loo_rmse=loo_rmse,
            loo_mae=loo_mae,
            loo_ci95_coverage=loo_ci95_cov,
        )

    def predict(
        self,
        X_query_std: np.ndarray,
        return_obs_std: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict the smooth curve value (`mu`) and uncertainty (`std`) at new points.

        - `return_obs_std=False` (default): uncertainty of the *underlying smooth curve*
          (tight near training data, widens inside gaps).
        - `return_obs_std=True`: also adds the data scatter `sn2` (how wide a brand-new
          noisy measurement at that point could spread).
        """
        Xq = np.atleast_2d(np.asarray(X_query_std, dtype=np.float64))
        # Step 1: measure similarity between each query point and every training point.
        K_s = eval_ard_kernel(Xq, self.X_train_std, self.sf2, self.length_scales, self.kernel_type)
        # Step 2: weighted average of the training data (+ global mean).
        mu = self.y_mean + K_s @ self.alpha

        # Step 3: uncertainty shrinks when a query point is close to training points.
        v = solve_triangular(self.L, K_s.T, lower=True, check_finite=False)
        var = np.maximum(self.sf2 - np.sum(v * v, axis=0), 1e-12)
        if return_obs_std:
            var = var + self.sn2
        return mu, np.sqrt(var)


# ==============================================================================
# Wrapper holding all 4 GP models together (+ save/load and real QP weight output)
# ==============================================================================

def _prepare_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing `log_ratio_*` / `log_gamma` columns if given an older CSV file."""
    out = df.copy()
    if "log_ratio_pos" not in out.columns and "log_lambda_pos" in out.columns and "log_lambda_scaling" in out.columns:
        out["log_ratio_pos"] = out["log_lambda_pos"] - out["log_lambda_scaling"]
    if "log_ratio_vel" not in out.columns and "log_lambda_vel" in out.columns and "log_lambda_scaling" in out.columns:
        out["log_ratio_vel"] = out["log_lambda_vel"] - out["log_lambda_scaling"]
    if "log_ratio_acc" not in out.columns and "log_lambda_acc" in out.columns and "log_lambda_scaling" in out.columns:
        out["log_ratio_acc"] = out["log_lambda_acc"] - out["log_lambda_scaling"]
    if "log_gamma" not in out.columns and "gamma" in out.columns:
        out["log_gamma"] = np.log10(out["gamma"].astype(float))
    return out


class GPRControllerModel:
    """Bundles the 4 independent GP models plus input scaling and safe clipping bounds."""

    def __init__(
        self,
        X_mean: np.ndarray,
        X_std: np.ndarray,
        models: Dict[str, ARDGaussianProcess],
        param_bounds: Dict[str, Tuple[float, float]],
        metadata: Optional[Dict[str, Any]] = None,
        h_warp: str = "none",
        h_warp_scale: float = 0.10,
    ) -> None:
        self.X_mean = np.asarray(X_mean, dtype=np.float64)
        self.X_std = np.maximum(np.asarray(X_std, dtype=np.float64), 1e-6)
        self.models = models
        self.param_bounds = param_bounds
        self.metadata = metadata or {}
        # Default `"none"` keeps older `.npz` files (saved before warping existed) working identically.
        self.h_warp = str(h_warp)
        self.h_warp_scale = float(h_warp_scale)

    def _transform_inputs(self, h_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
        """Apply optional `h` warp and input standardization so callers pass raw (h, v_rel)."""
        h_feat = warp_h(h_arr, h_warp=self.h_warp, h_warp_scale=self.h_warp_scale)
        X_feat = np.column_stack([h_feat, v_arr])
        return (X_feat - self.X_mean) / self.X_std

    @classmethod
    def fit_from_dataframe(
        cls,
        df: pd.DataFrame,
        kernel: str = "matern32",
        hetero_weight: float = 0.0,
        feasible_only: bool = False,
        h_warp: str = "asinh",
        h_warp_scale: float = 0.10,
    ) -> "GPRControllerModel":
        """Train all 4 GP models from a dataset DataFrame."""
        work = _prepare_target_columns(df)
        if feasible_only and "cell_feasible" in work.columns:
            work = work[work["cell_feasible"].astype(bool)].copy()
        if len(work) < 4:
            raise ValueError(f"Need at least 4 rows to train GPR models, got {len(work)}.")

        # Warp `h` first (so tight points near h=0 and wide gaps at large h look evenly spaced),
        # then standardize both axes to mean 0 and std 1 because meters and m/s have different scales.
        X_raw = work[["h_target", "v_rel_target"]].to_numpy(dtype=np.float64)
        h_warped = warp_h(X_raw[:, 0], h_warp=h_warp, h_warp_scale=h_warp_scale)
        X_feat = np.column_stack([h_warped, X_raw[:, 1]])
        X_mean = X_feat.mean(axis=0)
        X_std = np.maximum(X_feat.std(axis=0), 1e-6)
        X_norm = (X_feat - X_mean) / X_std

        models: Dict[str, ARDGaussianProcess] = {}
        param_bounds: Dict[str, Tuple[float, float]] = {}

        # Train one separate GP per controller output so each knob can pick its own smoothness.
        candidates = list(VALID_KERNELS) if kernel == "auto" else [kernel]
        for col, std_col, _ in TARGET_SPECS:
            if col not in work.columns:
                raise KeyError(f"Required target column '{col}' missing from dataset.")
            y = work[col].to_numpy(dtype=np.float64)
            # Save the min/max seen in training so online predictions stay safely inside them.
            param_bounds[col] = (float(np.min(y)), float(np.max(y)))

            # If enabled, tell the GP to trust ambiguous cells (large pool spread) a little less.
            if hetero_weight > 0.0 and std_col in work.columns:
                point_std = work[std_col].fillna(0.0).to_numpy(dtype=np.float64)
                hv = float(hetero_weight) * (point_std * point_std)
            else:
                hv = None

            # In `auto` mode, test all 3 kernels and keep the one with the best LOO R^2.
            best_gp: Optional[ARDGaussianProcess] = None
            for k_type in candidates:
                gp = ARDGaussianProcess.fit(X_norm, y, kernel_type=k_type, hetero_var=hv)
                if best_gp is None:
                    best_gp = gp
                elif gp.loo_r2 > best_gp.loo_r2 + 1e-6 or (
                    abs(gp.loo_r2 - best_gp.loo_r2) <= 1e-6
                    and gp.log_marginal_likelihood > best_gp.log_marginal_likelihood
                ):
                    best_gp = gp
            assert best_gp is not None
            models[col] = best_gp

        metadata = {
            "n_train": int(len(work)),
            "kernel_arg": kernel,
            "hetero_weight": float(hetero_weight),
            "feasible_only": bool(feasible_only),
            "h_warp": str(h_warp),
            "h_warp_scale": float(h_warp_scale),
            "h_range": [float(X_raw[:, 0].min()), float(X_raw[:, 0].max())],
            "v_rel_range": [float(X_raw[:, 1].min()), float(X_raw[:, 1].max())],
        }
        return cls(
            X_mean=X_mean,
            X_std=X_std,
            models=models,
            param_bounds=param_bounds,
            metadata=metadata,
            h_warp=h_warp,
            h_warp_scale=h_warp_scale,
        )

    def predict_log(
        self,
        h: Union[float, np.ndarray],
        v_rel: Union[float, np.ndarray],
        return_obs_std: bool = False,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Predict `log10` mean and std for any scalar or array of raw `(h, v_rel)` values."""
        h_arr = np.atleast_1d(np.asarray(h, dtype=np.float64))
        v_arr = np.atleast_1d(np.asarray(v_rel, dtype=np.float64))
        h_b, v_b = np.broadcast_arrays(h_arr, v_arr)
        # Apply the exact same `h` warp and input scaling used during training.
        X_q_std = self._transform_inputs(h_b.ravel(), v_b.ravel())

        preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for col, gp in self.models.items():
            mu, std = gp.predict(X_q_std, return_obs_std=return_obs_std)
            preds[col] = (mu.reshape(h_b.shape), std.reshape(h_b.shape))
        return preds

    def predict_controller_params(
        self,
        h: float,
        v_rel: float,
        lambda_scaling_ref: float = 1.0,
        return_obs_std: bool = False,
    ) -> Dict[str, Any]:
        """Convert log10 predictions back into real, positive QP controller weights.

        Online usage: fix `lambda_scaling` to `lambda_scaling_ref` (usually 1.0) and
        multiply each predicted ratio by it. Everything is clipped to the min/max seen
        during training so the robot never gets extreme extrapolated weights.
        """
        preds = self.predict_log(h, v_rel, return_obs_std=return_obs_std)

        def _clip_pow10(col: str, mult: float) -> Tuple[float, float, float]:
            mu_arr, std_arr = preds[col]
            mu = float(mu_arr.ravel()[0])
            std = float(std_arr.ravel()[0])
            lo_b, hi_b = self.param_bounds[col]
            val = float(mult * (10.0 ** np.clip(mu, lo_b, hi_b)))
            ci_lo = float(mult * (10.0 ** np.clip(mu - 1.96 * std, lo_b, hi_b)))
            ci_hi = float(mult * (10.0 ** np.clip(mu + 1.96 * std, lo_b, hi_b)))
            return val, ci_lo, ci_hi

        lp, lp_lo, lp_hi = _clip_pow10("log_ratio_pos", lambda_scaling_ref)
        lv, lv_lo, lv_hi = _clip_pow10("log_ratio_vel", lambda_scaling_ref)
        la, la_lo, la_hi = _clip_pow10("log_ratio_acc", lambda_scaling_ref)
        gm, gm_lo, gm_hi = _clip_pow10("log_gamma", 1.0)

        return {
            "lambda_pos": lp,
            "lambda_pos_ci95_low": lp_lo,
            "lambda_pos_ci95_high": lp_hi,
            "lambda_vel": lv,
            "lambda_vel_ci95_low": lv_lo,
            "lambda_vel_ci95_high": lv_hi,
            "lambda_acc": la,
            "lambda_acc_ci95_low": la_lo,
            "lambda_acc_ci95_high": la_hi,
            "lambda_scaling": float(lambda_scaling_ref),
            "gamma": gm,
            "gamma_ci95_low": gm_lo,
            "gamma_ci95_high": gm_hi,
        }

    def save(self, path: Union[str, Path]) -> str:
        """Save the trained ensemble to a single `.npz` file (arrays + JSON metadata, no pickle)."""
        out_path = os.path.abspath(str(path))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "X_mean": self.X_mean,
            "X_std": self.X_std,
        }
        meta_models: Dict[str, Any] = {}
        for col, gp in self.models.items():
            arrays[f"{col}__X_train_std"] = gp.X_train_std
            arrays[f"{col}__length_scales"] = gp.length_scales
            arrays[f"{col}__alpha"] = gp.alpha
            arrays[f"{col}__L"] = gp.L
            arrays[f"{col}__hetero_var"] = gp.hetero_var
            meta_models[col] = {
                "kernel_type": gp.kernel_type,
                "y_mean": gp.y_mean,
                "sf2": gp.sf2,
                "sn2": gp.sn2,
                "log_marginal_likelihood": gp.log_marginal_likelihood,
                "loo_r2": gp.loo_r2,
                "loo_rmse": gp.loo_rmse,
                "loo_mae": gp.loo_mae,
                "loo_ci95_coverage": gp.loo_ci95_coverage,
                "bounds": list(self.param_bounds[col]),
            }
        payload = {"metadata": self.metadata, "models": meta_models}
        arrays["meta_json"] = np.array(json.dumps(payload), dtype=np.str_)
        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GPRControllerModel":
        """Load a saved `.npz` model archive safely (`allow_pickle=False`)."""
        data = np.load(str(path), allow_pickle=False)
        payload = json.loads(str(data["meta_json"].item()))
        X_mean = data["X_mean"]
        X_std = data["X_std"]

        models: Dict[str, ARDGaussianProcess] = {}
        param_bounds: Dict[str, Tuple[float, float]] = {}
        for col, m in payload["models"].items():
            models[col] = ARDGaussianProcess(
                kernel_type=m["kernel_type"],
                X_train_std=data[f"{col}__X_train_std"],
                y_mean=float(m["y_mean"]),
                sf2=float(m["sf2"]),
                sn2=float(m["sn2"]),
                length_scales=data[f"{col}__length_scales"],
                alpha=data[f"{col}__alpha"],
                L=data[f"{col}__L"],
                hetero_var=data[f"{col}__hetero_var"],
                log_marginal_likelihood=float(m["log_marginal_likelihood"]),
                loo_r2=float(m["loo_r2"]),
                loo_rmse=float(m["loo_rmse"]),
                loo_mae=float(m["loo_mae"]),
                loo_ci95_coverage=float(m["loo_ci95_coverage"]),
            )
            param_bounds[col] = (float(m["bounds"][0]), float(m["bounds"][1]))

        meta = payload.get("metadata", {})
        return cls(
            X_mean=X_mean,
            X_std=X_std,
            models=models,
            param_bounds=param_bounds,
            metadata=meta,
            h_warp=meta.get("h_warp", "none"),
            h_warp_scale=float(meta.get("h_warp_scale", 0.10)),
        )


# ==============================================================================
# Plotting helpers: one image per parameter, one curve + 95% band per subplot
# ==============================================================================

def _select_representative_values(unique_vals: np.ndarray, max_curves: int = 5) -> np.ndarray:
    """Pick evenly spaced slice values when `--max-curves` is set (always keeping both ends)."""
    vals = np.sort(np.unique(np.asarray(unique_vals, dtype=np.float64)))
    if len(vals) <= max_curves:
        return vals
    idx = np.unique(np.round(np.linspace(0, len(vals) - 1, max_curves)).astype(int))
    return vals[idx]


def _make_figure(figsize: Tuple[float, float], dpi: int = 140, show: bool = False):
    """Create a headless figure when only saving PNGs, or a GUI figure when `--show` is passed."""
    if show:
        import matplotlib.pyplot as plt
        return plt.figure(figsize=figsize, dpi=dpi), plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig, None


def _resolve_grid_shape(n_slices: int, prefer_five: bool = False) -> Tuple[int, int]:
    """Pick a neat (rows, cols) subplot layout for the number of slices we need to draw."""
    if n_slices <= 0:
        return 1, 1
    if prefer_five and n_slices >= 5:
        ncols = min(5, n_slices)
    elif n_slices in (5, 10):
        ncols = 5
    else:
        ncols = min(4, n_slices)
    nrows = int(np.ceil(n_slices / ncols))
    return nrows, ncols


def _plot_parameter_slice_grid(
    model: GPRControllerModel,
    work: pd.DataFrame,
    col: str,
    label: str,
    x_col: str,
    x_label: str,
    slice_col: str,
    slice_vals: np.ndarray,
    slice_title_fmt: str,
    out_path: Union[str, Path],
    line_color: str = "#1f77b4",
    prefer_five: bool = False,
    show: bool = False,
) -> str:
    """Draw one image for a single parameter, placing each slice in its own clean subplot."""
    x_min, x_max = float(work[x_col].min()), float(work[x_col].max())
    # Evaluate 200 densely spaced points along the x-axis so every curve looks smooth.
    x_grid = np.linspace(x_min, x_max, 200)
    gp = model.models[col]
    has_feas = "cell_feasible" in work.columns

    # Pass 1: compute all curves first so every subplot shares the EXACT same y-axis scale.
    # That makes it easy to compare heights across slices without getting fooled by auto-zoom.
    curves: List[Tuple[float, np.ndarray, np.ndarray, pd.DataFrame]] = []
    y_vals_all: List[np.ndarray] = []

    for s_val in slice_vals:
        s_arr = np.full_like(x_grid, s_val)
        if x_col == "h_target":
            preds = model.predict_log(x_grid, s_arr, return_obs_std=False)
        else:
            preds = model.predict_log(s_arr, x_grid, return_obs_std=False)
        mu, std = preds[col]
        sub = work[np.isclose(work[slice_col], s_val, atol=1e-6)]
        curves.append((float(s_val), mu, std, sub))
        y_vals_all.append(mu - 1.96 * std)
        y_vals_all.append(mu + 1.96 * std)
        if not sub.empty:
            y_vals_all.append(sub[col].to_numpy(dtype=np.float64))

    y_concat = np.concatenate(y_vals_all)
    y_min, y_max = float(np.min(y_concat)), float(np.max(y_concat))
    y_pad = 0.06 * max(y_max - y_min, 1e-3)
    y_lim = (y_min - y_pad, y_max + y_pad)

    # Pass 2: draw each subplot with one mean line, its shaded 95% band (+/- 1.96 std),
    # and the real dataset points (black dot = no braking fallback, red x = fallback active).
    nrows, ncols = _resolve_grid_shape(len(curves), prefer_five=prefer_five)
    fig, _ = _make_figure(figsize=(3.8 * ncols, 3.2 * nrows), dpi=140, show=show)

    for idx, (s_val, mu, std, sub) in enumerate(curves):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        ax.plot(x_grid, mu, color=line_color, lw=2.0, label="Mean" if idx == 0 else None)
        ax.fill_between(
            x_grid,
            mu - 1.96 * std,
            mu + 1.96 * std,
            color=line_color,
            alpha=0.25,
            linewidth=0.0,
            label="95% CI" if idx == 0 else None,
        )

        if not sub.empty:
            if has_feas:
                sub_f = sub[sub["cell_feasible"].astype(bool)]
                sub_i = sub[~sub["cell_feasible"].astype(bool)]
                if not sub_f.empty:
                    ax.scatter(
                        sub_f[x_col],
                        sub_f[col],
                        color="#111111",
                        marker="o",
                        s=30,
                        zorder=4,
                        edgecolors="white",
                        linewidths=0.5,
                        label="Feasible" if idx == 0 else None,
                    )
                if not sub_i.empty:
                    ax.scatter(
                        sub_i[x_col],
                        sub_i[col],
                        color="#d62728",
                        marker="x",
                        s=38,
                        linewidths=1.5,
                        zorder=4,
                        label="Fallback-active" if idx == 0 else None,
                    )
            else:
                ax.scatter(
                    sub[x_col],
                    sub[col],
                    color="#111111",
                    marker="o",
                    s=30,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.5,
                    label="Data" if idx == 0 else None,
                )

        ax.set_ylim(y_lim)
        ax.set_title(slice_title_fmt.format(s_val), fontsize=10)
        ax.set_xlabel(x_label, fontsize=9)
        if idx % ncols == 0:
            ax.set_ylabel(label, fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide any leftover blank subplot slots if the grid isn't completely full.
    for idx in range(len(curves), nrows * ncols):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        ax.set_visible(False)

    # Put one clean shared legend above all subplots (collect from every axis so both
    # Feasible and Fallback-active markers show up even if subplot 0 has only one type).
    handles_map: Dict[str, Any] = {}
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        hs, ls = ax.get_legend_handles_labels()
        for h_item, l_item in zip(hs, ls):
            if l_item not in handles_map:
                handles_map[l_item] = h_item
    if handles_map:
        fig.legend(
            handles_map.values(),
            handles_map.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=len(handles_map),
            fontsize=9,
            frameon=False,
        )

    axis_short = "h" if x_col == "h_target" else r"$v_{\mathrm{rel}}$"
    fig.suptitle(
        f"{label} vs. {axis_short}  [{gp.kernel_type}]  —  "
        f"LOO R²={gp.loo_r2:+.3f}, RMSE={gp.loo_rmse:.3f}, 95% cov={gp.loo_ci95_coverage * 100:.1f}%",
        fontsize=11.5,
        y=0.985,
    )
    # Leave headroom at the top for the title and shared legend.
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])

    out_str = os.path.abspath(str(out_path))
    os.makedirs(os.path.dirname(out_str), exist_ok=True)
    fig.savefig(out_str, bbox_inches="tight")
    if not show:
        fig.clear()
    return out_str


def plot_learned_curves_vs_h(
    model: GPRControllerModel,
    df: pd.DataFrame,
    out_dir: Union[str, Path],
    max_curves: Optional[int] = None,
    show: bool = False,
) -> List[str]:
    """Generate 4 images (`<param>_vs_h.png`): one subplot per `v_rel` slice."""
    work = _prepare_target_columns(df)
    all_v = np.sort(np.unique(work["v_rel_target"].to_numpy(dtype=np.float64)))
    if max_curves is not None and max_curves > 0:
        v_slices = _select_representative_values(all_v, max_curves=max_curves)
    else:
        v_slices = all_v

    out_dir_path = Path(out_dir)
    os.makedirs(out_dir_path, exist_ok=True)
    saved: List[str] = []
    for col, _, label in TARGET_SPECS:
        saved.append(
            _plot_parameter_slice_grid(
                model=model,
                work=work,
                col=col,
                label=label,
                x_col="h_target",
                x_label=r"$h$ [m]",
                slice_col="v_rel_target",
                slice_vals=v_slices,
                slice_title_fmt=r"$v_{{\mathrm{{rel}}}} = {:+.2f}$ m/s",
                out_path=out_dir_path / f"{col}_vs_h.png",
                line_color="#1f77b4",
                prefer_five=False,
                show=show,
            )
        )
    return saved


def plot_learned_curves_vs_vrel(
    model: GPRControllerModel,
    df: pd.DataFrame,
    out_dir: Union[str, Path],
    max_curves: Optional[int] = None,
    show: bool = False,
) -> List[str]:
    """Generate 4 images (`<param>_vs_vrel.png`): one subplot per `h` slice."""
    work = _prepare_target_columns(df)
    all_h = np.sort(np.unique(work["h_target"].to_numpy(dtype=np.float64)))
    if max_curves is not None and max_curves > 0:
        h_slices = _select_representative_values(all_h, max_curves=max_curves)
    else:
        h_slices = all_h

    out_dir_path = Path(out_dir)
    os.makedirs(out_dir_path, exist_ok=True)
    saved: List[str] = []
    for col, _, label in TARGET_SPECS:
        saved.append(
            _plot_parameter_slice_grid(
                model=model,
                work=work,
                col=col,
                label=label,
                x_col="v_rel_target",
                x_label=r"$v_{\mathrm{rel}}$ [m/s]",
                slice_col="h_target",
                slice_vals=h_slices,
                slice_title_fmt=r"$h = {:+.3f}$ m",
                out_path=out_dir_path / f"{col}_vs_vrel.png",
                line_color="#008080",
                prefer_five=True,
                show=show,
            )
        )
    return saved


def plot_2d_mean_and_uncertainty(
    model: GPRControllerModel,
    df: pd.DataFrame,
    out_path: Union[str, Path],
    grid_n: int = 80,
    show: bool = False,
) -> str:
    """Save a 4x2 overview image: predicted 2D surface (left) and 95% uncertainty (right)."""
    work = _prepare_target_columns(df)
    h_min, h_max = float(work["h_target"].min()), float(work["h_target"].max())
    v_min, v_max = float(work["v_rel_target"].min()), float(work["v_rel_target"].max())

    # Evaluate the GP across a fine 80x80 grid covering the entire `(h, v_rel)` domain.
    h_lin = np.linspace(h_min, h_max, grid_n)
    v_lin = np.linspace(v_min, v_max, grid_n)
    VV, HH = np.meshgrid(v_lin, h_lin)
    preds = model.predict_log(HH, VV, return_obs_std=False)

    has_feas = "cell_feasible" in work.columns
    fig, _ = _make_figure(figsize=(12, 16), dpi=130, show=show)

    for row_idx, (col, _, label) in enumerate(TARGET_SPECS):
        mu, std = preds[col]
        ci95 = 1.96 * std
        gp = model.models[col]

        # Left panel: smooth learned mean surface + original training points.
        ax_m = fig.add_subplot(4, 2, 2 * row_idx + 1)
        im_m = ax_m.contourf(VV, HH, mu, levels=24, cmap="viridis")
        fig.colorbar(im_m, ax=ax_m, fraction=0.046, pad=0.04)
        if has_feas:
            sub_f = work[work["cell_feasible"].astype(bool)]
            sub_i = work[~work["cell_feasible"].astype(bool)]
            if not sub_f.empty:
                ax_m.scatter(sub_f["v_rel_target"], sub_f["h_target"], s=14, c="white", edgecolors="black", linewidths=0.4, alpha=0.8)
            if not sub_i.empty:
                ax_m.scatter(sub_i["v_rel_target"], sub_i["h_target"], s=16, c="black", marker="x", linewidths=0.8, alpha=0.75)
        else:
            ax_m.scatter(work["v_rel_target"], work["h_target"], s=14, c="white", edgecolors="black", linewidths=0.4, alpha=0.8)
        ax_m.set_xlabel(r"$v_{\mathrm{rel}}$ [m/s]")
        ax_m.set_ylabel(r"$h$ [m]")
        ax_m.set_title(f"{label} — Posterior Mean (LOO R²={gp.loo_r2:+.3f})", fontsize=10)

        # Right panel: how wide the +/- 95% confidence band is everywhere on the map.
        # Brighter regions mean bigger gaps between training points (less certainty).
        ax_s = fig.add_subplot(4, 2, 2 * row_idx + 2)
        im_s = ax_s.contourf(VV, HH, ci95, levels=24, cmap="magma")
        fig.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.04)
        ax_s.scatter(work["v_rel_target"], work["h_target"], s=10, c="white", alpha=0.55, edgecolors="none")
        ax_s.set_xlabel(r"$v_{\mathrm{rel}}$ [m/s]")
        ax_s.set_ylabel(r"$h$ [m]")
        ax_s.set_title(f"{label} — 95% CI Half-Width ($1.96\\,\\sigma_f$)", fontsize=10)

    fig.tight_layout()
    out_str = os.path.abspath(str(out_path))
    os.makedirs(os.path.dirname(out_str), exist_ok=True)
    fig.savefig(out_str, bbox_inches="tight")
    if not show:
        fig.clear()
    return out_str


# ==============================================================================
# Main command-line workflow
# ==============================================================================

def main(argv: Optional[List[str]] = None) -> None:
    """Load CSV -> train 4 GPs -> print summary -> save `.npz` -> generate plots."""
    # 1. Parse command-line options.
    parser = argparse.ArgumentParser(description="Train ARD GPR models and plot learned curves + 95% CIs")
    parser.add_argument("--csv", type=str, default="gpr_training_dataset.csv", help="Input GPR training CSV")
    parser.add_argument("--model-out", type=str, default="gpr_model.npz", help="Output model archive (.npz)")
    parser.add_argument("--plot-dir", type=str, default="images/gpr", help="Output directory for generated PNG plots")
    parser.add_argument(
        "--kernel",
        type=str,
        choices=["matern32", "matern52", "rbf", "auto"],
        default="matern32",
        help="ARD kernel type ('auto' picks best LOO R^2 per target)",
    )
    parser.add_argument(
        "--hetero-weight",
        type=float,
        default=0.0,
        help="Weight on per-cell std_log_*^2 added to diagonal observation variance (0 = homoscedastic)",
    )
    parser.add_argument(
        "--feasible-only",
        action="store_true",
        help="Train only on rows with cell_feasible == True",
    )
    parser.add_argument(
        "--h-warp",
        type=str,
        choices=["asinh", "log", "none"],
        default="asinh",
        help="Monotone warp on `h` to match non-uniform grid density ('asinh' recommended, 'log', or 'none')",
    )
    parser.add_argument(
        "--h-warp-scale",
        type=float,
        default=0.10,
        help="Scale/offset parameter [m] for the `h` warp (e.g. 0.10 for asinh(h/0.10))",
    )
    parser.add_argument(
        "--max-curves",
        type=int,
        default=None,
        help="Optional cap on slice subplots per figure (default: plot all unique slices)",
    )
    parser.add_argument("--show", action="store_true", help="Display plots interactively in addition to saving PNGs")
    args = parser.parse_args(argv)

    # 2. Load the training table built by `build_gpr_dataset.py`.
    csv_path = resolve_path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Training dataset CSV not found: {args.csv} (resolved to {csv_path})")

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from: {csv_path}")

    # 3. Fit all 4 GP models.
    model = GPRControllerModel.fit_from_dataframe(
        df,
        kernel=args.kernel,
        hetero_weight=args.hetero_weight,
        feasible_only=args.feasible_only,
        h_warp=args.h_warp,
        h_warp_scale=args.h_warp_scale,
    )

    # 4. Save the trained model to disk as a portable `.npz` archive.
    model_out = Path(args.model_out)
    if not model_out.is_absolute():
        model_out = Path.cwd() / model_out
    saved_model = model.save(model_out)

    # 5. Print a compact summary table of what each GP learned and how accurate it is.
    print(
        f"\n=== Trained ARD GPR Summary (n={model.metadata['n_train']}, "
        f"kernel={args.kernel}, h_warp={args.h_warp}({args.h_warp_scale}), "
        f"hetero_weight={args.hetero_weight}) ==="
    )
    print(
        f"{'target':<15s} {'kernel':<9s} {'sf':>6s} {'sn':>6s} {'ell_h':>6s} {'ell_v':>6s} "
        f"{'SNR':>6s} {'LOO R2':>8s} {'RMSE':>7s} {'95%cov':>7s}"
    )
    for col, _, _ in TARGET_SPECS:
        gp = model.models[col]
        print(
            f"{col:<15s} {gp.kernel_type:<9s} {np.sqrt(gp.sf2):6.3f} {np.sqrt(gp.sn2):6.3f} "
            f"{gp.length_scales[0]:6.2f} {gp.length_scales[1]:6.2f} {gp.snr:6.2f} "
            f"{gp.loo_r2:+8.3f} {gp.loo_rmse:7.3f} {gp.loo_ci95_coverage * 100:6.1f}%"
        )

    print(f"\nSaved model archive to: {saved_model}")

    # 6. Draw and save all plots (4 vs h, 4 vs v_rel, and 1 combined 2D overview).
    plot_df = df[df["cell_feasible"].astype(bool)].copy() if (args.feasible_only and "cell_feasible" in df.columns) else df
    plot_dir = Path(args.plot_dir)
    if not plot_dir.is_absolute():
        plot_dir = Path.cwd() / plot_dir
    os.makedirs(plot_dir, exist_ok=True)

    saved_h = plot_learned_curves_vs_h(model, plot_df, plot_dir, max_curves=args.max_curves, show=args.show)
    saved_v = plot_learned_curves_vs_vrel(model, plot_df, plot_dir, max_curves=args.max_curves, show=args.show)
    p_2d = plot_2d_mean_and_uncertainty(model, plot_df, plot_dir / "surfaces_2d.png", show=args.show)

    print("Saved plots:")
    for p in [*saved_h, *saved_v, p_2d]:
        print(f"  - {p}")

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
