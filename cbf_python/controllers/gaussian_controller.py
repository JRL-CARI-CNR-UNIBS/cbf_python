"""
Gaussian mixture parameter blending CBF controller and configuration.

This module implements continuous parameter adaptation using a Gaussian Mixture Model (GMM)
or Radial Basis Function network over the feature state:
    x_feat = [h, d, v_rel]^T in R^3
where:
    - h: Control barrier function margin [m]
    - d: Minimum separation distance [m]
    - v_rel: Relative velocity along the line of sight [m/s]

Theoretical Overview:
    A set of N predefined Gaussian clusters {N(mu_i, Sigma_i)}_{i=1}^N partition the operational
    state space into distinct interaction regimes (e.g. nominal tracking, moderate deceleration,
    close-proximity evasion). Each cluster carries a dedicated set of controller objective weights
    lambda_ref_i and barrier gain gamma_ref_i.
    At runtime, the controller evaluates the multivariate Gaussian density for each cluster:
        w_raw_i = (1 / sqrt((2*pi)^3 * |Sigma_i|)) * exp(-0.5 * (x - mu_i)^T * Sigma_i^-1 * (x - mu_i))
    Normalizing the weights:
        w_i = w_raw_i / sum_k w_raw_k
    yields a partition of unity, producing smoothly blended parameters:
        lambda = sum_i w_i * lambda_ref_i
        gamma = sum_i w_i * gamma_ref_i
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Any
import math
import numpy as np
from numba import njit
from scipy.stats import norm
import matplotlib.pyplot as plt

from cbf_python.controllers.base_optimal_controller import (
    BCFOptimalController,
    ControllerConfig,
)


@njit(cache=True, fastmath=False)
def _eval_gaussian_weights_njit(
    h: float,
    d: float,
    v_rel: float,
    means: np.ndarray,
    inv_covs: np.ndarray,
    norm_consts: np.ndarray,
    lambda_refs: np.ndarray,
):
    """Evaluate Gaussian mixture normalized weights and blend [pos, vel, acc, scaling, gamma]."""
    n_sets = means.shape[0]
    if n_sets == 0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    raw_w = np.empty(n_sets, dtype=np.float64)
    total_w = 0.0
    for i in range(n_sets):
        d0 = h - means[i, 0]
        d1 = d - means[i, 1]
        d2 = v_rel - means[i, 2]
        ic = inv_covs[i]
        m0 = ic[0, 0] * d0 + ic[0, 1] * d1 + ic[0, 2] * d2
        m1 = ic[1, 0] * d0 + ic[1, 1] * d1 + ic[1, 2] * d2
        m2 = ic[2, 0] * d0 + ic[2, 1] * d1 + ic[2, 2] * d2
        quad = d0 * m0 + d1 * m1 + d2 * m2
        w = norm_consts[i] * math.exp(-0.5 * quad)
        raw_w[i] = w
        total_w += w

    if total_w == 0.0 or not math.isfinite(total_w):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    inv_total = 1.0 / total_w
    l_pos = 0.0
    l_vel = 0.0
    l_acc = 0.0
    l_sca = 0.0
    gamma = 0.0
    for i in range(n_sets):
        wn = raw_w[i] * inv_total
        l_pos += wn * lambda_refs[i, 0]
        l_vel += wn * lambda_refs[i, 1]
        l_acc += wn * lambda_refs[i, 2]
        l_sca += wn * lambda_refs[i, 3]
        gamma += wn * lambda_refs[i, 4]
    return True, l_pos, l_vel, l_acc, l_sca, gamma


@dataclass
class GaussianSet:
    """Represents a Gaussian parameter cluster in state space (h, d, v_rel)."""

    means: Dict[str, float] = field(
        default_factory=lambda: {"h": 0.0, "d": 0.0, "v_rel": 0.0}
    )
    covariance: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.01)
    inv_covariance: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.01)
    norm_const: float = 0.0
    lambda_ref: Dict[str, float] = field(
        default_factory=lambda: {
            "pos": 0.0,
            "vel": 0.0,
            "acc": 0.0,
            "scaling": 0.0,
            "gamma": 0.0,
        }
    )

    def __str__(self) -> str:
        """Format GaussianSet properties into a readable string."""
        def fmt_arr(arr: np.ndarray) -> str:
            formatted = np.array2string(arr, precision=4, suppress_small=True, separator=", ")
            return formatted.replace("\n", "\n      ")

        means_str = ", ".join([f"'{k}': {v:.4g}" for k, v in self.means.items()])
        lambdas_str = ", ".join([f"'{k}': {v:.4g}" for k, v in self.lambda_ref.items()])

        return (
            f"    means         : {{ {means_str} }}\n"
            f"    norm_const    : {self.norm_const:.4g}\n"
            f"    lambda_ref    : {{ {lambdas_str} }}\n"
            f"    covariance    :\n      {fmt_arr(self.covariance)}\n"
            f"    inv_covariance:\n      {fmt_arr(self.inv_covariance)}"
        )


@dataclass
class GaussianControllerConfig(ControllerConfig):
    """Configuration for Gaussian mixture parameter blending."""

    gaussian_sets: List[GaussianSet] = field(default_factory=list)
    n_gaussian_sets: int = 0

    def __str__(self) -> str:
        base_str = super().__str__().replace("ControllerConfig:", "GaussianControllerConfig:")
        gauss_str = f"\n\n  -- Gaussian Sets (Total: {self.n_gaussian_sets}) --"
        if not self.gaussian_sets:
            gauss_str += "\n  [No Gaussian Sets Defined]"
        else:
            for i, g_set in enumerate(self.gaussian_sets):
                gauss_str += f"\n  Set {i + 1}:\n{g_set}"
        return base_str + gauss_str

    def _pack_gaussian_arrays(self) -> None:
        """Pack Gaussian cluster parameters into contiguous float64 arrays for Numba evaluation."""
        n = len(self.gaussian_sets)
        self._means = np.empty((n, 3), dtype=np.float64)
        self._inv_covs = np.empty((n, 3, 3), dtype=np.float64)
        self._norm_consts = np.empty(n, dtype=np.float64)
        self._lambda_refs = np.empty((n, 5), dtype=np.float64)
        for i, g_set in enumerate(self.gaussian_sets):
            self._means[i, 0] = g_set.means["h"]
            self._means[i, 1] = g_set.means["d"]
            self._means[i, 2] = g_set.means["v_rel"]
            self._inv_covs[i, :, :] = g_set.inv_covariance
            self._norm_consts[i] = g_set.norm_const
            self._lambda_refs[i, 0] = g_set.lambda_ref["pos"]
            self._lambda_refs[i, 1] = g_set.lambda_ref["vel"]
            self._lambda_refs[i, 2] = g_set.lambda_ref["acc"]
            self._lambda_refs[i, 3] = g_set.lambda_ref["scaling"]
            self._lambda_refs[i, 4] = g_set.lambda_ref["gamma"]

    def precompute_gaussian_parameters(self) -> None:
        """Compute inverse covariance matrices, normalization constants, and contiguous Numba buffers."""
        for g_set in self.gaussian_sets:
            cov = g_set.covariance
            g_set.inv_covariance = np.linalg.inv(cov)
            det_cov = np.linalg.det(cov)
            # 1 / sqrt((2*pi)^3 * |Sigma|)
            g_set.norm_const = 1.0 / np.sqrt(((2.0 * np.pi) ** 3) * det_cov)
        self._pack_gaussian_arrays()

    def plot_gaussians(self) -> None:
        """Plot 1D marginal distributions for h, d, and v_rel for each set."""
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        for g_set in self.gaussian_sets:
            mu_h, mu_d, mu_v = list(g_set.means.values())
            var_h = g_set.covariance[0, 0]
            var_d = g_set.covariance[1, 1]
            var_v = g_set.covariance[2, 2]

            std_h = np.sqrt(var_h)
            std_d = np.sqrt(var_d)
            std_v = np.sqrt(var_v)

            x_h = np.linspace(mu_h - 4 * std_h, mu_h + 4 * std_h, 100)
            x_d = np.linspace(mu_d - 4 * std_d, mu_d + 4 * std_d, 100)
            x_v = np.linspace(mu_v - 4 * std_v, mu_v + 4 * std_v, 100)

            pdf_h = norm.pdf(x_h, mu_h, std_h)
            pdf_d = norm.pdf(x_d, mu_d, std_d)
            pdf_v = norm.pdf(x_v, mu_v, std_v)

            axs[0].plot(x_h, pdf_h, "b-", lw=2, label=f"N(mu={mu_h:.2f}, sigma={std_h:.2f})")
            axs[0].fill_between(x_h, pdf_h, alpha=0.2, color="blue")
            axs[0].set_title("Marginal Distribution: h")
            axs[0].set_xlabel("h [m]")
            axs[0].set_ylabel("PDF")
            axs[0].legend()
            axs[0].grid(True, alpha=0.3)

            axs[1].plot(x_d, pdf_d, "g-", lw=2, label=f"N(mu={mu_d:.2f}, sigma={std_d:.2f})")
            axs[1].fill_between(x_d, pdf_d, alpha=0.2, color="green")
            axs[1].set_title("Marginal Distribution: d")
            axs[1].set_xlabel("d [m]")
            axs[1].legend()
            axs[1].grid(True, alpha=0.3)

            axs[2].plot(x_v, pdf_v, "r-", lw=2, label=f"N(mu={mu_v:.2f}, sigma={std_v:.2f})")
            axs[2].fill_between(x_v, pdf_v, alpha=0.2, color="red")
            axs[2].set_title("Marginal Distribution: v")
            axs[2].set_xlabel("v [m/s]")
            axs[2].legend()
            axs[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


class GaussianController(BCFOptimalController):
    """Optimal task controller with Gaussian mixture-weighted parameter interpolation."""

    def __init__(
        self,
        model_wrapper: Any,
        cfg: GaussianControllerConfig,
        useCbf: bool = True,
        keypoint_to_log: int = 7,
        n_samples: int = 50,
    ) -> None:
        super().__init__(model_wrapper, cfg, useCbf, keypoint_to_log)
        self.cfg: GaussianControllerConfig = cfg
        self.n_samples = n_samples
        self.cycles = 0

    def update_parameters(self, h: float, d: float, v_rel: float) -> None:
        """Evaluate Mahalanobis distance weights and blend controller lambdas dynamically."""
        if not hasattr(self.cfg, "_means") or self.cfg._means.shape[0] != len(self.cfg.gaussian_sets):
            self.cfg._pack_gaussian_arrays()
        valid, l_pos, l_vel, l_acc, l_sca, gamma = _eval_gaussian_weights_njit(
            float(h),
            float(d),
            float(v_rel),
            self.cfg._means,
            self.cfg._inv_covs,
            self.cfg._norm_consts,
            self.cfg._lambda_refs,
        )
        if not valid:
            return
        self.cfg.lambda_pos = float(l_pos)
        self.cfg.lambda_vel = float(l_vel)
        self.cfg.lambda_acc = float(l_acc)
        self.cfg.lambda_scaling = float(l_sca)
        self.cfg.gamma = float(gamma)
