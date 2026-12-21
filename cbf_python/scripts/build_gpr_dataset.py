"""
Build GPR Training Dataset from Optuna Grid Optimization Studies.

Supports three selection strategies:
  - ``coherent`` (recommended default):
      0. Unified feasibility band ``unfeasible_count <= u_min + max(abs_tol, rel_tol * u_min)``
         (applied for BOTH ``u_min == 0`` and ``u_min > 0``).
      1. Non-dominated Pareto front filtering (removes NSGA-III sampling-density bias).
      2. Physical safety floor & graceful smoothness ceiling (never discards smoothness filter).
      3. Joint ``(h, v_rel)`` lookahead-margin risk scheduling + deadband-normalized smooth utility.
      4. Near-optimal pool extraction + grid-wide spatial regularization (ICM) in the
         4D gauge-invariant log-parameter space:
         ``[log10(l_pos/l_scale), log10(l_vel/l_scale), log10(l_acc/l_scale), log10(gamma)]``.
  - ``smooth`` (legacy): Lexicographical adaptive relaxation over ``h`` only.
  - ``hard`` (legacy): Discrete lexicographical regime switching at ``h_crit``.
"""

from __future__ import annotations
import argparse
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sqlalchemy import create_engine, text

from cbf_python.utils.config_loader import load_yaml, resolve_path


REQUIRED_PARAM_COLS = (
    "params_lambda_pos",
    "params_lambda_vel",
    "params_lambda_acc",
    "params_gamma",
)


def _get_lambda_scaling_series(df: pd.DataFrame) -> pd.Series:
    """Resolve lambda_scaling from params (legacy) or user_attrs (fixed gauge), defaulting to 1.0."""
    has_param = "params_lambda_scaling" in df.columns and df["params_lambda_scaling"].notna().any()
    has_attr = "user_attrs_lambda_scaling" in df.columns and df["user_attrs_lambda_scaling"].notna().any()
    if has_param:
        s = df["params_lambda_scaling"].astype(float)
        if has_attr:
            s = s.fillna(df["user_attrs_lambda_scaling"].astype(float))
        return s.fillna(1.0)
    if has_attr:
        return df["user_attrs_lambda_scaling"].astype(float).fillna(1.0)
    return pd.Series(1.0, index=df.index, dtype=np.float64)


def parse_study_coords(study_name: str) -> Optional[Tuple[float, float]]:
    """Extract (h, v_rel) floats from study name like 'gpr_slice_vrel_h_m0.040_vrel_m0.50'."""
    pattern = r"h_([mp][0-9\.]+)_v(?:rel)?_([mp][0-9\.]+)"
    match = re.search(pattern, study_name)
    if not match:
        return None

    def token_to_float(tok: str) -> float:
        sign = -1.0 if tok.startswith("m") else 1.0
        return sign * float(tok[1:])

    h_val = token_to_float(match.group(1))
    v_val = token_to_float(match.group(2))
    return round(h_val, 4), round(v_val, 3)


def _get_first_valid(row: pd.Series, *keys: str, default: float = np.nan) -> float:
    """Return the first non-null float value among candidate columns in a Series."""
    for key in keys:
        if key in row and pd.notna(row[key]):
            return float(row[key])
    return default


def _resolve_metric_columns(df: pd.DataFrame) -> Tuple[str, bool, str, bool, str]:
    """Identify safety, smoothness, and infeasibility columns with legacy fallbacks."""
    safe_col = "values_safety_index_min" if "values_safety_index_min" in df.columns else "values_safety_penalty"
    is_safety_index = safe_col == "values_safety_index_min"
    smooth_col = "values_normalized_jerk" if "values_normalized_jerk" in df.columns else "values_tv_cart"
    is_normalized_jerk = smooth_col == "values_normalized_jerk"
    infeas_col = (
        "user_attrs_unfeasible_count"
        if "user_attrs_unfeasible_count" in df.columns
        else "values_unfeasible_count"
    )
    return safe_col, is_safety_index, smooth_col, is_normalized_jerk, infeas_col


def _filter_valid_trials(
    df: pd.DataFrame,
    safe_col: str,
    is_safety_index: bool,
    smooth_col: str,
    require_positive_params: bool = False,
) -> pd.DataFrame:
    """Remove timeout/divergence sentinel trials (and optionally non-positive params)."""
    valid_mask = df["values_performance"] > -9.9
    if is_safety_index:
        valid_mask &= df[safe_col] > -9.9
    valid_mask &= df[smooth_col] < 900.0
    if require_positive_params:
        for col in REQUIRED_PARAM_COLS:
            if col in df.columns:
                valid_mask &= np.isfinite(df[col]) & (df[col] > 0.0)
        l_scale = _get_lambda_scaling_series(df)
        valid_mask &= np.isfinite(l_scale) & (l_scale > 0.0)
    if not valid_mask.any():
        raise ValueError("No valid (non-sentinel) trials remaining.")
    return df[valid_mask].copy()


def _apply_smoothness_gate_with_fallback(
    df: pd.DataFrame,
    smooth_col: str,
    smooth_cutoff: float,
    fallback_quantile: float,
    label: str,
) -> pd.DataFrame:
    """Filter trials by smooth_cutoff, falling back gracefully to quantile (never dropping smoothness)."""
    filtered = df[df[smooth_col] <= smooth_cutoff].copy()
    if not filtered.empty:
        return filtered

    q_cut = float(df[smooth_col].quantile(fallback_quantile))
    print(
        f"Warning: {label} smoothness ceiling {smooth_cutoff:.3f} below min "
        f"{float(df[smooth_col].min()):.3f}; relaxing to q={fallback_quantile:.2f} ({q_cut:.3f})."
    )
    filtered = df[df[smooth_col] <= q_cut].copy()
    if not filtered.empty:
        return filtered
    return df.nsmallest(1, smooth_col).copy()


def _range_perf_threshold(perf_series: pd.Series, perf_ratio: float) -> float:
    """Compute a continuous, shift-invariant range-based performance threshold."""
    p_max = float(perf_series.max())
    p_min = float(perf_series.min())
    if p_max <= p_min:
        return p_max
    return p_max - (p_max - p_min) * (1.0 - perf_ratio)


def compute_h_eff(h_target: float, v_rel_target: float, lookahead_tau: float = 0.25) -> float:
    """Compute first-order lookahead effective safety margin h_eff = h + tau * min(0, v_rel)."""
    return float(h_target + lookahead_tau * min(0.0, v_rel_target))


def compute_safety_weight(
    h_eff: float,
    h0: float = 0.15,
    sigmoid_scale: float = 0.10,
    w_min: float = 0.15,
    w_max: float = 0.85,
) -> float:
    """Map effective safety margin h_eff smoothly to safety weight in [w_min, w_max]."""
    scale = max(float(sigmoid_scale), 1e-6)
    exponent = float(np.clip((h_eff - h0) / scale, -60.0, 60.0))
    sig = 1.0 / (1.0 + np.exp(exponent))
    return float(w_min + (w_max - w_min) * sig)


def extract_pareto_front(
    df: pd.DataFrame,
    safe_col: str,
    is_safety_index: bool,
    smooth_col: str,
    infeas_col: str,
) -> pd.DataFrame:
    """Extract non-dominated trials maximizing [perf, +safe(-penalty), -smooth, -infeas]."""
    if len(df) <= 1:
        return df.copy()

    safe_vals = df[safe_col].to_numpy(dtype=np.float64)
    if not is_safety_index:
        safe_vals = -safe_vals

    M = np.column_stack(
        [
            df["values_performance"].to_numpy(dtype=np.float64),
            safe_vals,
            -df[smooth_col].to_numpy(dtype=np.float64),
            -df[infeas_col].to_numpy(dtype=np.float64),
        ]
    )

    order = np.argsort(-M[:, 0], kind="mergesort")
    M_sorted = M[order]

    # Store non-dominated rows in a preallocated buffer for fast vectorized checks
    nd_buf = np.empty_like(M_sorted)
    keep_idx: List[int] = []
    n_nd = 0

    for pos in range(len(M_sorted)):
        row = M_sorted[pos]
        if n_nd > 0:
            active = nd_buf[:n_nd]
            ge = np.all(active >= row, axis=1)
            if np.any(ge):
                # Since rows are sorted descending in col 0, any active row with ge also
                # dominates strictly unless it is exactly equal in all 4 objectives.
                gt = np.any(active[ge] > row, axis=1)
                if np.any(gt):
                    continue
        nd_buf[n_nd] = row
        n_nd += 1
        keep_idx.append(int(order[pos]))

    return df.iloc[keep_idx].copy()


def compute_gauge_invariant_coords(df: pd.DataFrame) -> np.ndarray:
    """Compute 4D identifiable log-parameter coordinates for each row in df.

    Returns array of shape (N, 4):
        [log10(lambda_pos / lambda_scaling),
         log10(lambda_vel / lambda_scaling),
         log10(lambda_acc / lambda_scaling),
         log10(gamma)]
    """
    log_scale = np.log10(_get_lambda_scaling_series(df).to_numpy(dtype=np.float64))
    log_pos = np.log10(df["params_lambda_pos"].to_numpy(dtype=np.float64)) - log_scale
    log_vel = np.log10(df["params_lambda_vel"].to_numpy(dtype=np.float64)) - log_scale
    log_acc = np.log10(df["params_lambda_acc"].to_numpy(dtype=np.float64)) - log_scale
    log_gam = np.log10(df["params_gamma"].to_numpy(dtype=np.float64))
    return np.column_stack([log_pos, log_vel, log_acc, log_gam])


def _normalize_with_deadband(
    values: np.ndarray,
    deadband: float,
    higher_is_better: bool = True,
) -> np.ndarray:
    """Robustly normalize values to [0, 1] using 5th-95th percentiles with a noise deadband."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = np.quantile(arr, [0.05, 0.95])
    if (hi - lo) < deadband:
        return np.ones_like(arr, dtype=np.float64)
    normed = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return normed if higher_is_better else (1.0 - normed)


def build_cell_candidate_pool(
    df: pd.DataFrame,
    h_target: float,
    v_rel_target: float,
    coh_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the feasible, Pareto-filtered, near-optimal candidate pool for one (h, v_rel) cell."""
    if df.empty:
        raise ValueError("Cannot build candidate pool from an empty trials DataFrame.")

    safe_col, is_safety_index, smooth_col, is_normalized_jerk, infeas_col = _resolve_metric_columns(df)
    df_valid = _filter_valid_trials(
        df,
        safe_col=safe_col,
        is_safety_index=is_safety_index,
        smooth_col=smooth_col,
        require_positive_params=True,
    )

    # Step 0: Unified feasibility band (applied for BOTH u_min == 0 and u_min > 0)
    infeas_tol_abs = float(coh_cfg.get("infeas_tol_abs", 2))
    infeas_tol_rel = float(coh_cfg.get("infeas_tol_rel", 0.05))
    u_vals = df_valid[infeas_col].to_numpy(dtype=np.float64)
    u_min = float(np.min(u_vals))
    u_tol = max(infeas_tol_abs, infeas_tol_rel * u_min)
    df_feas = df_valid[u_vals <= (u_min + u_tol)].copy()
    if df_feas.empty:
        df_feas = df_valid[u_vals == u_min].copy()

    cell_feasible = bool(u_min <= 0.0)
    safety_iqr = float(df_feas[safe_col].quantile(0.95) - df_feas[safe_col].quantile(0.05))

    # Step 1: Non-dominated Pareto filtering (removes NSGA-III sampling-density bias)
    use_pareto = bool(coh_cfg.get("use_pareto_front", True))
    min_pool_size = int(coh_cfg.get("min_pool_size", 10))
    if use_pareto and len(df_feas) > 1:
        df_pf = extract_pareto_front(
            df_feas,
            safe_col=safe_col,
            is_safety_index=is_safety_index,
            smooth_col=smooth_col,
            infeas_col=infeas_col,
        )
        df_work = df_pf if not df_pf.empty else df_feas.copy()
    else:
        df_work = df_feas.copy()

    # Step 2: Physical safety floor & graceful smoothness ceiling
    safety_floor = coh_cfg.get("safety_floor", 0.0)
    if is_safety_index and safety_floor is not None:
        sf_val = float(safety_floor)
        if (df_work[safe_col] >= sf_val).any():
            df_work = df_work[df_work[safe_col] >= sf_val].copy()

    if is_normalized_jerk:
        max_smooth = float(coh_cfg.get("max_normalized_jerk", 2.5))
    else:
        max_smooth = float(coh_cfg.get("max_tv_cart", 25.0))
    fallback_q = float(coh_cfg.get("fallback_smooth_quantile", 0.30))
    df_work = _apply_smoothness_gate_with_fallback(
        df_work,
        smooth_col=smooth_col,
        smooth_cutoff=max_smooth,
        fallback_quantile=fallback_q,
        label=f"coherent (h={h_target}, v_rel={v_rel_target})",
    )

    # Step 3: Joint (h, v_rel) lookahead risk scheduling & smooth utility
    lookahead_tau = float(coh_cfg.get("lookahead_tau", 0.25))
    h0 = float(coh_cfg.get("h0", 0.15))
    sigmoid_scale = float(coh_cfg.get("sigmoid_scale", 0.10))
    w_safe_min = float(coh_cfg.get("w_safe_min", 0.15))
    w_safe_max = float(coh_cfg.get("w_safe_max", 0.85))
    w_jerk = float(coh_cfg.get("w_jerk", 0.30))
    w_infeas = float(coh_cfg.get("w_infeas", 0.05))
    safety_deadband = float(coh_cfg.get("safety_deadband", 0.005))
    perf_deadband = float(coh_cfg.get("perf_deadband", 0.001))
    jerk_deadband = float(coh_cfg.get("jerk_deadband", 0.05))

    h_eff = compute_h_eff(h_target, v_rel_target, lookahead_tau=lookahead_tau)
    w_safe = compute_safety_weight(
        h_eff,
        h0=h0,
        sigmoid_scale=sigmoid_scale,
        w_min=w_safe_min,
        w_max=w_safe_max,
    )
    w_perf = 1.0 - w_safe

    norm_p = _normalize_with_deadband(
        df_work["values_performance"].to_numpy(dtype=np.float64),
        deadband=perf_deadband,
        higher_is_better=True,
    )
    norm_s = _normalize_with_deadband(
        df_work[safe_col].to_numpy(dtype=np.float64),
        deadband=safety_deadband,
        higher_is_better=is_safety_index,
    )
    norm_j = _normalize_with_deadband(
        df_work[smooth_col].to_numpy(dtype=np.float64),
        deadband=jerk_deadband,
        higher_is_better=False,
    )
    norm_infeas = (df_work[infeas_col].to_numpy(dtype=np.float64) - u_min) / max(1.0, u_tol)

    denom = max(1e-9, w_perf + w_safe + w_jerk)
    utility = (w_perf * norm_p + w_safe * norm_s + w_jerk * norm_j - w_infeas * norm_infeas) / denom

    # Step 4: Near-optimal candidate pool extraction
    pool_epsilon = float(coh_cfg.get("pool_epsilon", 0.05))
    u_max = float(np.max(utility))
    u_score_min = float(np.min(utility))
    thresh = u_max - pool_epsilon * max(1e-6, u_max - u_score_min)
    keep_mask = utility >= thresh

    target_min = min(min_pool_size, len(df_work))
    if int(np.sum(keep_mask)) < target_min:
        top_idx = np.argsort(-utility, kind="mergesort")[:target_min]
        pool_df = df_work.iloc[top_idx].reset_index(drop=True)
        pool_utility = utility[top_idx]
    else:
        pool_df = df_work.iloc[keep_mask].reset_index(drop=True)
        pool_utility = utility[keep_mask]

    Z = compute_gauge_invariant_coords(pool_df)
    z_std = np.std(Z, axis=0) if len(Z) > 1 else np.zeros(4, dtype=np.float64)

    return {
        "pool_df": pool_df,
        "utility": pool_utility,
        "Z": Z,
        "z_std": z_std,
        "h_eff": h_eff,
        "w_safe": w_safe,
        "cell_min_unfeasible": int(round(u_min)),
        "cell_feasible": cell_feasible,
        "safety_iqr": safety_iqr,
        "pool_size": int(len(pool_df)),
        "infeas_band_upper": float(u_min + u_tol),
    }


def select_spatially_coherent_grid(
    cell_pools: Dict[Tuple[float, float], Dict[str, Any]],
    spatial_reg_weight: float = 0.025,
    icm_sweeps: int = 20,
) -> Dict[Tuple[float, float], int]:
    """Select one trial per grid cell jointly using ICM coordinate descent in 4D log-param space."""
    if not cell_pools:
        return {}

    keys = sorted(cell_pools.keys())
    sel: Dict[Tuple[float, float], int] = {k: int(np.argmax(cell_pools[k]["utility"])) for k in keys}

    if len(keys) <= 1 or spatial_reg_weight <= 0.0 or icm_sweeps <= 0:
        return sel

    all_Z = np.vstack([cell_pools[k]["Z"] for k in keys])
    z_scales = np.maximum(np.std(all_Z, axis=0), 0.1)

    hs = sorted(set(k[0] for k in keys))
    vs = sorted(set(k[1] for k in keys))
    h_idx = {h: i for i, h in enumerate(hs)}
    v_idx = {v: i for i, v in enumerate(vs)}

    h_std = max(float(np.std(hs)), 1e-6)
    v_std = max(float(np.std(vs)), 1e-6)

    # Precompute existing 4-connected grid neighbors and inverse-distance weights
    neighbors: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]] = {}
    for k in keys:
        hi, vi = h_idx[k[0]], v_idx[k[1]]
        nbr_list: List[Tuple[Tuple[float, float], float]] = []
        for dh, dv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = hi + dh, vi + dv
            if 0 <= ni < len(hs) and 0 <= nj < len(vs):
                nk = (hs[ni], vs[nj])
                if nk in cell_pools:
                    dist_hv = float(np.hypot((nk[0] - k[0]) / h_std, (nk[1] - k[1]) / v_std))
                    w = 1.0 / max(dist_hv, 1e-3)
                    nbr_list.append((nk, w))
        neighbors[k] = nbr_list

    for _ in range(icm_sweeps):
        changed = 0
        for k in keys:
            nbr_list = neighbors[k]
            if not nbr_list:
                continue
            pool = cell_pools[k]
            Z = pool["Z"]
            if len(Z) <= 1:
                continue

            total_w = sum(w for _, w in nbr_list)
            sq_dist_weighted = np.zeros(len(Z), dtype=np.float64)
            for nk, w in nbr_list:
                z_nbr = cell_pools[nk]["Z"][sel[nk]]
                diff = (Z - z_nbr) / z_scales
                sq_dist_weighted += w * np.sum(diff * diff, axis=1)
            sq_dist_mean = sq_dist_weighted / total_w

            scores = pool["utility"] - spatial_reg_weight * sq_dist_mean
            best_idx = int(np.argmax(scores))
            if best_idx != sel[k]:
                sel[k] = best_idx
                changed += 1

        if changed == 0:
            break

    return sel


def select_lexicographic_trial(
    df: pd.DataFrame,
    h_target: float,
    lex_cfg: Dict[str, Any],
) -> pd.Series:
    """Select the best trial from a multi-objective study using legacy lexicographical criteria.

    Supports:
      - Hard switching (hard_switching=True): Discrete order swap at h_crit.
          * h < h_crit:  Safety -> Smoothness -> Performance -> Infeasibility
          * h >= h_crit: Performance -> Smoothness -> Safety -> Infeasibility
      - Smooth switching (hard_switching=False): Continuous adaptive relaxation of tolerances
        as a function of safety margin h.
    """
    if df.empty:
        raise ValueError("Cannot select from an empty trials DataFrame.")

    hard_switching = bool(lex_cfg.get("hard_switching", True))
    h_crit = float(lex_cfg.get("h_crit", 0.20))

    safe_col, is_safety_index, smooth_col, is_normalized_jerk, infeas_col = _resolve_metric_columns(df)
    df = _filter_valid_trials(df, safe_col=safe_col, is_safety_index=is_safety_index, smooth_col=smooth_col)

    if hard_switching:
        hard_cfg = lex_cfg.get("hard_regime", {})
        if h_target < h_crit:
            # -------------------------------------------------------------
            # HAZARDOUS / PROXIMITY REGIME (h < h_crit)
            # Priority: Safety -> Smoothness -> Performance -> Infeasibility
            # -------------------------------------------------------------
            prox_cfg = hard_cfg.get("proximity", {})
            safe_q = float(prox_cfg.get("safety_quantile", 0.15))
            smooth_q = float(prox_cfg.get("smoothness_quantile", 0.60))
            if is_normalized_jerk:
                max_smooth = float(prox_cfg.get("max_normalized_jerk", 2.5))
            else:
                max_smooth = float(prox_cfg.get("max_tv_cart", 25.0))
            perf_ratio = float(prox_cfg.get("performance_top_ratio", 0.75))

            # Tier 1: Safety Gate (strict)
            if is_safety_index:
                safety_cutoff = float(df[safe_col].quantile(1.0 - safe_q))
                c1 = df[df[safe_col] >= safety_cutoff].copy()
            else:
                safety_cutoff = float(df[safe_col].quantile(safe_q))
                c1 = df[df[safe_col] <= safety_cutoff].copy()
            if c1.empty:
                c1 = df.copy()

            # Tier 2: Smoothness Gate (strict jerk limit with quantile fallback)
            smooth_cutoff = min(max_smooth, float(c1[smooth_col].quantile(smooth_q)))
            c2 = _apply_smoothness_gate_with_fallback(
                c1,
                smooth_col=smooth_col,
                smooth_cutoff=smooth_cutoff,
                fallback_quantile=smooth_q,
                label=f"hard-proximity (h={h_target})",
            )

            # Tier 3: Performance Extraction Pool (range-based, continuous)
            perf_thresh = _range_perf_threshold(c2["values_performance"], perf_ratio)
            c3 = c2[c2["values_performance"] >= perf_thresh].copy()
            if c3.empty:
                c3 = c2.copy()

            # Tier 4: Infeasibility Decider & Tie-Breaker
            best_row = c3.sort_values(
                by=[infeas_col, "values_performance", smooth_col],
                ascending=[True, False, True],
            ).iloc[0]
            return best_row
        else:
            # -------------------------------------------------------------
            # NOMINAL / SAFE REGIME (h >= h_crit)
            # Priority: Performance -> Smoothness -> Safety -> Infeasibility
            # -------------------------------------------------------------
            nom_cfg = hard_cfg.get("nominal", {})
            perf_ratio = float(nom_cfg.get("performance_top_ratio", 0.95))
            smooth_q = float(nom_cfg.get("smoothness_quantile", 0.70))
            min_safe_q = float(nom_cfg.get("min_safety_quantile", 0.90))

            # Tier 1: Performance Gate (range-based, continuous)
            perf_thresh = _range_perf_threshold(df["values_performance"], perf_ratio)
            c1 = df[df["values_performance"] >= perf_thresh].copy()
            if c1.empty:
                c1 = df.copy()

            # Tier 2: Smoothness Gate (pick smoothest motions among fast candidates)
            smooth_cutoff = float(c1[smooth_col].quantile(smooth_q))
            c2 = _apply_smoothness_gate_with_fallback(
                c1,
                smooth_col=smooth_col,
                smooth_cutoff=smooth_cutoff,
                fallback_quantile=smooth_q,
                label=f"hard-nominal (h={h_target})",
            )

            # Tier 3: Safety Sanity Check (discard bottom extreme unsafe outliers)
            if is_safety_index:
                safety_cutoff = float(c2[safe_col].quantile(1.0 - min_safe_q))
                c3 = c2[c2[safe_col] >= safety_cutoff].copy()
            else:
                safety_cutoff = float(c2[safe_col].quantile(min_safe_q))
                c3 = c2[c2[safe_col] <= safety_cutoff].copy()
            if c3.empty:
                c3 = c2.copy()

            # Tier 4: Infeasibility Decider & Tie-Breaker
            best_row = c3.sort_values(
                by=[infeas_col, "values_performance", smooth_col],
                ascending=[True, False, True],
            ).iloc[0]
            return best_row

    else:
        # -------------------------------------------------------------
        # SMOOTH CONTINUOUS SWITCHING (Adaptive Relaxation over h)
        # -------------------------------------------------------------
        smooth_regime = lex_cfg.get("smooth_regime", lex_cfg)
        safe_cfg = smooth_regime.get("safety", lex_cfg.get("safety", {}))
        smooth_cfg = smooth_regime.get("smoothness", lex_cfg.get("smoothness", {}))
        perf_cfg = smooth_regime.get("performance", lex_cfg.get("performance", {}))

        # 1. Smooth Adaptive Safety Gate: q(h) = clip(q0 + beta * h, q_min, q_max)
        q0 = float(safe_cfg.get("q0", 0.10))
        beta = float(safe_cfg.get("beta", 1.5))
        q_min = float(safe_cfg.get("q_min", 0.05))
        q_max = float(safe_cfg.get("q_max", 0.85))
        q_h = float(np.clip(q0 + beta * max(0.0, h_target), q_min, q_max))

        if is_safety_index:
            safety_cutoff = float(df[safe_col].quantile(1.0 - q_h))
            c1 = df[df[safe_col] >= safety_cutoff].copy()
        else:
            safety_cutoff = float(df[safe_col].quantile(q_h))
            c1 = df[df[safe_col] <= safety_cutoff].copy()
        if c1.empty:
            c1 = df.copy()

        # 2. Smooth Adaptive Smoothness Gate (with quantile fallback)
        if is_normalized_jerk:
            base_max_smooth = float(smooth_cfg.get("base_max_normalized_jerk", 2.0))
            smooth_slope = float(smooth_cfg.get("normalized_jerk_slope", 2.5))
        else:
            base_max_smooth = float(smooth_cfg.get("base_max_tv", smooth_cfg.get("max_tv_cart", 25.0)))
            smooth_slope = float(smooth_cfg.get("tv_slope", 25.0))
        max_smooth_h = base_max_smooth + smooth_slope * max(0.0, h_target)

        base_q = float(smooth_cfg.get("base_quantile", smooth_cfg.get("quantile", 0.60)))
        q_slope = float(smooth_cfg.get("quantile_slope", 0.40))
        smooth_q_h = float(np.clip(base_q + q_slope * max(0.0, h_target), 0.50, 0.98))

        smooth_cutoff = min(max_smooth_h, float(c1[smooth_col].quantile(smooth_q_h)))
        c2 = _apply_smoothness_gate_with_fallback(
            c1,
            smooth_col=smooth_col,
            smooth_cutoff=smooth_cutoff,
            fallback_quantile=smooth_q_h,
            label=f"smooth (h={h_target})",
        )

        # 3. Smooth Adaptive Performance Pool (range-based, continuous)
        base_top_ratio = float(perf_cfg.get("base_top_ratio", perf_cfg.get("top_ratio", 0.80)))
        perf_slope = float(perf_cfg.get("slope", 0.20))
        top_ratio_h = float(np.clip(base_top_ratio + perf_slope * max(0.0, h_target), 0.70, 0.98))

        perf_thresh = _range_perf_threshold(c2["values_performance"], top_ratio_h)
        c3 = c2[c2["values_performance"] >= perf_thresh].copy()
        if c3.empty:
            c3 = c2.copy()

        # 4. Infeasibility Decider & Tie-Breaker
        best_row = c3.sort_values(
            by=[infeas_col, "values_performance", smooth_col],
            ascending=[True, False, True],
        ).iloc[0]
        return best_row


def filter_grid_studies(
    study_coords_map: Dict[str, Tuple[float, float]],
    grid_cfg: Dict[str, Any],
) -> Dict[str, Tuple[float, float]]:
    """Filter or downsample studies based on grid density parameters, always pinning upper endpoints."""
    min_h = float(grid_cfg.get("min_h", -10.0))
    max_h = float(grid_cfg.get("max_h", 10.0))
    min_v = float(grid_cfg.get("min_v_rel", grid_cfg.get("min_v", -10.0)))
    max_v = float(grid_cfg.get("max_v_rel", grid_cfg.get("max_v", 10.0)))
    step_h = int(grid_cfg.get("subsample_h_step", 1))
    step_v = int(grid_cfg.get("subsample_v_rel_step", grid_cfg.get("subsample_v_step", 1)))

    # Bounding box filter
    in_box = {
        name: (h, v)
        for name, (h, v) in study_coords_map.items()
        if (min_h <= h <= max_h) and (min_v <= v <= max_v)
    }

    if step_h <= 1 and step_v <= 1:
        return in_box

    unique_h = sorted(set(h for h, _ in in_box.values()))
    unique_v = sorted(set(v for _, v in in_box.values()))

    selected_h = set(unique_h[::step_h]) if step_h > 1 else set(unique_h)
    selected_v = set(unique_v[::step_v]) if step_v > 1 else set(unique_v)
    if step_h > 1 and unique_h:
        selected_h.add(unique_h[-1])
    if step_v > 1 and unique_v:
        selected_v.add(unique_v[-1])

    return {
        name: (h, v)
        for name, (h, v) in in_box.items()
        if (h in selected_h) and (v in selected_v)
    }


def _fit_ard_rbf_gp_loo(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Fit a pure-SciPy ARD-RBF Gaussian Process and compute exact analytic LOO-CV metrics."""
    yc = y - float(np.mean(y))
    y_var = float(np.var(yc))
    if y_var < 1e-12:
        return {"r2": 0.0, "rmse": 0.0, "snr": 0.0, "std": 0.0}

    n, d = X.shape
    bounds = [(-6.0, 4.0)] + [(-3.0, 3.0)] * d + [(-8.0, 3.0)]

    def nll(theta: np.ndarray) -> float:
        sf2 = float(np.exp(theta[0]))
        ells = np.exp(theta[1 : 1 + d])
        sn2 = float(np.exp(theta[1 + d]))
        Xs = X / ells
        K = sf2 * np.exp(-0.5 * cdist(Xs, Xs, "sqeuclidean")) + (sn2 + 1e-6) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
        return 0.5 * float(yc @ alpha) + float(np.sum(np.log(np.diag(L))))

    inits = [
        np.array([0.0] + [0.0] * d + [-2.0], dtype=np.float64),
        np.array([0.0] + [-0.5] * d + [-1.0], dtype=np.float64),
        np.array([-1.0] + [0.5] * d + [-0.5], dtype=np.float64),
    ]
    best_res = None
    for init in inits:
        res = minimize(nll, init, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    sf2 = float(np.exp(best_res.x[0]))
    ells = np.exp(best_res.x[1 : 1 + d])
    sn2 = float(np.exp(best_res.x[1 + d]))
    Xs = X / ells
    K = sf2 * np.exp(-0.5 * cdist(Xs, Xs, "sqeuclidean")) + (sn2 + 1e-6) * np.eye(n)
    try:
        Kinv = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        Kinv = np.linalg.pinv(K)
    alpha = Kinv @ yc
    diag = np.maximum(np.diag(Kinv), 1e-12)
    loo_err = alpha / diag
    r2 = 1.0 - float(np.sum(loo_err ** 2)) / max(1e-12, float(np.sum(yc ** 2)))
    rmse = float(np.sqrt(np.mean(loo_err ** 2)))
    snr = sf2 / max(sn2, 1e-9)
    return {"r2": r2, "rmse": rmse, "snr": snr, "std": float(np.std(yc))}


def compute_gpr_loo_diagnostics(out_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute exact ARD-RBF GP LOO-CV diagnostics on gauge-invariant output targets."""
    if len(out_df) < 6:
        return {}

    input_cols: List[str] = []
    for col in ("h_target", "v_rel_target"):
        if col in out_df.columns and float(out_df[col].std()) > 1e-9:
            input_cols.append(col)
    if not input_cols:
        return {}

    X_raw = out_df[input_cols].to_numpy(dtype=np.float64)
    X = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)

    metrics: Dict[str, Dict[str, float]] = {}
    for target in ("log_ratio_pos", "log_ratio_vel", "log_ratio_acc", "log_gamma"):
        if target in out_df.columns and out_df[target].notna().all():
            y = out_df[target].to_numpy(dtype=np.float64)
            metrics[target] = _fit_ard_rbf_gp_loo(X, y)
    return metrics


def save_diagnostics_plot(
    out_df: pd.DataFrame,
    plot_path: str,
    loo_metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> None:
    """Save a 2x3 heatmap diagnostics figure over (h_target, v_rel_target) using headless Agg."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = [
        ("log_ratio_pos", "log10(lambda_pos / lambda_scale)", "viridis"),
        ("log_ratio_vel", "log10(lambda_vel / lambda_scale)", "viridis"),
        ("log_ratio_acc", "log10(lambda_acc / lambda_scale)", "viridis"),
        ("log_gamma", "log10(gamma)", "plasma"),
        ("metric_safety_index_min", "safety_index_min [m]", "RdYlGn"),
        ("metric_unfeasible_count", "unfeasible_count", "magma_r"),
    ]

    fig = Figure(figsize=(16, 9), dpi=130)
    FigureCanvasAgg(fig)

    has_feasible_col = "cell_feasible" in out_df.columns
    feas_pivot = (
        out_df.pivot(index="h_target", columns="v_rel_target", values="cell_feasible").sort_index()
        if has_feasible_col
        else None
    )

    for idx, (col, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(2, 3, idx + 1)
        if col not in out_df.columns:
            ax.set_visible(False)
            continue

        piv = out_df.pivot(index="h_target", columns="v_rel_target", values=col).sort_index()
        data = piv.to_numpy(dtype=np.float64)
        im = ax.imshow(data, aspect="auto", origin="lower", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns], rotation=45, fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{h:.2f}" for h in piv.index], fontsize=8)
        ax.set_xlabel("v_rel_target [m/s]")
        ax.set_ylabel("h_target [m]")

        if loo_metrics and col in loo_metrics:
            r2 = loo_metrics[col]["r2"]
            ax.set_title(f"{title}\n(LOO R² = {r2:+.3f})", fontsize=10)
        else:
            ax.set_title(title, fontsize=10)

        # Mark cells where no zero-infeasibility trial existed
        if feas_pivot is not None:
            feas_arr = feas_pivot.reindex(index=piv.index, columns=piv.columns).to_numpy()
            for r in range(feas_arr.shape[0]):
                for c in range(feas_arr.shape[1]):
                    if pd.notna(feas_arr[r, c]) and not bool(feas_arr[r, c]):
                        ax.scatter(c, r, marker="x", s=22, c="black", linewidths=0.9, alpha=0.7)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")


def _build_dataset_row(
    s_name: str,
    h_t: float,
    v_t: float,
    best: pd.Series,
    log_transform: bool,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble one output CSV row from a selected Optuna trial Series."""
    delta_val = _get_first_valid(best, "params_delta_deg", "user_attrs_delta_deg", default=np.nan)
    norm_jerk_val = _get_first_valid(
        best, "values_normalized_jerk", "user_attrs_normalized_jerk", default=np.nan
    )
    tv_cart_val = _get_first_valid(best, "values_tv_cart", "user_attrs_tv_cart", default=np.nan)
    unfeas_val = int(
        _get_first_valid(best, "user_attrs_unfeasible_count", "values_unfeasible_count", default=0.0)
    )

    l_pos = float(best["params_lambda_pos"])
    l_vel = float(best["params_lambda_vel"])
    l_acc = float(best["params_lambda_acc"])
    l_scale = _get_first_valid(best, "params_lambda_scaling", "user_attrs_lambda_scaling", default=1.0)
    gamma = float(best["params_gamma"])

    row_data: Dict[str, Any] = {
        "study_name": s_name,
        "h_target": h_t,
        "v_rel_target": v_t,
        "lambda_pos": l_pos,
        "lambda_vel": l_vel,
        "lambda_acc": l_acc,
        "lambda_scaling": l_scale,
        "gamma": gamma,
        "delta_deg": delta_val,
        "metric_performance": float(best["values_performance"]),
        "metric_safety_index_min": _get_first_valid(
            best, "values_safety_index_min", "values_safety_penalty", default=0.0
        ),
        "metric_normalized_jerk": norm_jerk_val,
        "metric_tv_cart": tv_cart_val,
        "metric_unfeasible_count": unfeas_val,
    }

    if "user_attrs_safety_penetration_m" in best and pd.notna(best["user_attrs_safety_penetration_m"]):
        row_data["metric_safety_penetration_m"] = float(best["user_attrs_safety_penetration_m"])
    if "user_attrs_recovering_count" in best and pd.notna(best["user_attrs_recovering_count"]):
        row_data["metric_recovering_count"] = int(best["user_attrs_recovering_count"])

    if log_transform:
        log_l_pos = float(np.log10(l_pos))
        log_l_vel = float(np.log10(l_vel))
        log_l_acc = float(np.log10(l_acc))
        log_l_scale = float(np.log10(l_scale))
        log_gamma = float(np.log10(gamma))

        row_data["log_lambda_pos"] = log_l_pos
        row_data["log_lambda_vel"] = log_l_vel
        row_data["log_lambda_acc"] = log_l_acc
        row_data["log_lambda_scaling"] = log_l_scale
        row_data["log_gamma"] = log_gamma
        row_data["log_ratio_pos"] = log_l_pos - log_l_scale
        row_data["log_ratio_vel"] = log_l_vel - log_l_scale
        row_data["log_ratio_acc"] = log_l_acc - log_l_scale

    if extra:
        row_data.update(extra)

    return row_data


def _resolve_strategy(args_mode: str, cfg: Dict[str, Any], lex_cfg: Dict[str, Any]) -> str:
    """Resolve active selection strategy from CLI flag and YAML config (backward compatible)."""
    if args_mode in ("coherent", "smooth", "hard"):
        return args_mode
    sel_cfg = cfg.get("selection", {})
    if "strategy" in sel_cfg and sel_cfg["strategy"] is not None:
        strategy = str(sel_cfg["strategy"]).lower()
        if strategy not in ("coherent", "smooth", "hard"):
            raise ValueError(f"Unsupported selection.strategy '{strategy}'. Use coherent, smooth, or hard.")
        return strategy
    return "hard" if bool(lex_cfg.get("hard_switching", True)) else "smooth"


def main(config_file: str = "dataset_builder.yaml", argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build GPR Dataset from Optuna Grid Studies")
    parser.add_argument("--config", type=str, default=config_file, help="Configuration YAML file")
    parser.add_argument("--output", type=str, default=None, help="Optional output CSV path override")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["config", "coherent", "smooth", "hard"],
        default="config",
        help="Selection strategy override ('coherent', 'smooth', 'hard') or use YAML ('config')",
    )
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    db_cfg = cfg.get("database", {})
    grid_cfg = cfg.get("grid_selection", {})
    sel_cfg = cfg.get("selection", {})
    coh_cfg = dict(sel_cfg.get("coherent", {}))
    lex_cfg = dict(cfg.get("lexicographic", {}))
    out_cfg = cfg.get("output", {})

    strategy = _resolve_strategy(args.mode, cfg, lex_cfg)
    if strategy == "hard":
        lex_cfg["hard_switching"] = True
    elif strategy == "smooth":
        lex_cfg["hard_switching"] = False

    output_csv = args.output or out_cfg.get("output_csv", "gpr_training_dataset.csv")
    log_transform = bool(out_cfg.get("log_transform_lambdas", True))
    save_plot = bool(out_cfg.get("save_diagnostics_plot", False))

    # Setup storage
    if db_cfg.get("use_sqlite", True):
        sqlite_path = db_cfg.get("sqlite_path", "optuna_gpr_grid.db")
        storage_url = f"sqlite:///{sqlite_path}"
    else:
        storage_url = db_cfg.get("url", "")

    prefix = db_cfg.get("study_prefix", "gpr_slice_vrel")
    print(f"Connecting to database: {storage_url}")

    # Query studies
    engine = create_engine(storage_url)
    with engine.connect() as conn:
        res = conn.execute(
            text("SELECT study_name FROM studies WHERE study_name LIKE :pref"),
            {"pref": f"{prefix}%"},
        )
        study_names = [row[0] for row in res]

    if not study_names:
        print(f"No Optuna studies found with prefix '{prefix}'.")
        return

    print(f"Found {len(study_names)} studies matching prefix '{prefix}'.")

    # Map study names to coordinates
    study_coords: Dict[str, Tuple[float, float]] = {}
    for s_name in study_names:
        coords = parse_study_coords(s_name)
        if coords:
            study_coords[s_name] = coords

    # Apply grid selection / subsampling
    selected_studies = filter_grid_studies(study_coords, grid_cfg)
    print(f"Selected {len(selected_studies)} grid points according to grid density configuration.")

    if strategy == "coherent":
        mode_str = "Coherent Grid Selection (Unified Feasibility + Pareto + Lookahead Risk + ICM)"
    elif strategy == "hard":
        h_crit = float(lex_cfg.get("h_crit", 0.20))
        mode_str = f"Legacy Hard Regime Switching at h_crit = {h_crit:.2f} m"
    else:
        mode_str = "Legacy Smooth Adaptive Switching"
    print(f"Dataset Selection Strategy: {mode_str}")

    sorted_items = sorted(selected_studies.items(), key=lambda x: (x[1][0], x[1][1]))
    dataset_rows: List[Dict[str, Any]] = []

    if strategy == "coherent":
        cell_pools: Dict[Tuple[float, float], Dict[str, Any]] = {}
        coord_to_name: Dict[Tuple[float, float], str] = {}

        for s_name, (h_t, v_t) in sorted_items:
            try:
                study = optuna.load_study(study_name=s_name, storage=storage_url)
                df = study.trials_dataframe()
                df_success = df[df["state"] == "COMPLETE"].copy()
                if df_success.empty:
                    print(f"Warning: Study '{s_name}' has no completed trials. Skipping.")
                    continue
                pool = build_cell_candidate_pool(df_success, h_target=h_t, v_rel_target=v_t, coh_cfg=coh_cfg)
                cell_pools[(h_t, v_t)] = pool
                coord_to_name[(h_t, v_t)] = s_name
            except Exception as e:
                print(f"Error processing study '{s_name}': {e}")

        if not cell_pools:
            print("No valid candidate pools generated for dataset.")
            return

        spatial_reg_weight = float(coh_cfg.get("spatial_reg_weight", 0.025))
        icm_sweeps = int(coh_cfg.get("icm_sweeps", 20))
        selected_indices = select_spatially_coherent_grid(
            cell_pools,
            spatial_reg_weight=spatial_reg_weight,
            icm_sweeps=icm_sweeps,
        )

        for key in sorted(cell_pools.keys()):
            h_t, v_t = key
            pool = cell_pools[key]
            best_idx = selected_indices[key]
            best = pool["pool_df"].iloc[best_idx]
            z_std = pool["z_std"]
            extra = {
                "h_eff": float(pool["h_eff"]),
                "w_safe": float(pool["w_safe"]),
                "cell_min_unfeasible": int(pool["cell_min_unfeasible"]),
                "cell_feasible": bool(pool["cell_feasible"]),
                "safety_iqr": float(pool["safety_iqr"]),
                "pool_size": int(pool["pool_size"]),
                "std_log_ratio_pos": float(z_std[0]),
                "std_log_ratio_vel": float(z_std[1]),
                "std_log_ratio_acc": float(z_std[2]),
                "std_log_gamma": float(z_std[3]),
            }
            dataset_rows.append(
                _build_dataset_row(
                    s_name=coord_to_name[key],
                    h_t=h_t,
                    v_t=v_t,
                    best=best,
                    log_transform=log_transform,
                    extra=extra,
                )
            )
    else:
        for s_name, (h_t, v_t) in sorted_items:
            try:
                study = optuna.load_study(study_name=s_name, storage=storage_url)
                df = study.trials_dataframe()
                df_success = df[df["state"] == "COMPLETE"].copy()
                if df_success.empty:
                    print(f"Warning: Study '{s_name}' has no completed trials. Skipping.")
                    continue
                best = select_lexicographic_trial(df_success, h_target=h_t, lex_cfg=lex_cfg)
                dataset_rows.append(
                    _build_dataset_row(
                        s_name=s_name,
                        h_t=h_t,
                        v_t=v_t,
                        best=best,
                        log_transform=log_transform,
                    )
                )
            except Exception as e:
                print(f"Error processing study '{s_name}': {e}")

    if not dataset_rows:
        print("No rows generated for dataset.")
        return

    out_df = pd.DataFrame(dataset_rows)
    out_path = resolve_path(output_csv)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\nSuccessfully built GPR dataset with {len(out_df)} rows saved to: {out_path}")
    if "cell_feasible" in out_df.columns:
        n_feas = int(out_df["cell_feasible"].sum())
        print(f"Feasible cells (u_min == 0): {n_feas} / {len(out_df)}")

    smooth_summary_col = (
        "metric_normalized_jerk"
        if out_df["metric_normalized_jerk"].notna().any()
        else "metric_tv_cart"
    )
    cols_to_show = [
        "lambda_pos",
        "lambda_scaling",
        "gamma",
        "metric_performance",
        "metric_safety_index_min",
        smooth_summary_col,
        "metric_unfeasible_count",
    ]
    cols_to_show = [c for c in cols_to_show if c in out_df.columns]
    print(out_df[cols_to_show].describe().to_string())

    loo_metrics = compute_gpr_loo_diagnostics(out_df)
    if loo_metrics:
        print("\n=== ARD-RBF GPR LOO-CV Diagnostics (Gauge-Invariant Targets) ===")
        for target, m in loo_metrics.items():
            print(
                f"  {target:<14s}: LOO R^2 = {m['r2']:+.3f}, "
                f"RMSE = {m['rmse']:.3f} (std={m['std']:.3f}), SNR = {m['snr']:.2f}"
            )

    if save_plot and len(out_df) >= 4:
        p = Path(out_path)
        plot_path = str(p.with_name(f"{p.stem}_diagnostics.png"))
        save_diagnostics_plot(out_df, plot_path=plot_path, loo_metrics=loo_metrics)
        print(f"Saved diagnostics plot to: {plot_path}")


if __name__ == "__main__":
    main()
