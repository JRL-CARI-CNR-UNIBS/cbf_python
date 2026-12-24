#!/usr/bin/env python3
"""
Extract, normalize, and rank top Optuna trials from a SQLite/RDB database.

Loads an Optuna multi-objective optimization study, performs 0-1 min-max
normalization across all objective metrics, computes a weighted sum utility score,
and exports the top N trials to a CSV file in the params folder.
"""

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import optuna
import pandas as pd

from cbf_python.utils.config_loader import load_yaml, resolve_path
from cbf_python.utils.optimization_helpers import compute_closed_loop_settling


# ==============================================================================
# FALLBACK DEFAULTS (overridden by config/export_best_trials.yaml and CLI flags)
# ==============================================================================
DEFAULT_CONFIG_FILE: str = "export_best_trials.yaml"

# Path to SQLite database file or SQLAlchemy connection URL:
DB_PATH: str = "dbs/params_optimal_no_soft_tube.db"

# Optuna study name to load (set to None to automatically pick the study with most trials):
STUDY_NAME: Optional[str] = None

# Output destination CSV file path in the params directory:
OUTPUT_CSV_PATH: str = "params_csv/best_trials_capsule_fast_settle.csv"

# Number of top trials to extract and save:
TOP_N: int = 10

# Objective weights for the multi-criteria weighted sum ranking:
#   1. Safety penetration (minimize): weight 3.0
#   2. Velocity scaling (maximize):    weight 1.5
#   3. Smoothness / Jerk (minimize):  weight 1.0
#   4. Trajectory error (minimize):   weight 1.0
#   5. Infeasibility count (minimize): weight 3.0
#   6. Closed-loop settling tau_exact_s (minimize, derived): weight 1.0
WEIGHTS: Union[Dict[str, float], List[float]] = {
    "safety_penetration": 3.0,
    "scaling": 1.5,
    "smoothness": 1.0,
    "trajectory_error": 1.0,
    "unfeasible_count": 3.0,
    "tau_exact": 1.0,
}

# Metric keyword aliases to ensure seamless matching across legacy and homogenized metric names
METRIC_ALIASES: Dict[str, List[str]] = {
    "safety_penetration": ["safety", "penetration"],
    "scaling": ["scaling", "scale", "velocity"],
    "smoothness": ["smoothness", "jerk", "oscillation"],
    "trajectory_error": ["trajectory_error", "cartesian_error", "cart_err", "traj_err", "error"],
    "unfeasible_count": ["unfeasible", "infeasible", "fallback"],
    "tau_exact": ["tau_exact", "tau_exact_s", "tau_c", "tau", "settling"],
}

# Exclude solver fallback / numerical failure penalty trials (e.g. values >= 5.0)
# to prevent artificial penalty spikes from distorting the 0-1 normalization bounds:
FILTER_FALLBACK_TRIALS: bool = True
FALLBACK_PENALTY_THRESHOLD: float = 5.0
# ==============================================================================


def resolve_storage_url(db_path: str) -> str:
    """Ensure db_path is formatted as a valid SQLAlchemy storage URL."""
    if "://" in db_path:
        return db_path
    p = resolve_path(db_path)
    return f"sqlite:///{p}"


def load_export_config(config_file: str = DEFAULT_CONFIG_FILE) -> Dict[str, Any]:
    """Load export_best_trials parameters from YAML and normalize keys."""
    cfg = load_yaml(config_file) or {}
    in_cfg = cfg.get("input", {}) or {}
    out_cfg = cfg.get("output", {}) or {}
    ctrl_cfg = cfg.get("controller", {}) or {}
    filt_cfg = cfg.get("filters", {}) or {}
    weights_cfg = cfg.get("weights", WEIGHTS)

    raw_study = in_cfg.get("study_name", STUDY_NAME)
    study_name = str(raw_study) if (raw_study is not None and str(raw_study).strip() != "") else None

    raw_max_tau = filt_cfg.get("max_tau", None)
    raw_max_pen = filt_cfg.get("max_pen", None)
    raw_max_unf = filt_cfg.get("max_unfeasible", None)

    return {
        "db_path": str(in_cfg.get("db_path", DB_PATH)),
        "study_name": study_name,
        "output_csv": str(out_cfg.get("csv_path", OUTPUT_CSV_PATH)),
        "top_n": int(out_cfg.get("top_n", TOP_N)),
        "sort_by": str(out_cfg.get("sort_by", "utility")),
        "tc": float(ctrl_cfg.get("Tc", 0.002)),
        "filter_fallbacks": bool(filt_cfg.get("filter_fallbacks", FILTER_FALLBACK_TRIALS)),
        "fallback_threshold": float(filt_cfg.get("fallback_penalty_threshold", FALLBACK_PENALTY_THRESHOLD)),
        "max_tau": float(raw_max_tau) if raw_max_tau is not None else None,
        "no_osc": bool(filt_cfg.get("no_osc", False)),
        "max_pen": float(raw_max_pen) if raw_max_pen is not None else None,
        "max_unfeasible": float(raw_max_unf) if raw_max_unf is not None else None,
        "weights": weights_cfg,
    }


def match_weight(metric_name: str, weights: Union[Dict[str, float], List[float]], idx: int) -> float:
    """Resolve weight for a given metric from dict or list format with alias matching."""
    if isinstance(weights, (list, tuple)):
        return float(weights[idx]) if idx < len(weights) else 1.0

    name_lower = metric_name.lower()

    # 1. Direct key match
    for k, w in weights.items():
        if k.lower() in name_lower or name_lower in k.lower():
            return float(w)

    # 2. Alias group match
    for canonical_key, aliases in METRIC_ALIASES.items():
        if any(alias in name_lower for alias in aliases):
            for k, w in weights.items():
                if k.lower() == canonical_key.lower() or any(alias in k.lower() for alias in aliases):
                    return float(w)

    # 3. Fallback to positional order
    keys = list(weights.keys())
    if idx < len(keys):
        return float(weights[keys[idx]])

    return 1.0


def resolve_tau_weight(weights: Union[Dict[str, float], List[float]], n_obj_cols: int) -> float:
    """Resolve optional weight for derived tau_exact_s; returns 0.0 if omitted."""
    if isinstance(weights, (list, tuple)):
        return float(weights[n_obj_cols]) if n_obj_cols < len(weights) else 0.0

    tau_aliases = METRIC_ALIASES["tau_exact"]
    for k, w in weights.items():
        k_lower = k.lower()
        if k_lower == "tau_exact" or any(alias in k_lower for alias in tau_aliases):
            return float(w)
    return 0.0


def export_best_trials(
    db_path: str = DB_PATH,
    study_name: Optional[str] = STUDY_NAME,
    output_csv: str = OUTPUT_CSV_PATH,
    top_n: int = TOP_N,
    weights: Union[Dict[str, float], List[float]] = WEIGHTS,
    filter_fallbacks: bool = FILTER_FALLBACK_TRIALS,
    fallback_threshold: float = FALLBACK_PENALTY_THRESHOLD,
    tc: float = 0.002,
    max_tau: Optional[float] = None,
    no_osc: bool = False,
    max_pen: Optional[float] = None,
    max_unfeasible: Optional[float] = None,
    sort_by: str = "utility",
) -> pd.DataFrame:
    """Load study, normalize metrics to [0, 1], optionally filter/sort by tau_exact_s, and save to CSV."""
    storage_url = resolve_storage_url(db_path)
    print(f"Connecting to database: {storage_url}")

    # Auto-detect study name if omitted
    if not study_name:
        summaries = optuna.study.get_all_study_summaries(storage_url)
        if not summaries:
            raise ValueError(f"No studies found in storage: {storage_url}")
        # Select study with highest number of trials
        summaries_sorted = sorted(summaries, key=lambda s: s.n_trials, reverse=True)
        study_name = summaries_sorted[0].study_name
        print(f"Auto-selected study with most trials: '{study_name}' ({summaries_sorted[0].n_trials} trials)")

    study = optuna.load_study(study_name=study_name, storage=storage_url)
    df = study.trials_dataframe()

    if df.empty:
        raise ValueError(f"Study '{study_name}' contains no trials.")

    # 1. Filter completed trials
    df_complete = df[df["state"] == "COMPLETE"].copy()
    print(f"Total trials: {len(df)} | Completed: {len(df_complete)}")

    if df_complete.empty:
        raise ValueError("No trials in COMPLETE state found.")

    # 2. Extract objective columns and directions
    metric_names = getattr(study, "metric_names", None)
    directions = getattr(study, "directions", None)

    obj_cols: List[str] = []
    is_minimize_list: List[bool] = []

    if metric_names:
        for i, name in enumerate(metric_names):
            # Check candidate column names in dataframe
            candidate = f"values_{name}"
            if candidate in df_complete.columns:
                col = candidate
            else:
                matches = [c for c in df_complete.columns if name in c and c.startswith("values_")]
                col = matches[0] if matches else f"values_{i}"

            obj_cols.append(col)
            dir_i = directions[i] if directions and i < len(directions) else optuna.study.StudyDirection.MINIMIZE
            is_min = (dir_i == optuna.study.StudyDirection.MINIMIZE) or ("MIN" in getattr(dir_i, "name", "").upper())
            is_minimize_list.append(is_min)
    else:
        obj_cols = [c for c in df_complete.columns if c.startswith("values_")]
        for i, col in enumerate(obj_cols):
            dir_i = directions[i] if directions and i < len(directions) else optuna.study.StudyDirection.MINIMIZE
            is_min = (dir_i == optuna.study.StudyDirection.MINIMIZE) or ("MIN" in getattr(dir_i, "name", "").upper())
            is_minimize_list.append(is_min)

    print("\nIdentified Optimization Objectives:")
    for i, (col, is_min) in enumerate(zip(obj_cols, is_minimize_list)):
        dir_str = "MINIMIZE (lower is better)" if is_min else "MAXIMIZE (higher is better)"
        w_val = match_weight(col.removeprefix("values_"), weights, i)
        print(f"  [{i + 1}] {col:<32} -> {dir_str:<32} (Weight: {w_val:.2f})")

    tau_weight = resolve_tau_weight(weights, len(obj_cols))
    tau_already_in_obj = any("tau" in c.lower() for c in obj_cols)
    if tau_weight > 0.0 and not tau_already_in_obj:
        print(f"  [+] {'tau_exact_s (derived)':<32} -> {'MINIMIZE (lower is better)':<32} (Weight: {tau_weight:.2f})")

    # 3. Optional fallback/outlier filtering
    df_valid = df_complete.copy()
    if filter_fallbacks:
        valid_mask = pd.Series(True, index=df_complete.index)
        fallback_stats: List[Tuple[str, int, int, int]] = []
        for col, is_min in zip(obj_cols, is_minimize_list):
            if is_min:
                if "unfeasible" in col.lower() and max_unfeasible is not None:
                    threshold = float(max_unfeasible) + 1e-9
                    col_mask = df_complete[col] <= threshold
                    cond_str = f"{col} <= {float(max_unfeasible):g}"
                else:
                    threshold = 900.0 if ("jerk" in col.lower() or "unfeasible" in col.lower()) else fallback_threshold
                    col_mask = df_complete[col] < threshold
                    cond_str = f"{col} < {threshold:g}"
            else:
                col_mask = df_complete[col] > 0.05
                cond_str = f"{col} > 0.05"
            n_violating = int((~col_mask).sum())
            n_newly_excluded = int((valid_mask & ~col_mask).sum())
            valid_mask &= col_mask
            fallback_stats.append((cond_str, n_violating, n_newly_excluded, int(valid_mask.sum())))
        df_valid = df_complete[valid_mask].copy()
        n_filtered = len(df_complete) - len(df_valid)
        print(f"\nFallback/Outlier Filters (starting from {len(df_complete)} completed trials):")
        for cond_str, n_viol, n_new, n_rem in fallback_stats:
            print(f"  - {cond_str:<44} | excluded: {n_new:6d} (total violating: {n_viol:6d}) | remaining: {n_rem}")
        print(f"Filtered {n_filtered} numerical fallback/penalty outliers total (threshold: {fallback_threshold}). Remaining valid: {len(df_valid)}")

    if df_valid.empty:
        print(f"Warning: fallback filters excluded all {len(df_complete)} trials; keeping all completed trials instead.")
        df_valid = df_complete.copy()

    # Ensure derived QP weights from tau_exact/lambda_vel=1.0 studies are mirrored into params_*
    for name in ("lambda_pos", "lambda_vel", "lambda_acc"):
        p_col = f"params_{name}"
        u_col = f"user_attrs_{name}"
        if p_col not in df_valid.columns and u_col in df_valid.columns:
            df_valid[p_col] = df_valid[u_col]

    # Compute exact discrete closed-loop settling time, oscillation flag, and damping ratio
    if all(c in df_valid.columns for c in ("params_lambda_pos", "params_lambda_vel", "params_lambda_acc")):
        settling_stats = [
            compute_closed_loop_settling(lp, lv, la, Tc=tc)
            for lp, lv, la in zip(
                df_valid["params_lambda_pos"].to_numpy(dtype=float),
                df_valid["params_lambda_vel"].to_numpy(dtype=float),
                df_valid["params_lambda_acc"].to_numpy(dtype=float),
            )
        ]
        df_valid["tau_exact_s"] = [s[0] for s in settling_stats]
        df_valid["is_oscillatory"] = [s[1] for s in settling_stats]
        df_valid["damping_zeta"] = [s[2] for s in settling_stats]
    else:
        df_valid["tau_exact_s"] = np.nan
        df_valid["is_oscillatory"] = False
        df_valid["damping_zeta"] = np.nan

    # 4. Perform 0-1 Normalization (Utility Mapping) on all valid trials
    # 1.0 always represents the best performance; 0.0 represents the worst.
    weighted_score = pd.Series(0.0, index=df_valid.index)
    sum_weights = 0.0

    print("\nObjective Normalization Bounds [0, 1]:")
    for i, (col, is_min) in enumerate(zip(obj_cols, is_minimize_list)):
        s = df_valid[col]
        s_min, s_max = float(s.min()), float(s.max())
        name = col.removeprefix("values_")
        w = match_weight(name, weights, i)
        sum_weights += w

        if s_max > s_min:
            norm_raw = (s - s_min) / (s_max - s_min)
        else:
            norm_raw = pd.Series(1.0, index=s.index)

        # Map to utility score in [0, 1] where 1.0 is best
        norm_utility = (1.0 - norm_raw) if is_min else norm_raw
        df_valid[f"norm_{name}"] = norm_utility
        weighted_score += w * norm_utility

        print(f"  {name:<28} range: [{s_min:10.4g}, {s_max:10.4g}] | Weight: {w:4.1f}")

    if tau_weight > 0.0 and not tau_already_in_obj:
        s_tau = df_valid["tau_exact_s"].astype(float)
        finite_mask = np.isfinite(s_tau)
        if finite_mask.any():
            finite_tau = s_tau[finite_mask]
            if max_tau is not None:
                bounded_tau = finite_tau[finite_tau <= float(max_tau)]
                bounds_tau = bounded_tau if not bounded_tau.empty else finite_tau
            else:
                bounds_tau = finite_tau
            tau_min, tau_max = float(bounds_tau.min()), float(bounds_tau.max())
            if tau_max > tau_min:
                norm_raw = (s_tau - tau_min) / (tau_max - tau_min)
                norm_tau = (1.0 - norm_raw).clip(lower=0.0, upper=1.0)
            else:
                norm_tau = pd.Series(1.0, index=s_tau.index)
            norm_tau = norm_tau.where(finite_mask, 0.0)
            df_valid["norm_tau_exact_s"] = norm_tau
            weighted_score += tau_weight * norm_tau
            sum_weights += tau_weight
            print(f"  {'tau_exact_s (derived)':<28} range: [{tau_min:10.4g}, {tau_max:10.4g}] | Weight: {tau_weight:4.1f}")

    df_valid["calculated_cost"] = weighted_score
    df_valid["utility_percentage"] = (weighted_score / max(1e-6, sum_weights)) * 100.0

    # 4b. Apply optional settling-time, oscillation, and safety filters
    df_filtered = df_valid.copy()
    post_filter_stats: List[Tuple[str, int, int, int]] = []
    if no_osc:
        n_total_viol = int(df_valid["is_oscillatory"].sum())
        n_before = len(df_filtered)
        df_filtered = df_filtered[~df_filtered["is_oscillatory"]]
        post_filter_stats.append(("no_osc (not is_oscillatory)", n_before - len(df_filtered), n_total_viol, len(df_filtered)))
    if max_tau is not None:
        max_tau_val = float(max_tau)
        n_total_viol = int((~(df_valid["tau_exact_s"] <= max_tau_val)).sum())
        n_before = len(df_filtered)
        df_filtered = df_filtered[df_filtered["tau_exact_s"] <= max_tau_val]
        post_filter_stats.append((f"max_tau (tau_exact_s <= {max_tau_val:g})", n_before - len(df_filtered), n_total_viol, len(df_filtered)))
    if max_pen is not None:
        pen_col = next((c for c in obj_cols if "penetration" in c.lower()), None)
        if pen_col is not None:
            max_pen_val = float(max_pen)
            n_total_viol = int((~(df_valid[pen_col] <= max_pen_val)).sum())
            n_before = len(df_filtered)
            df_filtered = df_filtered[df_filtered[pen_col] <= max_pen_val]
            post_filter_stats.append((f"max_pen ({pen_col} <= {max_pen_val:g})", n_before - len(df_filtered), n_total_viol, len(df_filtered)))
    if max_unfeasible is not None:
        unf_col = next((c for c in obj_cols if "unfeasible" in c.lower()), None)
        if unf_col is not None:
            max_unf_val = float(max_unfeasible)
            n_total_viol = int((~(df_valid[unf_col] <= max_unf_val)).sum())
            n_before = len(df_filtered)
            df_filtered = df_filtered[df_filtered[unf_col] <= max_unf_val]
            post_filter_stats.append((f"max_unfeasible ({unf_col} <= {max_unf_val:g})", n_before - len(df_filtered), n_total_viol, len(df_filtered)))

    if post_filter_stats:
        print(f"\nPost-Filters (starting from {len(df_valid)} valid trials):")
        for label, n_excl, n_viol, n_rem in post_filter_stats:
            print(f"  - {label:<44} | excluded: {n_excl:6d} (total violating: {n_viol:6d}) | remaining: {n_rem}")
        print(
            f"After post-filters (no_osc={no_osc}, max_tau={max_tau}, "
            f"max_pen={max_pen}, max_unfeasible={max_unfeasible}): "
            f"{len(df_filtered)} trials remain (excluded {len(df_valid) - len(df_filtered)} total)."
        )
    if df_filtered.empty:
        raise ValueError("No trials matched the requested settling/safety filters.")

    # Deduplicate by rounded parameter tuple (keeping highest utility among duplicates)
    df_dedup = df_filtered.sort_values(by="calculated_cost", ascending=False).copy()
    dedup_cols = [
        c for c in (
            "params_gamma",
            "params_lambda_pos",
            "params_lambda_vel",
            "params_lambda_scaling",
            "params_lambda_acc",
        )
        if c in df_dedup.columns
    ]
    if dedup_cols:
        n_before_dedup = len(df_dedup)
        key_df = df_dedup[dedup_cols].round(6)
        df_dedup = df_dedup.loc[~key_df.duplicated(keep="first")].copy()
        n_dups = n_before_dedup - len(df_dedup)
        print(f"Deduplication (rounded params): excluded {n_dups} duplicate trials | remaining: {len(df_dedup)}")

    # 5. Sort by tau_exact_s ascending (tie-break by utility desc) or by utility descending
    if sort_by == "tau":
        df_sorted = df_dedup.sort_values(
            by=["tau_exact_s", "calculated_cost"], ascending=[True, False]
        ).copy()
    else:
        df_sorted = df_dedup.sort_values(by="calculated_cost", ascending=False).copy()
    top_samples = df_sorted.head(top_n).copy()

    # 6. Organize and order columns logically
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_samples.insert(0, "timestamp", now_str)
    top_samples.insert(1, "study_name", study_name)

    param_cols = sorted([c for c in top_samples.columns if c.startswith("params_")])
    user_attr_cols = sorted([c for c in top_samples.columns if c.startswith("user_attrs_")])
    norm_cols = [f"norm_{c.removeprefix('values_')}" for c in obj_cols if f"norm_{c.removeprefix('values_')}" in top_samples.columns]
    if "norm_tau_exact_s" in top_samples.columns and "norm_tau_exact_s" not in norm_cols:
        norm_cols.append("norm_tau_exact_s")

    ordered_cols = (
        ["timestamp", "study_name", "number", "calculated_cost", "utility_percentage", "tau_exact_s", "is_oscillatory", "damping_zeta"]
        + norm_cols
        + obj_cols
        + param_cols
        + user_attr_cols
    )
    final_cols = [c for c in ordered_cols if c in top_samples.columns]
    result_df = top_samples[final_cols].copy()

    # 7. Save to CSV (resolve relative paths against package root)
    out_path = resolve_path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)
    print(f"\nSuccessfully saved top {len(result_df)} trials to: {out_path}")

    # 8. Print formatted summary table to console
    print("\n" + "=" * 135)
    print(f"TOP {len(result_df)} TRIALS RANKING (Study: {study_name} | sort_by={sort_by})")
    print("=" * 135)

    display_cols = (
        ["number", "utility_percentage", "tau_exact_s", "is_oscillatory", "damping_zeta"]
        + obj_cols
        + [p for p in param_cols if p in ["params_gamma", "params_lambda_pos", "params_lambda_vel", "params_lambda_scaling", "params_lambda_acc"]]
    )
    disp = result_df[display_cols].copy()
    disp.columns = [c.replace("values_", "val_").replace("params_", "p_") for c in disp.columns]
    print(disp.to_string(index=False, justify="right"))
    print("=" * 135)

    return result_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export top Optuna trials to CSV using config/export_best_trials.yaml with optional CLI overrides."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_FILE,
        help=f"YAML config filename in config/ or path (default: {DEFAULT_CONFIG_FILE}).",
    )
    parser.add_argument("--db", default=None, help="Override input.db_path (SQLite path or URL).")
    parser.add_argument("--study", default=None, help="Override input.study_name.")
    parser.add_argument("--out", default=None, help="Override output.csv_path.")
    parser.add_argument("--top", type=int, default=None, help="Override output.top_n.")
    parser.add_argument("--tc", type=float, default=None, help="Override controller.Tc [s] for tau computation.")
    parser.add_argument("--max-tau", type=float, default=None, help="Override filters.max_tau [s].")
    parser.add_argument(
        "--no-osc",
        dest="no_osc",
        action="store_true",
        default=None,
        help="Override filters.no_osc=true (exclude oscillatory/underdamped trials).",
    )
    parser.add_argument(
        "--allow-osc",
        dest="no_osc",
        action="store_false",
        help="Override filters.no_osc=false (allow oscillatory/underdamped trials).",
    )
    parser.add_argument("--max-pen", type=float, default=None, help="Override filters.max_pen [m].")
    parser.add_argument(
        "--max-unfeasible",
        type=float,
        default=None,
        help="Override filters.max_unfeasible (also overrides default 900 outlier cutoff).",
    )
    parser.add_argument(
        "--sort-by",
        choices=["utility", "tau"],
        default=None,
        help="Override output.sort_by ('utility' or 'tau').",
    )
    parser.add_argument(
        "--tau-weight",
        type=float,
        default=None,
        help="Override weights.tau_exact (weight of tau_exact_s in utility score; 0 disables).",
    )
    args = parser.parse_args()

    cfg = load_export_config(args.config)
    if args.db is not None:
        cfg["db_path"] = args.db
    if args.study is not None:
        cfg["study_name"] = args.study
    if args.out is not None:
        cfg["output_csv"] = args.out
    if args.top is not None:
        cfg["top_n"] = args.top
    if args.tc is not None:
        cfg["tc"] = args.tc
    if args.max_tau is not None:
        cfg["max_tau"] = args.max_tau
    if args.no_osc is not None:
        cfg["no_osc"] = args.no_osc
    if args.max_pen is not None:
        cfg["max_pen"] = args.max_pen
    if args.max_unfeasible is not None:
        cfg["max_unfeasible"] = args.max_unfeasible
    if args.sort_by is not None:
        cfg["sort_by"] = args.sort_by
    if args.tau_weight is not None and isinstance(cfg["weights"], dict):
        tau_aliases = METRIC_ALIASES["tau_exact"]
        cfg["weights"] = {
            k: v
            for k, v in cfg["weights"].items()
            if k.lower() != "tau_exact" and not any(alias in k.lower() for alias in tau_aliases)
        }
        cfg["weights"]["tau_exact"] = args.tau_weight

    export_best_trials(**cfg)
