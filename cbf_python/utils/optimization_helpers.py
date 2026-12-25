"""Helpers for Optuna parameter optimization studies and data persistence."""

import ast
from datetime import datetime
import math
from multiprocessing import Process, Queue
from queue import Empty
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cbf_python.controllers.gaussian_controller import GaussianControllerConfig, GaussianSet
from cbf_python.controllers.polynomial_controller import PolynomialControllerConfig


def max_overdamped_lambda_acc(
    tau_exact: float,
    lambda_vel: float,
    Tc: float = 0.002,
) -> float:
    """Return the maximum lambda_acc keeping the discrete closed-loop at rest overdamped."""
    tau = float(tau_exact)
    lv = float(lambda_vel)
    tc = float(Tc)
    if tau <= 0.0 or lv <= 0.0 or tc <= 0.0:
        raise ValueError(
            f"tau_exact ({tau}), lambda_vel ({lv}), and Tc ({tc}) must all be strictly positive."
        )
    mu = math.exp(-tc / tau)
    b = lv * (tc ** 2)
    return float((2.0 * (mu ** 2)) / ((1.0 - mu) * (1.0 + 3.0 * mu)) * b)


def lambda_pos_from_tau_exact(
    tau_exact: float,
    lambda_vel: float,
    lambda_acc: float,
    Tc: float = 0.002,
) -> float:
    """Invert target overdamped settling time tau_exact to exact QP weight lambda_pos."""
    tau = float(tau_exact)
    lv = float(lambda_vel)
    la = float(lambda_acc)
    tc = float(Tc)
    c_max = max_overdamped_lambda_acc(tau, lv, tc)
    if la < 0.0 or la > c_max:
        raise ValueError(
            f"lambda_acc ({la:.4e}) must be in [0, {c_max:.4e}] for overdamped tau_exact={tau:.4f}s."
        )
    mu = math.exp(-tc / tau)
    b = lv * (tc ** 2)
    a = (1.0 - mu) * (b * mu - la * (1.0 - mu)) / (mu * (1.0 + mu))
    return float(4.0 * a / (tc ** 4))


def compute_closed_loop_settling(
    lambda_pos: float,
    lambda_vel: float,
    lambda_acc: float,
    Tc: float = 0.002,
) -> Tuple[float, bool, float]:
    """Compute exact (tau_exact_s, is_oscillatory, damping_zeta) for the unconstrained QP at rest."""
    lp = float(lambda_pos)
    lv = float(lambda_vel)
    la = float(lambda_acc)
    tc = float(Tc)
    P = lp * 0.25 * (tc ** 4) + lv * (tc ** 2) + la
    if P <= 0.0:
        return math.inf, False, 0.0

    Kp = (lp * 0.5 * (tc ** 2)) / P
    Kd = (lp * 0.5 * (tc ** 3) + lv * tc) / P
    A = np.array(
        [
            [1.0 - 0.5 * (tc ** 2) * Kp, tc - 0.5 * (tc ** 2) * Kd],
            [-tc * Kp, 1.0 - tc * Kd],
        ],
        dtype=np.float64,
    )
    eigs = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(eigs)))
    tau_exact = (-tc / math.log(rho)) if rho < 1.0 else math.inf
    is_osc = bool(np.any(np.abs(np.imag(eigs)) > 1e-6))
    if not is_osc:
        zeta = 1.0
    else:
        s0 = np.log(complex(eigs[0])) / tc
        wn = abs(s0)
        zeta = float(-s0.real / wn) if wn > 0.0 else 0.0
    return float(tau_exact), is_osc, float(zeta)


def save_data(study: Any, filename: str = "trials.csv", top_n: int = 5) -> None:
    """Extract top completed trials by value and append them to a CSV log.

    Args:
        study: Optuna study object.
        filename: Destination CSV path.
        top_n: Number of best trials to record.
    """
    df = study.trials_dataframe()
    df_success = df[df["state"] == "COMPLETE"].sort_values(by="value", ascending=False)
    top_samples = df_success.head(top_n).copy()

    if top_samples.empty:
        print("No completed trials found to save.")
        return

    top_samples.insert(0, "timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    top_samples.insert(1, "study_name", study.study_name)

    cols_to_keep = (
        ["timestamp", "study_name", "number", "value"]
        + [c for c in top_samples.columns if c.startswith("params_")]
        + [c for c in top_samples.columns if c.startswith("user_attrs_")]
    )
    cols_to_keep = [c for c in cols_to_keep if c in top_samples.columns]
    top_clean = top_samples[cols_to_keep]

    file_exists = os.path.isfile(filename)
    top_clean.to_csv(filename, mode="a", header=not file_exists, index=False)
    print(f"Appended top {len(top_clean)} trials to: {filename}")


def save_data_multiobj(
    study: Any,
    filename: str = "log_best_trials.csv",
    n_samples: int = 5,
    weights: Optional[List[float]] = None,
) -> None:
    """Normalize multi-objective metrics, apply weights, and save best trials to CSV.

    Args:
        study: Multi-objective Optuna study.
        filename: Destination CSV path.
        n_samples: Number of top trials to record.
        weights: Weights for [mean_tv_cartesian (min), mean_scaling (max), mean_trajectory_error (min)].
    """
    if weights is None:
        weights = [1.0, 1.0, 1.0]

    df = study.trials_dataframe()
    df_success = df[df["state"] == "COMPLETE"].copy()

    val_cols = [c for c in df_success.columns if c.startswith("values_")]
    if not val_cols:
        val_cols = [c for c in df_success.columns if c in ["value"]]

    if val_cols:
        valid_mask = df_success[val_cols[0]] < 9.9
        if valid_mask.sum() >= 2:
            df_success = df_success[valid_mask].copy()

    if df_success.empty or len(df_success) < 2:
        print("Not enough completed trials to normalize and save.")
        return

    def normalize(series: pd.Series, minimize: bool = False) -> pd.Series:
        s_min, s_max = float(series.min()), float(series.max())
        if s_max == s_min:
            return pd.Series(1.0, index=series.index)
        norm = (series - s_min) / (s_max - s_min)
        return 1.0 - norm if minimize else norm

    directions = getattr(study, "directions", None)
    n_objs = len(val_cols)
    w_list = list(weights)[:n_objs] if weights is not None else [1.0] * n_objs
    if len(w_list) < n_objs:
        w_list.extend([1.0] * (n_objs - len(w_list)))

    cost = pd.Series(0.0, index=df_success.index)
    for idx, col in enumerate(val_cols):
        is_min = True
        if directions is not None and idx < len(directions):
            is_min = "min" in str(directions[idx]).lower()
        norm_series = normalize(df_success[col], minimize=is_min)
        cost += w_list[idx] * norm_series

    df_success["calculated_cost"] = cost

    df_sorted = df_success.sort_values(by="calculated_cost", ascending=False)
    cols_for_uniqueness = [c for c in df_sorted.columns if c.startswith("values_") or c.startswith("params_")]

    top_samples = df_sorted.drop_duplicates(subset=cols_for_uniqueness, keep="first").head(n_samples).copy()
    # Mirror derived lambda weights from user_attrs into params_* for load_controller_params_from_csv compatibility
    for name in ("lambda_pos", "lambda_vel", "lambda_acc"):
        p_col = f"params_{name}"
        u_col = f"user_attrs_{name}"
        if p_col not in top_samples.columns and u_col in top_samples.columns:
            top_samples[p_col] = top_samples[u_col]
    top_samples.insert(0, "timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    top_samples.insert(1, "study_name", study.study_name)

    cols_to_keep = (
        ["timestamp", "study_name", "number", "calculated_cost"]
        + [c for c in top_samples.columns if c.startswith("values_")]
        + [c for c in top_samples.columns if c.startswith("params_")]
        + [c for c in top_samples.columns if c.startswith("user_attrs_")]
    )
    cols_to_keep = [c for c in cols_to_keep if c in top_samples.columns]
    top_clean = top_samples[cols_to_keep]

    file_exists = os.path.isfile(filename)
    top_clean.to_csv(filename, mode="a", header=not file_exists, index=False)
    print(f"Saved {len(top_clean)} best multi-objective trials to: {filename}")


def save_data_multitrial(
    study: Any,
    filename: str = "log_best_trials.csv",
    n_samples: int = 5,
    weights: Optional[List[float]] = None,
    scenarios: Optional[List[str]] = None,
) -> None:
    """Aggregate multiple scenario evaluations into a combined Euclidean cost and log best trials."""
    if weights is None:
        weights = [1.0, 2.0, 1.5, 1.0]
    if scenarios is None:
        scenarios = ["h_high", "h_low", "h_025", "h_05"]

    df = study.trials_dataframe()
    df_success = df[df["state"] == "COMPLETE"].copy()

    if df_success.empty or len(df_success) < 2:
        print("Not enough completed trials to normalize and save.")
        return

    def normalize_to_cost(series: pd.Series, maximize: bool = False) -> pd.Series:
        s_min, s_max = float(series.min()), float(series.max())
        if s_max == s_min:
            return pd.Series(0.0, index=series.index)
        if maximize:
            return (s_max - series) / (s_max - s_min)
        return (series - s_min) / (s_max - s_min)

    cost_sum = 0.0
    for sc in scenarios:
        c_viol = normalize_to_cost(df_success[f"user_attrs_{sc}_viol_rate"], maximize=False)
        c_scale = normalize_to_cost(df_success[f"user_attrs_{sc}_mean_scale"], maximize=True)
        c_err = normalize_to_cost(df_success[f"user_attrs_{sc}_traj_err"], maximize=False)
        c_lap = normalize_to_cost(df_success[f"user_attrs_{sc}_lap_count"], maximize=True)

        single_cost = (
            (weights[0] * c_viol) + (weights[1] * c_scale) + (weights[2] * c_err) + (weights[3] * c_lap)
        )
        df_success[f"cost_{sc}"] = single_cost
        cost_sum += single_cost ** 2

    df_success["calculated_cost"] = np.sqrt(cost_sum)
    df_sorted = df_success.sort_values(by="calculated_cost", ascending=True)

    cols_for_uniqueness = [c for c in df_sorted.columns if c.startswith("user_attrs_") or c.startswith("params_")]
    top_samples = df_sorted.drop_duplicates(subset=cols_for_uniqueness, keep="first").head(n_samples).copy()

    top_samples.insert(0, "timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    top_samples.insert(1, "study_name", study.study_name)

    cols_to_keep = (
        ["timestamp", "study_name", "number", "calculated_cost"]
        + [c for c in top_samples.columns if c.startswith("cost_")]
        + [c for c in top_samples.columns if c.startswith("user_attrs_")]
        + [c for c in top_samples.columns if c.startswith("params_")]
    )
    cols_to_keep = [c for c in cols_to_keep if c in top_samples.columns]
    top_clean = top_samples[cols_to_keep]

    file_exists = os.path.isfile(filename)
    top_clean.to_csv(filename, mode="a", header=not file_exists, index=False)
    print(f"Saved {len(top_clean)} best multi-scenario trials to: {filename}")


def _run_worker(target_fn: Callable, args: Tuple, kwargs: Dict, q: Queue) -> None:
    try:
        res = target_fn(*args, **kwargs)
        q.put(("ok", res))
    except Exception as e:
        q.put(("err", repr(e)))


def run_episode_with_timeout(target_fn: Callable, *args: Any, timeout: float = 600.0, **kwargs: Any) -> Any:
    """Execute an evaluation episode function in an isolated process with a hard timeout."""
    q: Queue = Queue()
    p = Process(target=_run_worker, args=(target_fn, args, kwargs, q), daemon=True)
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        raise TimeoutError(f"Episode exceeded timeout of {timeout}s and was terminated")

    try:
        status, payload = q.get_nowait()
    except Empty:
        raise RuntimeError("Worker process terminated prematurely without returning results")

    if status == "ok":
        return payload
    raise RuntimeError(f"Worker process encountered an error: {payload}")


def import_optuna_csv(
    file_path: str,
    h_mean: Optional[float] = None,
    v_mean: Optional[float] = None,
) -> pd.DataFrame:
    """Import Optuna study data from CSV and parse user covariance matrix strings into ndarrays."""
    df = pd.read_csv(file_path)

    if h_mean is not None and v_mean is not None:
        h_str = f"h_mean_{h_mean}"
        v_str = f"v_mean_{v_mean}"
        df = df[df["study_name"].str.contains(h_str) & df["study_name"].str.contains(v_str)]
        if "calculated_cost" in df.columns:
            df = df.sort_values(by="calculated_cost", ascending=False).head(1)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    def parse_matrix(matrix_str: Any) -> Optional[np.ndarray]:
        try:
            return np.array(ast.literal_eval(str(matrix_str)))
        except (ValueError, SyntaxError):
            return None

    if "user_attrs_covariance_matrix" in df.columns:
        df["user_attrs_covariance_matrix"] = df["user_attrs_covariance_matrix"].apply(parse_matrix)

    return df


def read_config_data_from_csv(
    cfg: GaussianControllerConfig,
    filename: str = "log_best_trials.csv",
    h_mean: float = 0.0,
    v_mean: float = 0.0,
) -> None:
    """Populate a GaussianControllerConfig from logged Optuna trials."""
    df = import_optuna_csv(filename, h_mean=h_mean, v_mean=v_mean)
    if df.empty:
        raise ValueError(f"No matching configuration found in {filename} for h_mean={h_mean}, v_mean={v_mean}")

    row = df.iloc[0]
    print(f"Loaded configuration: {row['study_name']}")
    cfg.lambda_pos = float(row["params_lambda_pos"])
    cfg.lambda_vel = float(row["params_lambda_vel"])
    cfg.lambda_acc = float(row["params_lambda_acc"])
    cfg.lambda_scaling = float(row["params_lambda_scaling"])
    cfg.gamma = float(row["params_gamma"])

    gs = GaussianSet()
    gs.lambda_ref = {
        "pos": float(row["params_lambda_pos"]),
        "vel": float(row["params_lambda_vel"]),
        "acc": float(row["params_lambda_acc"]),
        "scaling": float(row["params_lambda_scaling"]),
        "gamma": float(row["params_gamma"]),
    }
    if "user_attrs_covariance_matrix" in row and row["user_attrs_covariance_matrix"] is not None:
        gs.covariance = row["user_attrs_covariance_matrix"]
    if "user_attrs_h_mean" in row:
        gs.means = {
            "h": float(row["user_attrs_h_mean"]),
            "d": float(row["user_attrs_d_mean"]),
            "v_rel": float(row["user_attrs_v_rel_mean"]),
        }
    cfg.gaussian_sets.append(gs)
    cfg.n_gaussian_sets = len(cfg.gaussian_sets)


def read_poly_config_data_from_csv(
    cfg: PolynomialControllerConfig,
    filename: str = "log_best_trials.csv",
    trial_name: str = "",
) -> None:
    """Populate a PolynomialControllerConfig from logged Optuna polynomial trials."""
    df = pd.read_csv(filename)
    if trial_name:
        df = df[df["study_name"].str.contains(trial_name)]
    if df.empty:
        raise ValueError(f"No matching trial for '{trial_name}' in {filename}")

    if "calculated_cost" in df.columns:
        df = df.sort_values(by="calculated_cost", ascending=True)

    row = df.iloc[0]
    cfg.lambda_0_pos = float(row["params_lambda_0_pos"])
    cfg.lambda_0_vel = float(row["params_lambda_0_vel"])
    cfg.lambda_0_acc = float(row["params_lambda_0_acc"])
    cfg.lambda_0_scaling = float(row["params_lambda_0_scaling"])
    cfg.gamma_0 = float(row["params_gamma_0"])

    cfg.lambda_f_pos = float(row["params_lambda_f_pos"])
    cfg.lambda_f_vel = float(row["params_lambda_f_vel"])
    cfg.lambda_f_acc = float(row["params_lambda_f_acc"])
    cfg.lambda_f_scaling = float(row["params_lambda_f_scaling"])
    cfg.gamma_f = float(row["params_gamma_f"])

    cfg.n_pos = float(row["params_n_pos"])
    cfg.n_vel = float(row["params_n_vel"])
    cfg.n_acc = float(row["params_n_acc"])
    cfg.n_scaling = float(row["params_n_scaling"])
    cfg.n_gamma = float(row["params_n_gamma"])

    cfg.m_pos = float(row["params_m_pos"])
    cfg.m_vel = float(row["params_m_vel"])
    cfg.m_acc = float(row["params_m_acc"])
    cfg.m_scaling = float(row["params_m_scaling"])
    cfg.m_gamma = float(row["params_m_gamma"])

    cfg.w_pos = float(row["params_w_pos"])
    cfg.w_vel = float(row["params_w_vel"])
    cfg.w_acc = float(row["params_w_acc"])
    cfg.w_scaling = float(row["params_w_scaling"])
    cfg.w_gamma = float(row["params_w_gamma"])

    cfg.lambda_pos = cfg.lambda_0_pos
    cfg.lambda_vel = cfg.lambda_0_vel
    cfg.lambda_scaling = cfg.lambda_0_scaling
    cfg.lambda_acc = cfg.lambda_0_acc
    cfg.gamma = cfg.gamma_0
