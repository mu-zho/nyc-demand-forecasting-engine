"""Exact Newsvendor fleet capacity optimizer, cost sensitivity, and weather noise stress test."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def compute_optimal_quantile(underage_cost: float, overage_cost: float) -> float:
    """Compute exact Newsvendor critical ratio alpha* = c_u / (c_u + c_o)."""
    if underage_cost <= 0 or overage_cost <= 0:
        raise ValueError("Both underage_cost and overage_cost must be positive")
    return float(underage_cost / (underage_cost + overage_cost))


def evaluate_newsvendor_allocation(
    y_true: np.ndarray,
    capacity: np.ndarray,
    underage_cost: float,
    overage_cost: float,
) -> dict[str, float]:
    """Evaluate total asymmetric fleet cost, unmet demand rate, and over-capacity rate."""
    y = np.asarray(y_true, dtype=float)
    q = np.maximum(0.0, np.round(np.asarray(capacity, dtype=float)))

    unmet = np.maximum(y - q, 0.0)
    excess = np.maximum(q - y, 0.0)

    under_cost = float(np.sum(unmet) * underage_cost)
    over_cost = float(np.sum(excess) * overage_cost)
    total_cost = under_cost + over_cost
    total_demand = float(np.sum(y))
    total_cap = float(np.sum(q))

    return {
        "total_cost_usd": round(total_cost, 2),
        "underage_cost_total_usd": round(under_cost, 2),
        "overage_cost_total_usd": round(over_cost, 2),
        "cost_per_demand_trip_usd": round(total_cost / max(total_demand, 1.0), 4),
        "unmet_trips": int(round(float(np.sum(unmet)))),
        "excess_capacity_units": int(round(float(np.sum(excess)))),
        "unmet_demand_rate_pct": round(100.0 * float(np.sum(unmet)) / max(total_demand, 1.0), 2),
        "over_capacity_rate_pct": round(100.0 * float(np.sum(excess)) / max(total_cap, 1.0), 2),
    }


def interpolate_quantile_capacity(
    p10: np.ndarray,
    p50: np.ndarray,
    p75: np.ndarray,
    p90: np.ndarray,
    target_alpha: float,
) -> np.ndarray:
    """Piecewise-linearly interpolate fleet capacity across calibrated (P10, P50, P75, P90) curves."""
    a = float(target_alpha)
    if a <= 0.10:
        slope = (p50 - p10) / 0.40
        return np.maximum(0.0, p10 + (a - 0.10) * slope)
    if a <= 0.50:
        w = (a - 0.10) / 0.40
        return np.maximum(0.0, p10 + w * (p50 - p10))
    if a <= 0.75:
        w = (a - 0.50) / 0.25
        return np.maximum(0.0, p50 + w * (p75 - p50))
    if a <= 0.90:
        w = (a - 0.75) / 0.15
        return np.maximum(0.0, p75 + w * (p90 - p75))
    slope = (p90 - p75) / 0.15
    return np.maximum(0.0, p90 + (a - 0.90) * slope)


def simulate_weather_noise_impact(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stress-test Holdout forecast & Newsvendor cost under realistic 24h weather forecast errors."""
    from datetime import datetime

    import joblib
    import polars as pl

    from src.features.build_panel import MODEL_FEATURES
    from src.models.train_forecast import apply_calibrated_quantiles, compute_wape

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    bundle = joblib.load(app_data_dir / "forecast_bundle.joblib")

    val_end_date = datetime.strptime(cfg["temporal_splits"]["val_end_local"], "%Y-%m-%d").date()
    panel_pl = pl.read_parquet(proc_dir / "hourly_panel.parquet")
    test_df = panel_pl.filter(pl.col("local_date") >= val_end_date).to_pandas()

    X_base = test_df[MODEL_FEATURES].copy()
    X_base["zone_id"] = pd.Categorical(X_base["zone_id"], categories=bundle["zone_categories"])
    y_test = test_df["trip_count"].to_numpy(dtype=float)

    c_u = float(cfg["newsvendor"]["underage_cost_usd"])
    c_o = float(cfg["newsvendor"]["overage_cost_usd"])
    offsets = bundle["offsets"]

    # Clean weather baseline (apples-to-apples with monotonic calibrated quantiles)
    _, p50_clean, p_opt_clean, _ = apply_calibrated_quantiles(
        bundle["quantile_models"]["p10"].predict(X_base),
        bundle["quantile_models"]["p50"].predict(X_base),
        bundle["quantile_models"]["p_opt"].predict(X_base),
        bundle["quantile_models"]["p90"].predict(X_base),
        offsets,
    )
    clean_wape = compute_wape(y_test, p50_clean)
    clean_cost = evaluate_newsvendor_allocation(y_test, p_opt_clean, c_u, c_o)["total_cost_usd"]

    noise_cfg = cfg["weather_noise_simulation"]
    n_draws = int(noise_cfg["n_draws"])
    seed = int(cfg["project"]["random_seed"])

    noisy_wapes: list[float] = []
    noisy_costs: list[float] = []
    noisy_covs: list[float] = []

    for draw in range(n_draws):
        rng = np.random.default_rng(seed + draw)
        X_n = X_base.copy()
        X_n["temperature_2m"] = X_n["temperature_2m"] + rng.normal(0.0, float(noise_cfg["temp_std_c"]), len(X_n))
        X_n["wind_speed_10m"] = np.maximum(
            0.0, X_n["wind_speed_10m"] + rng.normal(0.0, float(noise_cfg["wind_std_kmh"]), len(X_n))
        )

        # Multiplicative rain noise + light-shower false-alarm/miss flips
        rain_mult = np.maximum(0.0, 1.0 + rng.normal(0.0, float(noise_cfg["precip_rel_std"]), len(X_n)))
        rain_noisy = X_n["rain"].to_numpy(dtype=float) * rain_mult
        flip_mask = rng.random(len(X_n)) < float(noise_cfg["precip_flip_prob"])
        is_wet = rain_noisy > 0.05
        rain_noisy = np.where(flip_mask & is_wet, 0.0, np.where(flip_mask & ~is_wet, 0.4, rain_noisy))

        X_n["rain"] = rain_noisy
        X_n["precipitation"] = np.maximum(rain_noisy, X_n["snowfall"].to_numpy(dtype=float))
        X_n["is_raining"] = (X_n["rain"] > 0.1).astype(int)
        X_n["is_snowing"] = (X_n["snowfall"] > 0.05).astype(int)
        X_n["is_freezing"] = (X_n["temperature_2m"] <= 0.0).astype(int)

        p10_n, p50_n, p_opt_n, p90_n = apply_calibrated_quantiles(
            bundle["quantile_models"]["p10"].predict(X_n),
            bundle["quantile_models"]["p50"].predict(X_n),
            bundle["quantile_models"]["p_opt"].predict(X_n),
            bundle["quantile_models"]["p90"].predict(X_n),
            offsets,
        )
        noisy_wapes.append(compute_wape(y_test, p50_n))
        noisy_costs.append(evaluate_newsvendor_allocation(y_test, p_opt_n, c_u, c_o)["total_cost_usd"])
        noisy_covs.append(float(np.mean((y_test >= p10_n) & (y_test <= p90_n)) * 100.0))

    mean_noisy_wape = float(np.mean(noisy_wapes))
    mean_noisy_cost = float(np.mean(noisy_costs))
    return {
        "n_draws": n_draws,
        "temp_std_c": float(noise_cfg["temp_std_c"]),
        "wind_std_kmh": float(noise_cfg["wind_std_kmh"]),
        "precip_flip_prob": float(noise_cfg["precip_flip_prob"]),
        "clean_p50_wape_pct": round(clean_wape, 2),
        "noisy_p50_wape_pct": round(mean_noisy_wape, 2),
        "wape_delta_pp": round(mean_noisy_wape - clean_wape, 3),
        "clean_newsvendor_cost_usd": round(clean_cost, 2),
        "noisy_newsvendor_cost_usd": round(mean_noisy_cost, 2),
        "cost_delta_pct": round(100.0 * (mean_noisy_cost - clean_cost) / max(clean_cost, 1.0), 2),
        "noisy_80pct_coverage_pct": round(float(np.mean(noisy_covs)), 2),
    }


def run_capacity_optimization(config_path: str | Path | None = None) -> dict[str, Any]:
    """Compare Seasonal Naive, Point P50, and Exact Newsvendor capacity policies on Holdout Test."""
    cfg = load_config(config_path)
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    holdout = pd.read_parquet(app_data_dir / "holdout_predictions.parquet")

    y = holdout["trip_count"].to_numpy(dtype=float)
    q_naive = holdout["lag_168h"].to_numpy(dtype=float)
    q_p10 = holdout["pred_p10"].to_numpy(dtype=float)
    q_p50 = holdout["pred_p50"].to_numpy(dtype=float)
    q_opt = holdout["pred_p_opt"].to_numpy(dtype=float)
    q_p90 = holdout["pred_p90"].to_numpy(dtype=float)

    c_u = float(cfg["newsvendor"]["underage_cost_usd"])
    c_o = float(cfg["newsvendor"]["overage_cost_usd"])
    alpha_opt = compute_optimal_quantile(c_u, c_o)

    res_naive = evaluate_newsvendor_allocation(y, q_naive, c_u, c_o)
    res_p50 = evaluate_newsvendor_allocation(y, q_p50, c_u, c_o)
    res_opt = evaluate_newsvendor_allocation(y, q_opt, c_u, c_o)

    savings_vs_naive = round(res_naive["total_cost_usd"] - res_opt["total_cost_usd"], 2)
    savings_vs_p50 = round(res_p50["total_cost_usd"] - res_opt["total_cost_usd"], 2)

    sensitivity_rows: list[dict[str, Any]] = []
    for sc in cfg["newsvendor"]["sensitivity_scenarios"]:
        sc_cu = float(sc["underage_cost_usd"])
        sc_co = float(sc["overage_cost_usd"])
        sc_alpha = compute_optimal_quantile(sc_cu, sc_co)
        q_sc = interpolate_quantile_capacity(q_p10, q_p50, q_opt, q_p90, sc_alpha)
        ev_p50 = evaluate_newsvendor_allocation(y, q_p50, sc_cu, sc_co)
        ev_opt = evaluate_newsvendor_allocation(y, q_sc, sc_cu, sc_co)
        ev_naive = evaluate_newsvendor_allocation(y, q_naive, sc_cu, sc_co)
        sensitivity_rows.append(
            {
                "scenario": sc["name"],
                "underage_cost_usd": sc_cu,
                "overage_cost_usd": sc_co,
                "alpha_opt": round(sc_alpha, 4),
                "naive_cost_usd": ev_naive["total_cost_usd"],
                "point_p50_cost_usd": ev_p50["total_cost_usd"],
                "newsvendor_cost_usd": ev_opt["total_cost_usd"],
                "savings_vs_p50_usd": round(ev_p50["total_cost_usd"] - ev_opt["total_cost_usd"], 2),
                "savings_vs_naive_usd": round(ev_naive["total_cost_usd"] - ev_opt["total_cost_usd"], 2),
                "unmet_demand_rate_pct": ev_opt["unmet_demand_rate_pct"],
            }
        )

    weather_noise = simulate_weather_noise_impact(cfg)

    opt_summary = {
        "base_unit_costs": {
            "underage_cost_usd": c_u,
            "overage_cost_usd": c_o,
            "alpha_opt": round(alpha_opt, 4),
        },
        "holdout_policies": {
            "seasonal_naive": res_naive,
            "point_p50": res_p50,
            "newsvendor_p_opt": res_opt,
        },
        "savings_vs_naive_usd": savings_vs_naive,
        "savings_vs_naive_pct": round(100.0 * savings_vs_naive / max(res_naive["total_cost_usd"], 1.0), 2),
        "savings_vs_p50_usd": savings_vs_p50,
        "savings_vs_p50_pct": round(100.0 * savings_vs_p50 / max(res_p50["total_cost_usd"], 1.0), 2),
        "sensitivity_scenarios": sensitivity_rows,
        "weather_noise_stress_test": weather_noise,
    }
    update_metrics_summary("optimization", opt_summary, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Newsvendor Holdout Cost: $%s vs P50 $%s (saves $%s / %.2f%%) vs Naive $%s (saves $%s / %.2f%%)",
        f"{res_opt['total_cost_usd']:,.2f}",
        f"{res_p50['total_cost_usd']:,.2f}",
        f"{savings_vs_p50:,.2f}",
        opt_summary["savings_vs_p50_pct"],
        f"{res_naive['total_cost_usd']:,.2f}",
        f"{savings_vs_naive:,.2f}",
        opt_summary["savings_vs_naive_pct"],
    )
    return opt_summary


if __name__ == "__main__":
    run_capacity_optimization()
