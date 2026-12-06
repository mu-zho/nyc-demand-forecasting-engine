"""Day-ahead probabilistic demand forecasting, 3-fold backtesting, conformal calibration, and SHAP."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import shap
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.features.build_panel import MODEL_FEATURES
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FEATURE_LABELS: dict[str, str] = {
    "zone_id": "NYC Taxi Zone ID",
    "local_hour": "Hour of Day (NYC Local)",
    "local_dow": "Day of Week",
    "local_month": "Month of Year",
    "is_weekend": "Weekend Indicator",
    "hour_sin": "Hour Cyclical (Sin)",
    "hour_cos": "Hour Cyclical (Cos)",
    "dow_sin": "Day-of-Week Cyclical (Sin)",
    "dow_cos": "Day-of-Week Cyclical (Cos)",
    "doy_sin": "Seasonality Day-of-Year (Sin)",
    "doy_cos": "Seasonality Day-of-Year (Cos)",
    "is_holiday": "US / NY Public Holiday",
    "is_holiday_eve": "Holiday Eve",
    "is_airport_zone": "Airport Zone (JFK / LGA / EWR)",
    "temperature_2m": "Temperature (C)",
    "precipitation": "Total Precipitation (mm)",
    "rain": "Rainfall (mm)",
    "snowfall": "Snowfall (cm)",
    "wind_speed_10m": "Wind Speed 10m (km/h)",
    "relative_humidity_2m": "Relative Humidity (%)",
    "is_raining": "Active Rain Flag",
    "is_snowing": "Active Snow Flag",
    "is_freezing": "Freezing Temperature Flag",
    "lag_24h": "Demand Lag 24h (Yesterday)",
    "lag_48h": "Demand Lag 48h",
    "lag_72h": "Demand Lag 72h",
    "lag_168h": "Demand Lag 168h (Same Hour Last Week)",
    "lag_336h": "Demand Lag 336h (2 Weeks Ago)",
    "rolling_mean_24h_s24": "Rolling 24h Mean (Shifted 24h)",
    "rolling_std_24h_s24": "Rolling 24h Volatility (Shifted 24h)",
    "rolling_mean_168h_s24": "Rolling 7d Mean (Shifted 24h)",
    "rolling_max_168h_s24": "Rolling 7d Peak (Shifted 24h)",
    "rolling_mean_672h_s24": "Rolling 28d Mean (Shifted 24h)",
    "same_hour_7d_mean_s24": "Same-Hour 7-Day Mean (Shifted >=24h)",
    "zone_hour_te_s24": "Zone-Hour Historical Target Encoding (Past Only)",
}


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (%)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0:
        return 0.0
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom)


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Quantile pinball loss averaged across observations."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def fit_conformal_offsets(
    y_val: np.ndarray,
    p10_val: np.ndarray,
    p_opt_val: np.ndarray,
    p90_val: np.ndarray,
    alpha_opt: float = 0.75,
    target_cov: float = 0.80,
) -> dict[str, float]:
    """Compute Split CQR interval offset (q_80) and one-sided Newsvendor offset (q_opt)."""
    n = len(y_val)
    scores_80 = np.maximum(p10_val - y_val, y_val - p90_val)
    level_80 = min(1.0, float(np.ceil((n + 1) * target_cov) / n))
    q_80 = float(np.quantile(scores_80, level_80))

    scores_opt = y_val - p_opt_val
    level_opt = min(1.0, float(np.ceil((n + 1) * alpha_opt) / n))
    q_opt = float(np.quantile(scores_opt, level_opt))
    return {"q_80": q_80, "q_opt": q_opt}


def apply_calibrated_quantiles(
    p10_raw: np.ndarray,
    p50_raw: np.ndarray,
    p_opt_raw: np.ndarray,
    p90_raw: np.ndarray,
    offsets: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply conformal offsets and enforce non-negativity + monotonicity."""
    p10 = np.maximum(0.0, p10_raw - offsets["q_80"])
    p50 = np.maximum(0.0, p50_raw)
    p_opt = np.maximum(0.0, p_opt_raw + offsets["q_opt"])
    p90 = np.maximum(0.0, p90_raw + offsets["q_80"])
    sorted_q = np.sort(np.column_stack([p10, p50, p_opt, p90]), axis=1)
    return sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2], sorted_q[:, 3]


def _make_lgbm(objective: str, params: dict[str, Any], seed: int, alpha: float | None = None) -> lgb.LGBMRegressor:
    kwargs = {
        **params,
        "objective": objective,
        "random_state": seed,
        "verbose": -1,
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    return lgb.LGBMRegressor(**kwargs)


def _prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[MODEL_FEATURES].copy()
    X["zone_id"] = X["zone_id"].astype("category")
    return X


def run_training_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run 3-fold backtest, train point + quantile LightGBM, calibrate, compute SHAP, and save bundle."""
    cfg = load_config(config_path)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["project"]["random_seed"])
    lgb_params = dict(cfg["forecasting"]["lgbm_params"])
    c_u = float(cfg["newsvendor"]["underage_cost_usd"])
    c_o = float(cfg["newsvendor"]["overage_cost_usd"])
    alpha_opt = c_u / (c_u + c_o)

    panel_pl = pl.read_parquet(proc_dir / "hourly_panel.parquet")
    warmup_date = datetime.strptime(cfg["temporal_splits"]["warmup_start_local"], "%Y-%m-%d").date()
    train_end_date = datetime.strptime(cfg["temporal_splits"]["train_end_local"], "%Y-%m-%d").date()
    val_end_date = datetime.strptime(cfg["temporal_splits"]["val_end_local"], "%Y-%m-%d").date()

    panel_pd = panel_pl.filter(pl.col("local_date") >= warmup_date).to_pandas()
    panel_pd["local_date_py"] = pd.to_datetime(panel_pd["local_date"]).dt.date

    # 1. 3-Fold Expanding-Window Backtest inside Train (< 2024-09-01)
    fold_records: list[dict[str, Any]] = []
    for fold in cfg["temporal_splits"]["backtest_folds"]:
        f_train_end = datetime.strptime(fold["train_end"], "%Y-%m-%d").date()
        f_val_end = datetime.strptime(fold["val_end"], "%Y-%m-%d").date()
        f_tr = panel_pd[panel_pd["local_date_py"] < f_train_end]
        f_va = panel_pd[(panel_pd["local_date_py"] >= f_train_end) & (panel_pd["local_date_py"] < f_val_end)]

        X_ftr = _prepare_X(f_tr)
        y_ftr = f_tr["trip_count"].to_numpy(dtype=float)
        X_fva = _prepare_X(f_va)
        y_fva = f_va["trip_count"].to_numpy(dtype=float)
        naive_pred = np.maximum(0.0, f_va["lag_168h"].to_numpy(dtype=float))

        f_model = _make_lgbm("regression", {**lgb_params, "n_estimators": 220}, seed)
        f_model.fit(X_ftr, y_ftr, categorical_feature=["zone_id"])
        lgb_pred = np.maximum(0.0, f_model.predict(X_fva))

        fold_records.append(
            {
                "fold": fold["name"],
                "train_rows": int(len(f_tr)),
                "eval_rows": int(len(f_va)),
                "naive_wape_pct": round(compute_wape(y_fva, naive_pred), 2),
                "naive_mae": round(float(mean_absolute_error(y_fva, naive_pred)), 2),
                "lgbm_wape_pct": round(compute_wape(y_fva, lgb_pred), 2),
                "lgbm_mae": round(float(mean_absolute_error(y_fva, lgb_pred)), 2),
                "lgbm_rmse": round(float(root_mean_squared_error(y_fva, lgb_pred)), 2),
            }
        )
    backtest_df = pd.DataFrame(fold_records)
    backtest_df.to_parquet(app_data_dir / "backtest_folds.parquet", index=False, compression="zstd")
    logger.info("3-fold backtest mean LightGBM WAPE: %.2f%% vs Naive %.2f%%", backtest_df["lgbm_wape_pct"].mean(), backtest_df["naive_wape_pct"].mean())

    # 2. Chronological Train / Val / Holdout Split
    train_df = panel_pd[panel_pd["local_date_py"] < train_end_date].copy()
    val_df = panel_pd[(panel_pd["local_date_py"] >= train_end_date) & (panel_pd["local_date_py"] < val_end_date)].copy()
    test_df = panel_pd[panel_pd["local_date_py"] >= val_end_date].copy()

    X_train, y_train = _prepare_X(train_df), train_df["trip_count"].to_numpy(dtype=float)
    X_val, y_val = _prepare_X(val_df), val_df["trip_count"].to_numpy(dtype=float)
    X_test, y_test = _prepare_X(test_df), test_df["trip_count"].to_numpy(dtype=float)

    # 3. Fit Point + Quantile LightGBM models
    point_model = _make_lgbm("regression", lgb_params, seed)
    point_model.fit(X_train, y_train, categorical_feature=["zone_id"])

    q_models: dict[str, lgb.LGBMRegressor] = {}
    for q_key, alpha in [("p10", 0.10), ("p50", 0.50), ("p_opt", alpha_opt), ("p90", 0.90)]:
        qm = _make_lgbm("quantile", lgb_params, seed, alpha=alpha)
        qm.fit(X_train, y_train, categorical_feature=["zone_id"])
        q_models[q_key] = qm

    # 4. Conformal calibration on Validation (2024-09..10)
    p10_val_raw = q_models["p10"].predict(X_val)
    p50_val_raw = q_models["p50"].predict(X_val)
    p_opt_val_raw = q_models["p_opt"].predict(X_val)
    p90_val_raw = q_models["p90"].predict(X_val)

    offsets = fit_conformal_offsets(
        y_val=y_val,
        p10_val=p10_val_raw,
        p_opt_val=p_opt_val_raw,
        p90_val=p90_val_raw,
        alpha_opt=alpha_opt,
        target_cov=float(cfg["forecasting"]["target_interval_coverage"]),
    )

    p10_val_c, p50_val_c, p_opt_val_c, p90_val_c = apply_calibrated_quantiles(
        p10_val_raw, p50_val_raw, p_opt_val_raw, p90_val_raw, offsets
    )
    raw_val_cov = float(np.mean((y_val >= p10_val_raw) & (y_val <= p90_val_raw)) * 100.0)
    cal_val_cov = float(np.mean((y_val >= p10_val_c) & (y_val <= p90_val_c)) * 100.0)

    # 5. Evaluate Holdout Test (2024-11..12)
    naive_test = np.maximum(0.0, test_df["lag_168h"].to_numpy(dtype=float))
    point_test = np.maximum(0.0, point_model.predict(X_test))

    p10_t_raw = q_models["p10"].predict(X_test)
    p50_t_raw = q_models["p50"].predict(X_test)
    p_opt_t_raw = q_models["p_opt"].predict(X_test)
    p90_t_raw = q_models["p90"].predict(X_test)

    p10_t, p50_t, p_opt_t, p90_t = apply_calibrated_quantiles(
        p10_t_raw, p50_t_raw, p_opt_t_raw, p90_t_raw, offsets
    )

    raw_test_cov = float(np.mean((y_test >= p10_t_raw) & (y_test <= p90_t_raw)) * 100.0)
    cal_test_cov = float(np.mean((y_test >= p10_t) & (y_test <= p90_t)) * 100.0)

    holdout_metrics = {
        "seasonal_naive": {
            "wape_pct": round(compute_wape(y_test, naive_test), 2),
            "mae": round(float(mean_absolute_error(y_test, naive_test)), 2),
            "rmse": round(float(root_mean_squared_error(y_test, naive_test)), 2),
        },
        "lightgbm_point": {
            "wape_pct": round(compute_wape(y_test, point_test), 2),
            "mae": round(float(mean_absolute_error(y_test, point_test)), 2),
            "rmse": round(float(root_mean_squared_error(y_test, point_test)), 2),
        },
        "lightgbm_quantile_calibrated": {
            "p50_wape_pct": round(compute_wape(y_test, p50_t), 2),
            "p50_mae": round(float(mean_absolute_error(y_test, p50_t)), 2),
            "p50_rmse": round(float(root_mean_squared_error(y_test, p50_t)), 2),
            "pinball_p10": round(compute_pinball_loss(y_test, p10_t, 0.10), 3),
            "pinball_p50": round(compute_pinball_loss(y_test, p50_t, 0.50), 3),
            "pinball_p_opt": round(compute_pinball_loss(y_test, p_opt_t, alpha_opt), 3),
            "pinball_p90": round(compute_pinball_loss(y_test, p90_t, 0.90), 3),
            "raw_80pct_coverage_pct": round(raw_test_cov, 2),
            "calibrated_80pct_coverage_pct": round(cal_test_cov, 2),
            "mean_interval_width_trips": round(float(np.mean(p90_t - p10_t)), 2),
        },
    }

    # 6. Global SHAP Explainability on P_opt model (2,000 stratified holdout rows)
    shap_sample = test_df.sample(n=min(2000, len(test_df)), random_state=seed)
    X_shap = _prepare_X(shap_sample)
    explainer = shap.TreeExplainer(q_models["p_opt"])
    shap_vals = explainer.shap_values(X_shap)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = (
        pd.DataFrame(
            {
                "feature": MODEL_FEATURES,
                "label": [FEATURE_LABELS.get(f, f) for f in MODEL_FEATURES],
                "mean_abs_shap": np.round(mean_abs_shap, 4),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df.to_parquet(app_data_dir / "global_shap_importance.parquet", index=False, compression="zstd")

    # 7. Save compact inference bundle + holdout predictions
    bundle = {
        "feature_names": MODEL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "alpha_opt": alpha_opt,
        "offsets": offsets,
        "point_model": point_model,
        "quantile_models": q_models,
        "zone_categories": list(X_train["zone_id"].cat.categories),
    }
    bundle_full_path = models_dir / "forecast_bundle.joblib"
    bundle_app_path = app_data_dir / "forecast_bundle.joblib"
    joblib.dump(bundle, bundle_full_path, compress=3)
    joblib.dump(bundle, bundle_app_path, compress=3)
    bundle_mb = round(bundle_app_path.stat().st_size / (1024 * 1024), 2)

    holdout_out = test_df[
        [
            "zone_id",
            "borough",
            "zone_name",
            "hour_utc",
            "local_date",
            "local_hour",
            "local_dow",
            "is_weekend",
            "is_holiday",
            "is_airport_zone",
            "temperature_2m",
            "precipitation",
            "rain",
            "snowfall",
            "wind_speed_10m",
            "lag_24h",
            "lag_168h",
            "trip_count",
        ]
    ].copy()
    holdout_out["pred_point"] = np.round(point_test, 2)
    holdout_out["pred_p10"] = np.round(p10_t, 2)
    holdout_out["pred_p50"] = np.round(p50_t, 2)
    holdout_out["pred_p_opt"] = np.round(p_opt_t, 2)
    holdout_out["pred_p90"] = np.round(p90_t, 2)
    holdout_out.to_parquet(app_data_dir / "holdout_predictions.parquet", index=False, compression="zstd")

    # 8. Log experiment to local MLflow SQLite store
    import mlflow

    mlflow_db_path = resolve_path("mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
    mlflow.set_experiment("nyc-demand-forecasting")
    with mlflow.start_run(run_name="lightgbm-quantile-conformal"):
        mlflow.log_params({"alpha_opt": alpha_opt, **lgb_params})
        mlflow.log_metrics(
            {
                "holdout_point_wape_pct": holdout_metrics["lightgbm_point"]["wape_pct"],
                "holdout_p50_wape_pct": holdout_metrics["lightgbm_quantile_calibrated"]["p50_wape_pct"],
                "holdout_naive_wape_pct": holdout_metrics["seasonal_naive"]["wape_pct"],
                "holdout_80pct_coverage_pct": holdout_metrics["lightgbm_quantile_calibrated"]["calibrated_80pct_coverage_pct"],
                "conformal_q_80": offsets["q_80"],
                "conformal_q_opt": offsets["q_opt"],
            }
        )

    forecasting_summary = {
        "alpha_opt": round(alpha_opt, 4),
        "splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "holdout_test_rows": int(len(test_df)),
            "warmup_start_local": cfg["temporal_splits"]["warmup_start_local"],
            "train_end_local": cfg["temporal_splits"]["train_end_local"],
            "val_end_local": cfg["temporal_splits"]["val_end_local"],
        },
        "backtest_3fold": fold_records,
        "backtest_mean_lgbm_wape_pct": round(float(backtest_df["lgbm_wape_pct"].mean()), 2),
        "backtest_mean_naive_wape_pct": round(float(backtest_df["naive_wape_pct"].mean()), 2),
        "conformal_calibration_val": {
            "q_80_offset": round(offsets["q_80"], 3),
            "q_opt_offset": round(offsets["q_opt"], 3),
            "raw_val_80pct_coverage_pct": round(raw_val_cov, 2),
            "calibrated_val_80pct_coverage_pct": round(cal_val_cov, 2),
        },
        "holdout_test": holdout_metrics,
        "top_10_shap_features": shap_df.head(10).to_dict(orient="records"),
        "bundle_size_mb": bundle_mb,
    }
    update_metrics_summary("forecasting", forecasting_summary, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Holdout Test: LightGBM WAPE %.2f%% vs Naive %.2f%% | 80%% Coverage %.2f%% (raw %.2f%%) | Bundle %.2f MB",
        holdout_metrics["lightgbm_point"]["wape_pct"],
        holdout_metrics["seasonal_naive"]["wape_pct"],
        cal_test_cov,
        raw_test_cov,
        bundle_mb,
    )
    return forecasting_summary


if __name__ == "__main__":
    run_training_pipeline()
