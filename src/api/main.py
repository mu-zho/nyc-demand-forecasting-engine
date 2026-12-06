"""FastAPI service for day-ahead probabilistic taxi demand forecasting and fleet capacity optimization."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import holidays
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.capacity_optimizer import (
    compute_optimal_quantile,
    interpolate_quantile_capacity,
)
from src.models.train_forecast import apply_calibrated_quantiles
from src.utils.config import load_config, load_metrics_summary, resolve_path

NY_TZ = ZoneInfo("America/New_York")
US_HOLIDAYS = holidays.country_holidays("US", years=[2024, 2025])


@lru_cache(maxsize=1)
def get_artifacts() -> dict[str, Any]:
    """Load config, model bundle, SHAP explainer, zone metadata, and metrics once."""
    cfg = load_config()
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    bundle_path = app_data_dir / "forecast_bundle.joblib"
    if not bundle_path.exists():
        bundle_path = resolve_path(cfg["paths"]["models_dir"]) / "forecast_bundle.joblib"
    bundle = joblib.load(bundle_path)
    explainer = shap.TreeExplainer(bundle["quantile_models"]["p_opt"])
    top_zones = pd.read_parquet(app_data_dir / "top30_zones.parquet")
    zone_lookup = top_zones.set_index("zone_id").to_dict(orient="index")
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    return {
        "cfg": cfg,
        "bundle": bundle,
        "bundle_size_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
        "explainer": explainer,
        "zone_lookup": zone_lookup,
        "metrics": metrics,
    }


class ForecastRequest(BaseModel):
    """Input payload for day-ahead probabilistic demand forecast."""

    zone_id: int = Field(..., ge=1, le=263, description="NYC TLC Pickup Location ID (Top-30 zone)")
    target_hour_iso: str = Field(
        default="2024-11-15T18:00:00",
        description="Target forecast local hour in America/New_York ISO format",
    )
    temperature_2m: float = Field(default=8.5, ge=-30.0, le=50.0)
    rain: float = Field(default=0.0, ge=0.0, le=200.0)
    snowfall: float = Field(default=0.0, ge=0.0, le=200.0)
    wind_speed_10m: float = Field(default=12.0, ge=0.0, le=150.0)
    relative_humidity_2m: float = Field(default=65.0, ge=0.0, le=100.0)
    lag_24h: float = Field(..., ge=0.0, le=10000.0)
    lag_48h: float | None = Field(default=None, ge=0.0, le=10000.0)
    lag_72h: float | None = Field(default=None, ge=0.0, le=10000.0)
    lag_168h: float = Field(..., ge=0.0, le=10000.0)
    lag_336h: float | None = Field(default=None, ge=0.0, le=10000.0)
    rolling_mean_24h_s24: float | None = Field(default=None, ge=0.0)
    rolling_std_24h_s24: float | None = Field(default=None, ge=0.0)
    rolling_mean_168h_s24: float | None = Field(default=None, ge=0.0)
    rolling_max_168h_s24: float | None = Field(default=None, ge=0.0)
    rolling_mean_672h_s24: float | None = Field(default=None, ge=0.0)
    same_hour_7d_mean_s24: float | None = Field(default=None, ge=0.0)
    zone_hour_te_s24: float | None = Field(default=None, ge=0.0)


class ShapDriver(BaseModel):
    """Feature attribution entry for P_opt forecast."""

    feature: str
    label: str
    shap_value: float


class ForecastResponse(BaseModel):
    """Calibrated probabilistic demand forecast output."""

    zone_id: int
    borough: str
    zone_name: str
    target_hour_local: str
    point_forecast: float
    p10: float
    p50: float
    p_opt: float
    p90: float
    alpha_opt: float
    interval_width_80pct: float
    top_shap_drivers: list[ShapDriver]


class CapacityOptimizeRequest(BaseModel):
    """Input quantiles and asymmetric unit costs for Newsvendor dispatch sizing."""

    p10: float = Field(..., ge=0.0)
    p50: float = Field(..., ge=0.0)
    p75: float = Field(..., ge=0.0)
    p90: float = Field(..., ge=0.0)
    underage_cost_usd: float = Field(default=18.0, gt=0.0, le=500.0)
    overage_cost_usd: float = Field(default=6.0, gt=0.0, le=500.0)


class CapacityOptimizeResponse(BaseModel):
    """Optimal Newsvendor capacity target and quantile summary."""

    alpha_opt: float
    underage_cost_usd: float
    overage_cost_usd: float
    recommended_capacity_units: float
    median_p50_units: float
    safety_buffer_units: float


app = FastAPI(
    title="NYC Demand Forecasting & Fleet Capacity Engine API",
    version="0.1.0",
    description="Conformal quantile taxi demand forecasting and asymmetric Newsvendor dispatch API.",
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and model bundle readiness check."""
    arts = get_artifacts()
    bundle = arts["bundle"]
    return {
        "status": "ok",
        "model_loaded": True,
        "bundle_size_mb": arts["bundle_size_mb"],
        "feature_count": len(bundle["feature_names"]),
        "supported_zones": len(bundle["zone_categories"]),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return splits, conformal offsets, Holdout accuracy, and Newsvendor KPIs."""
    arts = get_artifacts()
    metrics = arts["metrics"]
    bundle = arts["bundle"]
    return {
        "alpha_opt": bundle["alpha_opt"],
        "conformal_offsets": bundle["offsets"],
        "splits": metrics.get("forecasting", {}).get("splits", {}),
        "holdout_forecasting": metrics.get("forecasting", {}).get("holdout_test", {}),
        "holdout_optimization": {
            "base_unit_costs": metrics.get("optimization", {}).get("base_unit_costs", {}),
            "savings_vs_p50_usd": metrics.get("optimization", {}).get("savings_vs_p50_usd"),
            "savings_vs_p50_pct": metrics.get("optimization", {}).get("savings_vs_p50_pct"),
            "savings_vs_naive_usd": metrics.get("optimization", {}).get("savings_vs_naive_usd"),
            "savings_vs_naive_pct": metrics.get("optimization", {}).get("savings_vs_naive_pct"),
        },
        "top_zones_count": len(bundle["zone_categories"]),
    }


def _build_feature_row(req: ForecastRequest, arts: dict[str, Any]) -> pd.DataFrame:
    bundle = arts["bundle"]
    cfg = arts["cfg"]
    try:
        dt = datetime.fromisoformat(req.target_hour_iso)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid target_hour_iso: {exc}") from exc

    local_dt = dt.replace(tzinfo=NY_TZ) if dt.tzinfo is None else dt.astimezone(NY_TZ)
    local_hour = local_dt.hour
    local_dow = local_dt.weekday()
    local_month = local_dt.month
    local_doy = local_dt.timetuple().tm_yday
    is_weekend = int(local_dow >= 5)
    local_date = local_dt.date()
    is_holiday = int(local_date in US_HOLIDAYS)
    is_holiday_eve = int((local_date + timedelta(days=1)) in US_HOLIDAYS)
    airport_ids = set(cfg["panel"]["airport_zone_ids"])
    is_airport_zone = int(req.zone_id in airport_ids)

    precipitation = max(float(req.rain), float(req.snowfall))
    row: dict[str, Any] = {
        "zone_id": req.zone_id,
        "local_hour": local_hour,
        "local_dow": local_dow,
        "local_month": local_month,
        "is_weekend": is_weekend,
        "hour_sin": math.sin(2.0 * math.pi * local_hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * local_hour / 24.0),
        "dow_sin": math.sin(2.0 * math.pi * local_dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * local_dow / 7.0),
        "doy_sin": math.sin(2.0 * math.pi * local_doy / 366.0),
        "doy_cos": math.cos(2.0 * math.pi * local_doy / 366.0),
        "is_holiday": is_holiday,
        "is_holiday_eve": is_holiday_eve,
        "is_airport_zone": is_airport_zone,
        "temperature_2m": float(req.temperature_2m),
        "precipitation": precipitation,
        "rain": float(req.rain),
        "snowfall": float(req.snowfall),
        "wind_speed_10m": float(req.wind_speed_10m),
        "relative_humidity_2m": float(req.relative_humidity_2m),
        "is_raining": int(req.rain > 0.1),
        "is_snowing": int(req.snowfall > 0.05),
        "is_freezing": int(req.temperature_2m <= 0.0),
        "lag_24h": float(req.lag_24h),
        "lag_48h": float(req.lag_48h if req.lag_48h is not None else req.lag_24h),
        "lag_72h": float(req.lag_72h if req.lag_72h is not None else req.lag_24h),
        "lag_168h": float(req.lag_168h),
        "lag_336h": float(req.lag_336h if req.lag_336h is not None else req.lag_168h),
        "rolling_mean_24h_s24": float(
            req.rolling_mean_24h_s24 if req.rolling_mean_24h_s24 is not None else req.lag_24h
        ),
        "rolling_std_24h_s24": float(
            req.rolling_std_24h_s24 if req.rolling_std_24h_s24 is not None else 0.25 * req.lag_24h
        ),
        "rolling_mean_168h_s24": float(
            req.rolling_mean_168h_s24 if req.rolling_mean_168h_s24 is not None else req.lag_168h
        ),
        "rolling_max_168h_s24": float(
            req.rolling_max_168h_s24 if req.rolling_max_168h_s24 is not None else 1.6 * req.lag_168h
        ),
        "rolling_mean_672h_s24": float(
            req.rolling_mean_672h_s24 if req.rolling_mean_672h_s24 is not None else req.lag_168h
        ),
        "same_hour_7d_mean_s24": float(
            req.same_hour_7d_mean_s24 if req.same_hour_7d_mean_s24 is not None else req.lag_168h
        ),
        "zone_hour_te_s24": float(
            req.zone_hour_te_s24 if req.zone_hour_te_s24 is not None else req.lag_168h
        ),
    }
    X = pd.DataFrame([row])[bundle["feature_names"]]
    X["zone_id"] = pd.Categorical(X["zone_id"], categories=bundle["zone_categories"])
    return X


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest) -> ForecastResponse:
    """Predict calibrated probabilistic demand quantiles and local SHAP drivers."""
    arts = get_artifacts()
    bundle = arts["bundle"]
    if req.zone_id not in set(bundle["zone_categories"]):
        raise HTTPException(
            status_code=422,
            detail=f"zone_id={req.zone_id} is outside the Top-30 modeled zones.",
        )

    X = _build_feature_row(req, arts)
    point_pred = float(max(0.0, bundle["point_model"].predict(X)[0]))
    p10_raw = bundle["quantile_models"]["p10"].predict(X)
    p50_raw = bundle["quantile_models"]["p50"].predict(X)
    p_opt_raw = bundle["quantile_models"]["p_opt"].predict(X)
    p90_raw = bundle["quantile_models"]["p90"].predict(X)

    p10, p50, p_opt, p90 = apply_calibrated_quantiles(
        p10_raw, p50_raw, p_opt_raw, p90_raw, bundle["offsets"]
    )
    shap_vals = np.asarray(arts["explainer"].shap_values(X))[0]
    feat_names = bundle["feature_names"]
    feat_labels = bundle["feature_labels"]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:5]
    drivers = [
        ShapDriver(
            feature=feat_names[int(i)],
            label=feat_labels.get(feat_names[int(i)], feat_names[int(i)]),
            shap_value=round(float(shap_vals[int(i)]), 3),
        )
        for i in top_idx
    ]

    zmeta = arts["zone_lookup"].get(req.zone_id, {"borough": "Unknown", "zone_name": f"Zone {req.zone_id}"})
    p10_f = round(float(p10[0]), 2)
    p50_f = round(float(p50[0]), 2)
    p_opt_f = round(float(p_opt[0]), 2)
    p90_f = round(float(p90[0]), 2)

    return ForecastResponse(
        zone_id=req.zone_id,
        borough=str(zmeta["borough"]),
        zone_name=str(zmeta["zone_name"]),
        target_hour_local=req.target_hour_iso,
        point_forecast=round(point_pred, 2),
        p10=p10_f,
        p50=p50_f,
        p_opt=p_opt_f,
        p90=p90_f,
        alpha_opt=round(float(bundle["alpha_opt"]), 4),
        interval_width_80pct=round(p90_f - p10_f, 2),
        top_shap_drivers=drivers,
    )


@app.post("/optimize-capacity", response_model=CapacityOptimizeResponse)
def optimize_capacity(req: CapacityOptimizeRequest) -> CapacityOptimizeResponse:
    """Compute exact Newsvendor fleet capacity target from calibrated quantile forecasts."""
    alpha_opt = compute_optimal_quantile(req.underage_cost_usd, req.overage_cost_usd)
    rec = float(
        interpolate_quantile_capacity(
            np.array([req.p10]),
            np.array([req.p50]),
            np.array([req.p75]),
            np.array([req.p90]),
            alpha_opt,
        )[0]
    )
    return CapacityOptimizeResponse(
        alpha_opt=round(alpha_opt, 4),
        underage_cost_usd=round(req.underage_cost_usd, 2),
        overage_cost_usd=round(req.overage_cost_usd, 2),
        recommended_capacity_units=round(rec, 2),
        median_p50_units=round(req.p50, 2),
        safety_buffer_units=round(rec - req.p50, 2),
    )
