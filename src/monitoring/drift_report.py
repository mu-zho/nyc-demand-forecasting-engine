"""Evidently AI temporal drift report comparing Train (Jan-Aug 2024) vs Holdout (Nov-Dec 2024)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import polars as pl
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features.build_panel import MODEL_FEATURES
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MONITORED_COLUMNS: list[str] = [
    "trip_count",
    "lag_24h",
    "lag_168h",
    "rolling_mean_168h_s24",
    "rolling_std_24h_s24",
    "zone_hour_te_s24",
    "temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "relative_humidity_2m",
    "is_holiday",
    "is_freezing",
]


def run_drift_report(config_path: str | Path | None = None) -> dict[str, Any]:
    """Compare Train reference window vs Holdout Test window using Evidently DataDriftPreset."""
    cfg = load_config(config_path)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    drift_html_path = resolve_path(cfg["paths"]["drift_report_path"])
    drift_html_path.parent.mkdir(parents=True, exist_ok=True)

    warmup_date = datetime.strptime(cfg["temporal_splits"]["warmup_start_local"], "%Y-%m-%d").date()
    train_end_date = datetime.strptime(cfg["temporal_splits"]["train_end_local"], "%Y-%m-%d").date()
    val_end_date = datetime.strptime(cfg["temporal_splits"]["val_end_local"], "%Y-%m-%d").date()

    panel_pl = pl.read_parquet(proc_dir / "hourly_panel.parquet").filter(
        pl.col("local_date") >= warmup_date
    )
    ref_df = panel_pl.filter(pl.col("local_date") < train_end_date).to_pandas()
    cur_df = panel_pl.filter(pl.col("local_date") >= val_end_date).to_pandas()

    bundle = joblib.load(app_data_dir / "forecast_bundle.joblib")
    X_ref = ref_df[MODEL_FEATURES].copy()
    X_ref["zone_id"] = pd.Categorical(X_ref["zone_id"], categories=bundle["zone_categories"])
    X_cur = cur_df[MODEL_FEATURES].copy()
    X_cur["zone_id"] = pd.Categorical(X_cur["zone_id"], categories=bundle["zone_categories"])

    ref_df["predicted_p_opt"] = bundle["quantile_models"]["p_opt"].predict(X_ref) + bundle["offsets"]["q_opt"]
    cur_df["predicted_p_opt"] = bundle["quantile_models"]["p_opt"].predict(X_cur) + bundle["offsets"]["q_opt"]

    cols = MONITORED_COLUMNS + ["predicted_p_opt"]
    ref_sub = ref_df[cols].copy()
    cur_sub = cur_df[cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_sub, current_data=cur_sub)
    snapshot.save_html(str(drift_html_path))

    snap_dict = snapshot.dict()
    drifted_count = 0
    drift_share = 0.0
    column_drifts: list[dict[str, Any]] = []

    for m in snap_dict.get("metrics", []):
        m_cfg = m.get("config", {})
        m_type = str(m_cfg.get("type", ""))
        if "DriftedColumnsCount" in m_type:
            val = m.get("value", {})
            drifted_count = int(round(float(val.get("count", 0))))
            drift_share = round(float(val.get("share", 0.0)), 4)
        elif "ValueDrift" in m_type:
            col = str(m_cfg.get("column", ""))
            method = str(m_cfg.get("method", ""))
            thresh = float(m_cfg.get("threshold", 0.05))
            stat_val = float(m.get("value", 0.0))
            is_p_val = "p_value" in method.lower()
            is_drifted = (stat_val < thresh) if is_p_val else (stat_val >= thresh)

            ref_mean = round(float(ref_sub[col].mean()), 3)
            cur_mean = round(float(cur_sub[col].mean()), 3)
            column_drifts.append(
                {
                    "column": col,
                    "method": method,
                    "threshold": thresh,
                    "stat_value": round(stat_val, 5),
                    "drifted": bool(is_drifted),
                    "shift_summary": f"{ref_mean} -> {cur_mean}",
                }
            )

    column_drifts.sort(
        key=lambda r: (
            not r["drifted"],
            -r["stat_value"] if "p_value" not in r["method"].lower() else r["stat_value"],
        )
    )

    drift_metrics = {
        "reference_window": f"{cfg['temporal_splits']['warmup_start_local']} to < {cfg['temporal_splits']['train_end_local']}",
        "current_window": f">= {cfg['temporal_splits']['val_end_local']}",
        "reference_rows": int(len(ref_sub)),
        "current_rows": int(len(cur_sub)),
        "monitored_columns": len(cols),
        "drifted_columns_count": drifted_count,
        "drift_share_pct": round(100.0 * drift_share, 2),
        "html_report_path": str(cfg["paths"]["drift_report_path"]),
        "column_drifts": column_drifts,
    }
    update_metrics_summary("monitoring", drift_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Evidently drift report saved to %s | Drifted %d/%d columns (%.2f%%)",
        drift_html_path,
        drifted_count,
        len(cols),
        100.0 * drift_share,
    )
    return drift_metrics


if __name__ == "__main__":
    run_drift_report()
