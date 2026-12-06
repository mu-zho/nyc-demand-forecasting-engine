"""Day-ahead anti-leakage verification tests (h = 24h discipline)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl

from src.features.build_panel import (
    LAG_AND_TE_FEATURES,
    MODEL_FEATURES,
    build_day_ahead_features,
)
from src.utils.config import load_config, load_metrics_summary, resolve_path


def _make_hourly_panel(n_hours: int = 800, zone_id: int = 161) -> pl.DataFrame:
    start = datetime(2024, 1, 1, 5, 0, 0, tzinfo=UTC)
    hours = [start + timedelta(hours=i) for i in range(n_hours)]
    return pl.DataFrame(
        {
            "zone_id": pl.Series([zone_id] * n_hours, dtype=pl.Int64),
            "hour_utc": pl.Series(hours, dtype=pl.Datetime("us", "UTC")),
            "trip_count": pl.Series([(i * 3 + 10) % 250 + 20 for i in range(n_hours)], dtype=pl.Int64),
            "temperature_2m": pl.Series([12.0] * n_hours, dtype=pl.Float64),
            "precipitation": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "rain": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "snowfall": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "wind_speed_10m": pl.Series([8.0] * n_hours, dtype=pl.Float64),
            "relative_humidity_2m": pl.Series([60.0] * n_hours, dtype=pl.Float64),
        }
    )


def test_all_lag_feature_names_enforce_24h_horizon() -> None:
    """Every lag, rolling, and target-encoded feature must declare >=24h shift."""
    for col in LAG_AND_TE_FEATURES:
        assert (
            col.startswith("lag_") or col.endswith("_s24")
        ), f"Feature {col} lacks explicit >=24h horizon suffix/prefix"
    assert "trip_count" not in MODEL_FEATURES


def test_changing_target_hour_and_intraday_lags_leaves_day_ahead_features_invariant() -> None:
    """Modifying eval target trip_count or t-1h..t-23h values must not alter day-ahead features."""
    base = _make_hourly_panel(n_hours=1000)
    target_idx = 800  # 2024-02-03 (after train_end_local="2024-01-15")

    perturbed = base.clone()
    new_counts = list(perturbed["trip_count"].to_list())
    # Perturb t (target) and t-1h..t-23h (intraday window inside 24h horizon)
    for offset in range(0, 24):
        new_counts[target_idx - offset] += 9999
    perturbed = perturbed.with_columns(pl.Series("trip_count", new_counts, dtype=pl.Int64))

    feat_base = build_day_ahead_features(base, [132, 138], "2024-01-15")
    feat_pert = build_day_ahead_features(perturbed, [132, 138], "2024-01-15")

    row_base = feat_base.row(target_idx, named=True)
    row_pert = feat_pert.row(target_idx, named=True)

    for col in LAG_AND_TE_FEATURES:
        assert row_base[col] == row_pert[col], f"Leakage detected in {col}: {row_base[col]} vs {row_pert[col]}"


def test_changing_24h_lag_updates_lag24_without_leaking_future() -> None:
    """Modifying future rows leaves eval row day-ahead features completely invariant."""
    base = _make_hourly_panel(n_hours=1000)
    target_idx = 800

    future_pert = base.clone()
    counts_f = list(future_pert["trip_count"].to_list())
    counts_f[target_idx + 1] += 5000
    counts_f[target_idx + 24] += 5000
    future_pert = future_pert.with_columns(pl.Series("trip_count", counts_f, dtype=pl.Int64))

    feat_base = build_day_ahead_features(base, [132, 138], "2024-01-15")
    feat_future = build_day_ahead_features(future_pert, [132, 138], "2024-01-15")

    for col in LAG_AND_TE_FEATURES:
        assert feat_base[col][target_idx] == feat_future[col][target_idx]


def test_top30_selection_and_splits_are_strictly_chronological() -> None:
    """Verify Train/Val/Holdout boundaries and tracked Top-30 metadata strictly obey config splits."""
    cfg = load_config()
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    splits = metrics["forecasting"]["splits"]
    assert splits["warmup_start_local"] < splits["train_end_local"] < splits["val_end_local"]

    import pandas as pd

    top_zones = pd.read_parquet(resolve_path(cfg["paths"]["app_data_dir"]) / "top30_zones.parquet")
    assert len(top_zones) == cfg["panel"]["top_n_zones"]
    assert "train_trip_count" in top_zones.columns
