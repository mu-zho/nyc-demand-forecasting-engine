"""Build DST-safe UTC hourly panel for Top-30 NYC zones with strict day-ahead (h=24h) features."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import holidays
import polars as pl

from src.data.validate import validate_hourly_panel
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")

WEATHER_FEATURES = [
    "temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "relative_humidity_2m",
    "is_raining",
    "is_snowing",
    "is_freezing",
]

CALENDAR_FEATURES = [
    "local_hour",
    "local_dow",
    "local_month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_holiday_eve",
    "is_airport_zone",
]

LAG_AND_TE_FEATURES = [
    "lag_24h",
    "lag_48h",
    "lag_72h",
    "lag_168h",
    "lag_336h",
    "rolling_mean_24h_s24",
    "rolling_std_24h_s24",
    "rolling_mean_168h_s24",
    "rolling_max_168h_s24",
    "rolling_mean_672h_s24",
    "same_hour_7d_mean_s24",
    "zone_hour_te_s24",
]

MODEL_FEATURES = ["zone_id"] + CALENDAR_FEATURES + WEATHER_FEATURES + LAG_AND_TE_FEATURES


def localize_ny_hourly_to_utc(agg_df: pl.DataFrame) -> pl.DataFrame:
    """Convert naive America/New_York hourly counts to canonical UTC without DST spikes/drops."""
    fall_back_naive = datetime(2024, 11, 3, 1, 0, 0)
    spring_forward_naive = datetime(2024, 3, 10, 2, 0, 0)

    clean = agg_df.filter(pl.col("local_hour_naive") != spring_forward_naive)
    ambig = clean.filter(pl.col("local_hour_naive") == fall_back_naive)
    normal = clean.filter(pl.col("local_hour_naive") != fall_back_naive)

    # Normal hours map 1-to-1 to UTC
    normal_utc = normal.with_columns(
        pl.col("local_hour_naive")
        .dt.replace_time_zone("America/New_York", ambiguous="earliest")
        .dt.convert_time_zone("UTC")
        .alias("hour_utc")
    ).select(["zone_id", "hour_utc", pl.col("trip_count").cast(pl.Int64)])

    # Ambiguous Fall-Back hour (2024-11-03 01:00 EDT/EST) splits volume across 05:00 & 06:00 UTC
    if len(ambig) > 0:
        edt_ts = datetime(2024, 11, 3, 5, 0, 0, tzinfo=UTC)
        est_ts = datetime(2024, 11, 3, 6, 0, 0, tzinfo=UTC)
        ambig_edt = ambig.with_columns(
            [
                pl.lit(edt_ts).cast(pl.Datetime("us", "UTC")).alias("hour_utc"),
                (pl.col("trip_count") // 2).cast(pl.Int64).alias("trip_count"),
            ]
        ).select(["zone_id", "hour_utc", "trip_count"])
        ambig_est = ambig.with_columns(
            [
                pl.lit(est_ts).cast(pl.Datetime("us", "UTC")).alias("hour_utc"),
                (pl.col("trip_count") - (pl.col("trip_count") // 2)).cast(pl.Int64).alias("trip_count"),
            ]
        ).select(["zone_id", "hour_utc", "trip_count"])
        combined = pl.concat([normal_utc, ambig_edt, ambig_est], how="vertical")
    else:
        combined = normal_utc

    return (
        combined.group_by(["zone_id", "hour_utc"])
        .agg(pl.col("trip_count").sum().cast(pl.Int64))
        .sort(["zone_id", "hour_utc"])
    )


def build_day_ahead_features(
    base_panel: pl.DataFrame,
    airport_zone_ids: list[int],
    train_end_local: str,
) -> pl.DataFrame:
    """Engineer strictly day-ahead (shift >= 24h) calendar, weather, lag, and TE features."""
    ny_holidays = holidays.country_holidays("US", subdiv="NY", years=[2024])
    holiday_dates = sorted(ny_holidays.keys())
    eve_dates = [d.fromordinal(d.toordinal() - 1) for d in holiday_dates]

    df = (
        base_panel.sort(["zone_id", "hour_utc"])
        .with_columns(
            pl.col("hour_utc").dt.convert_time_zone("America/New_York").alias("hour_local")
        )
        .with_columns(
            [
                pl.col("hour_local").dt.date().alias("local_date"),
                pl.col("hour_local").dt.hour().cast(pl.Int64).alias("local_hour"),
                (pl.col("hour_local").dt.weekday() - 1).cast(pl.Int64).alias("local_dow"),
                pl.col("hour_local").dt.month().cast(pl.Int64).alias("local_month"),
                pl.col("hour_local").dt.ordinal_day().cast(pl.Int64).alias("local_doy"),
            ]
        )
        .with_columns(
            [
                (pl.col("local_dow") >= 5).cast(pl.Int64).alias("is_weekend"),
                (2.0 * 3.141592653589793 * pl.col("local_hour") / 24.0).sin().alias("hour_sin"),
                (2.0 * 3.141592653589793 * pl.col("local_hour") / 24.0).cos().alias("hour_cos"),
                (2.0 * 3.141592653589793 * pl.col("local_dow") / 7.0).sin().alias("dow_sin"),
                (2.0 * 3.141592653589793 * pl.col("local_dow") / 7.0).cos().alias("dow_cos"),
                (2.0 * 3.141592653589793 * pl.col("local_doy") / 366.0).sin().alias("doy_sin"),
                (2.0 * 3.141592653589793 * pl.col("local_doy") / 366.0).cos().alias("doy_cos"),
                pl.col("local_date").is_in(holiday_dates).cast(pl.Int64).alias("is_holiday"),
                pl.col("local_date").is_in(eve_dates).cast(pl.Int64).alias("is_holiday_eve"),
                pl.col("zone_id").is_in(airport_zone_ids).cast(pl.Int64).alias("is_airport_zone"),
                (pl.col("rain") > 0.1).cast(pl.Int64).alias("is_raining"),
                (pl.col("snowfall") > 0.05).cast(pl.Int64).alias("is_snowing"),
                (pl.col("temperature_2m") <= 0.0).cast(pl.Int64).alias("is_freezing"),
            ]
        )
    )

    # Strictly shifted day-ahead (h >= 24h) lags and rolling summaries per zone
    df = df.with_columns(
        [
            pl.col("trip_count").shift(24).over("zone_id").cast(pl.Float64).alias("lag_24h"),
            pl.col("trip_count").shift(48).over("zone_id").cast(pl.Float64).alias("lag_48h"),
            pl.col("trip_count").shift(72).over("zone_id").cast(pl.Float64).alias("lag_72h"),
            pl.col("trip_count").shift(168).over("zone_id").cast(pl.Float64).alias("lag_168h"),
            pl.col("trip_count").shift(336).over("zone_id").cast(pl.Float64).alias("lag_336h"),
            pl.col("trip_count")
            .shift(24)
            .rolling_mean(window_size=24, min_samples=1)
            .over("zone_id")
            .cast(pl.Float64)
            .alias("rolling_mean_24h_s24"),
            pl.col("trip_count")
            .shift(24)
            .rolling_std(window_size=24, min_samples=2)
            .over("zone_id")
            .fill_null(0.0)
            .cast(pl.Float64)
            .alias("rolling_std_24h_s24"),
            pl.col("trip_count")
            .shift(24)
            .rolling_mean(window_size=168, min_samples=24)
            .over("zone_id")
            .cast(pl.Float64)
            .alias("rolling_mean_168h_s24"),
            pl.col("trip_count")
            .shift(24)
            .rolling_max(window_size=168, min_samples=24)
            .over("zone_id")
            .cast(pl.Float64)
            .alias("rolling_max_168h_s24"),
            pl.col("trip_count")
            .shift(24)
            .rolling_mean(window_size=672, min_samples=24)
            .over("zone_id")
            .cast(pl.Float64)
            .alias("rolling_mean_672h_s24"),
            pl.mean_horizontal(
                [pl.col("trip_count").shift(24 * d).over("zone_id") for d in range(1, 8)]
            )
            .cast(pl.Float64)
            .alias("same_hour_7d_mean_s24"),
        ]
    )

    # Strictly past-only expanding target encoding by (zone_id, local_hour, is_weekend, local_date)
    # Using daily aggregation shifted by 1 local_date guarantees >= 24h separation even across DST.
    train_end_date = datetime.strptime(train_end_local, "%Y-%m-%d").date()
    global_train_mean = float(
        df.filter(pl.col("local_date") < train_end_date)["trip_count"].mean() or 0.0
    )
    smoothing_m = 10.0

    daily_group = (
        df.group_by(["zone_id", "local_hour", "is_weekend", "local_date"])
        .agg(
            [
                pl.col("trip_count").sum().cast(pl.Float64).alias("day_sum"),
                pl.len().cast(pl.Float64).alias("day_cnt"),
            ]
        )
        .sort(["zone_id", "local_hour", "is_weekend", "local_date"])
        .with_columns(
            [
                pl.col("day_sum")
                .cum_sum()
                .shift(1)
                .over(["zone_id", "local_hour", "is_weekend"])
                .fill_null(0.0)
                .alias("past_sum"),
                pl.col("day_cnt")
                .cum_sum()
                .shift(1)
                .over(["zone_id", "local_hour", "is_weekend"])
                .fill_null(0.0)
                .alias("past_cnt"),
            ]
        )
        .with_columns(
            (
                (pl.col("past_sum") + smoothing_m * global_train_mean)
                / (pl.col("past_cnt") + smoothing_m)
            ).alias("zone_hour_te_s24")
        )
        .select(["zone_id", "local_hour", "is_weekend", "local_date", "zone_hour_te_s24"])
    )

    df = df.join(
        daily_group,
        on=["zone_id", "local_hour", "is_weekend", "local_date"],
        how="left",
    )
    return df


def run_build_panel(config_path: str | Path | None = None) -> dict[str, Any]:
    """Aggregate 41M+ TLC trips via DuckDB streaming and build the 263,520-row hourly panel."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    glob_path = (raw_dir / "yellow_tripdata_2024-*.parquet").as_posix()
    min_dur = float(cfg["panel"]["min_duration_minutes"])
    max_dur = float(cfg["panel"]["max_duration_minutes"])
    min_loc = int(cfg["panel"]["min_location_id"])
    max_loc = int(cfg["panel"]["max_location_id"])
    top_n = int(cfg["panel"]["top_n_zones"])

    con = duckdb.connect()
    agg_arrow = con.sql(
        f"""
        SELECT
            CAST(PULocationID AS BIGINT) AS zone_id,
            date_trunc('hour', tpep_pickup_datetime) AS local_hour_naive,
            COUNT(*) AS trip_count
        FROM read_parquet('{glob_path}', union_by_name=true)
        WHERE tpep_pickup_datetime >= TIMESTAMP '2024-01-01 00:00:00'
          AND tpep_pickup_datetime < TIMESTAMP '2025-01-01 00:00:00'
          AND (epoch(tpep_dropoff_datetime) - epoch(tpep_pickup_datetime)) / 60.0 BETWEEN {min_dur} AND {max_dur}
          AND PULocationID BETWEEN {min_loc} AND {max_loc}
          AND NOT (tpep_pickup_datetime >= TIMESTAMP '2024-03-10 02:00:00'
                   AND tpep_pickup_datetime < TIMESTAMP '2024-03-10 03:00:00')
        GROUP BY 1, 2
        """
    ).to_arrow_table()
    con.close()

    agg_df = pl.from_arrow(agg_arrow).with_columns(
        [
            pl.col("zone_id").cast(pl.Int64),
            pl.col("local_hour_naive").cast(pl.Datetime("us")),
            pl.col("trip_count").cast(pl.Int64),
        ]
    )

    utc_demand = localize_ny_hourly_to_utc(agg_df)

    # Strict Train-only Top-N zone selection (< train_end_local in America/New_York)
    train_end_dt = datetime.strptime(cfg["temporal_splits"]["train_end_local"], "%Y-%m-%d").replace(
        tzinfo=NY_TZ
    )
    train_end_utc = train_end_dt.astimezone(UTC)

    train_vol_by_zone = (
        utc_demand.filter(pl.col("hour_utc") < train_end_utc)
        .group_by("zone_id")
        .agg(pl.col("trip_count").sum().alias("train_trip_count"))
        .sort("train_trip_count", descending=True)
    )
    total_train_trips = int(train_vol_by_zone["train_trip_count"].sum())
    top_zones_df = train_vol_by_zone.head(top_n)
    top_train_trips = int(top_zones_df["train_trip_count"].sum())

    lookup = pl.read_csv(raw_dir / "taxi_zone_lookup.csv").select(
        [
            pl.col("LocationID").cast(pl.Int64).alias("zone_id"),
            pl.col("Borough").alias("borough"),
            pl.col("Zone").alias("zone_name"),
            pl.col("service_zone"),
        ]
    )
    top_zones_meta = top_zones_df.join(lookup, on="zone_id", how="left").with_columns(
        (pl.col("train_trip_count") / max(total_train_trips, 1) * 100.0).round(2).alias("train_share_pct")
    )
    top_zones_meta.write_parquet(app_data_dir / "top30_zones.parquet", compression="zstd")

    # Complete monotonic UTC hourly grid for 2024 leap year (8,784 hours)
    start_utc = datetime(2024, 1, 1, 5, 0, 0, tzinfo=UTC)
    end_utc = datetime(2025, 1, 1, 4, 0, 0, tzinfo=UTC)
    hour_grid = pl.DataFrame(
        {
            "hour_utc": pl.datetime_range(start_utc, end_utc, interval="1h", eager=True).cast(
                pl.Datetime("us", "UTC")
            )
        }
    )
    zone_grid = top_zones_df.select("zone_id")
    full_grid = zone_grid.join(hour_grid, how="cross")

    weather_df = pl.read_parquet(raw_dir / "nyc_weather_2024.parquet").with_columns(
        pl.col("hour_utc").cast(pl.Datetime("us", "UTC"))
    )

    base_panel = (
        full_grid.join(utc_demand, on=["zone_id", "hour_utc"], how="left")
        .with_columns(pl.col("trip_count").fill_null(0).cast(pl.Int64))
        .join(weather_df, on="hour_utc", how="left")
    )

    panel_df = build_day_ahead_features(
        base_panel,
        airport_zone_ids=[int(z) for z in cfg["panel"]["airport_zone_ids"]],
        train_end_local=cfg["temporal_splits"]["train_end_local"],
    )
    panel_df = panel_df.join(
        lookup.select(["zone_id", "borough", "zone_name"]), on="zone_id", how="left"
    )

    validated_panel = validate_hourly_panel(panel_df, expected_zones=top_n, expected_hours=len(hour_grid))
    out_path = proc_dir / "hourly_panel.parquet"
    validated_panel.write_parquet(out_path, compression="zstd")

    panel_summary = {
        "top_n_zones": top_n,
        "utc_hours": int(len(hour_grid)),
        "panel_rows": int(len(validated_panel)),
        "top30_train_volume_share_pct": round(100.0 * top_train_trips / max(total_train_trips, 1), 2),
        "total_panel_trips": int(validated_panel["trip_count"].sum()),
        "zero_demand_hours_pct": round(100.0 * float((validated_panel["trip_count"] == 0).mean()), 2),
        "horizon_hours": int(cfg["panel"]["horizon_hours"]),
        "feature_count": len(MODEL_FEATURES),
    }
    update_metrics_summary("panel", panel_summary, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Built validated panel (%d rows, %.2f%% of Train city volume) -> %s",
        len(validated_panel),
        panel_summary["top30_train_volume_share_pct"],
        out_path,
    )
    return panel_summary


if __name__ == "__main__":
    run_build_panel()
