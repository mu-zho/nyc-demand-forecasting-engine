"""Streaming DuckDB raw audit and Pandera schema validation for the NYC hourly panel."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandera.polars as pa
import polars as pl

from src.utils.config import load_config, resolve_path, update_metrics_summary, write_json_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_panel_pandera_schema() -> pa.DataFrameSchema:
    """Return the Pandera Polars schema contract for the validated hourly demand panel."""
    return pa.DataFrameSchema(
        {
            "zone_id": pa.Column(pl.Int64, checks=pa.Check.in_range(1, 263), nullable=False),
            "hour_utc": pa.Column(pl.Datetime("us", "UTC"), nullable=False),
            "trip_count": pa.Column(pl.Int64, checks=pa.Check.ge(0), nullable=False),
            "temperature_2m": pa.Column(pl.Float64, nullable=False),
            "precipitation": pa.Column(pl.Float64, checks=pa.Check.ge(0.0), nullable=False),
            "rain": pa.Column(pl.Float64, checks=pa.Check.ge(0.0), nullable=False),
            "snowfall": pa.Column(pl.Float64, checks=pa.Check.ge(0.0), nullable=False),
            "wind_speed_10m": pa.Column(pl.Float64, checks=pa.Check.ge(0.0), nullable=False),
            "relative_humidity_2m": pa.Column(
                pl.Float64, checks=pa.Check.in_range(0.0, 100.0), nullable=False
            ),
            "local_hour": pa.Column(pl.Int64, checks=pa.Check.in_range(0, 23), nullable=False),
            "is_weekend": pa.Column(pl.Int64, checks=pa.Check.isin([0, 1]), nullable=False),
            "is_holiday": pa.Column(pl.Int64, checks=pa.Check.isin([0, 1]), nullable=False),
            "is_airport_zone": pa.Column(pl.Int64, checks=pa.Check.isin([0, 1]), nullable=False),
        },
        strict=False,
        coerce=False,
    )


def audit_raw_tlc_parquets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stream-audit all 12 raw 2024 Yellow Taxi Parquet files via DuckDB."""
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    glob_path = (raw_dir / "yellow_tripdata_2024-*.parquet").as_posix()
    min_dur = float(cfg["panel"]["min_duration_minutes"])
    max_dur = float(cfg["panel"]["max_duration_minutes"])
    min_loc = int(cfg["panel"]["min_location_id"])
    max_loc = int(cfg["panel"]["max_location_id"])

    con = duckdb.connect()
    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS raw_total_rows,
            SUM(CASE WHEN tpep_pickup_datetime < TIMESTAMP '2024-01-01 00:00:00'
                      OR tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
                     THEN 1 ELSE 0 END) AS out_of_2024_rows,
            SUM(CASE WHEN (epoch(tpep_dropoff_datetime) - epoch(tpep_pickup_datetime)) / 60.0 < {min_dur}
                      OR (epoch(tpep_dropoff_datetime) - epoch(tpep_pickup_datetime)) / 60.0 > {max_dur}
                     THEN 1 ELSE 0 END) AS invalid_duration_rows,
            SUM(CASE WHEN PULocationID IS NULL
                      OR PULocationID < {min_loc}
                      OR PULocationID > {max_loc}
                     THEN 1 ELSE 0 END) AS invalid_location_rows,
            SUM(CASE WHEN tpep_pickup_datetime >= TIMESTAMP '2024-03-10 02:00:00'
                      AND tpep_pickup_datetime < TIMESTAMP '2024-03-10 03:00:00'
                     THEN 1 ELSE 0 END) AS dst_spring_forward_nonexistent_rows,
            SUM(CASE WHEN tpep_pickup_datetime >= TIMESTAMP '2024-11-03 01:00:00'
                      AND tpep_pickup_datetime < TIMESTAMP '2024-11-03 02:00:00'
                     THEN 1 ELSE 0 END) AS dst_fall_back_ambiguous_rows,
            SUM(CASE WHEN tpep_pickup_datetime >= TIMESTAMP '2024-01-01 00:00:00'
                      AND tpep_pickup_datetime < TIMESTAMP '2025-01-01 00:00:00'
                      AND (epoch(tpep_dropoff_datetime) - epoch(tpep_pickup_datetime)) / 60.0 BETWEEN {min_dur} AND {max_dur}
                      AND PULocationID BETWEEN {min_loc} AND {max_loc}
                      AND NOT (tpep_pickup_datetime >= TIMESTAMP '2024-03-10 02:00:00'
                               AND tpep_pickup_datetime < TIMESTAMP '2024-03-10 03:00:00')
                     THEN 1 ELSE 0 END) AS valid_2024_rows
        FROM read_parquet('{glob_path}', union_by_name=true)
        """
    ).fetchone()
    con.close()

    audit = {
        "raw_total_rows": int(row[0]),
        "out_of_2024_rows": int(row[1]),
        "invalid_duration_rows": int(row[2]),
        "invalid_location_rows": int(row[3]),
        "dst_spring_forward_nonexistent_rows": int(row[4]),
        "dst_fall_back_ambiguous_rows": int(row[5]),
        "valid_2024_rows": int(row[6]),
        "dst_handling": {
            "spring_forward_2024_03_10_02h": "dropped nonexistent local wall-clock rows",
            "fall_back_2024_11_03_01h": "split 50/50 across 05:00 UTC (EDT) and 06:00 UTC (EST)",
            "canonical_index": "8,784 monotonic UTC hours (2024 leap year)",
        },
    }
    logger.info(
        "Raw TLC audit: %s total rows -> %s valid 2024 rows (Spring DST anomalies=%d, Fall DST ambiguous=%d)",
        f"{audit['raw_total_rows']:,}",
        f"{audit['valid_2024_rows']:,}",
        audit["dst_spring_forward_nonexistent_rows"],
        audit["dst_fall_back_ambiguous_rows"],
    )
    return audit


def validate_hourly_panel(
    panel_df: pl.DataFrame,
    expected_zones: int = 30,
    expected_hours: int = 8784,
) -> pl.DataFrame:
    """Validate hourly panel completeness, uniqueness, finiteness, and Pandera contract."""
    schema = build_panel_pandera_schema()
    validated = schema.validate(panel_df)

    expected_rows = expected_zones * expected_hours
    if len(validated) != expected_rows:
        raise ValueError(f"Expected {expected_rows} panel rows, found {len(validated)}")

    dup_count = int(validated.select(pl.struct(["zone_id", "hour_utc"]).is_duplicated().sum()).item())
    if dup_count != 0:
        raise ValueError(f"Found {dup_count} duplicate (zone_id, hour_utc) keys")

    per_zone = validated.group_by("zone_id").len()
    if int(per_zone["len"].min()) != expected_hours or int(per_zone["len"].max()) != expected_hours:
        raise ValueError("Not every zone has the exact expected UTC hour grid")

    weather_cols = [
        "temperature_2m",
        "precipitation",
        "rain",
        "snowfall",
        "wind_speed_10m",
        "relative_humidity_2m",
    ]
    for c in weather_cols:
        arr = validated[c].to_numpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in weather column {c}")

    return validated


def run_validation(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run raw TLC DuckDB audit and validate processed panel if already built."""
    cfg = load_config(config_path)
    raw_audit = audit_raw_tlc_parquets(cfg)

    panel_path = resolve_path(cfg["paths"]["processed_dir"]) / "hourly_panel.parquet"
    panel_audit: dict[str, Any] = {"pandera_panel_passed": False, "panel_rows": 0}
    if panel_path.exists():
        panel_df = pl.read_parquet(panel_path)
        validate_hourly_panel(
            panel_df,
            expected_zones=int(cfg["panel"]["top_n_zones"]),
            expected_hours=8784,
        )
        panel_audit = {
            "pandera_panel_passed": True,
            "panel_rows": int(len(panel_df)),
            "zero_demand_hours_pct": round(
                100.0 * float((panel_df["trip_count"] == 0).mean()), 2
            ),
            "unique_zones": int(panel_df["zone_id"].n_unique()),
            "unique_utc_hours": int(panel_df["hour_utc"].n_unique()),
        }

    full_audit = {**raw_audit, "panel_validation": panel_audit}
    write_json_atomic(resolve_path(cfg["paths"]["data_quality_audit_path"]), full_audit)
    update_metrics_summary("data_quality", full_audit, cfg["paths"]["metrics_summary_path"])
    return full_audit


if __name__ == "__main__":
    run_validation()
