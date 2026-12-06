"""DST normalization and Pandera schema contract tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandera.errors
import polars as pl
import pytest

from src.data.validate import validate_hourly_panel
from src.features.build_panel import localize_ny_hourly_to_utc
from src.utils.config import load_json_file, resolve_path


def test_dst_spring_forward_drops_nonexistent_hour_cleanly() -> None:
    """Nonexistent 2024-03-10 02:00 wall-clock rows are excluded without raising tz ambiguity."""
    df = pl.DataFrame(
        {
            "zone_id": pl.Series([161, 161, 161], dtype=pl.Int64),
            "local_hour_naive": pl.Series(
                [
                    datetime(2024, 3, 10, 1, 0, 0),
                    datetime(2024, 3, 10, 2, 0, 0),  # Nonexistent Spring Forward hour
                    datetime(2024, 3, 10, 3, 0, 0),
                ],
                dtype=pl.Datetime("us"),
            ),
            "trip_count": pl.Series([100, 99, 120], dtype=pl.Int64),
        }
    )
    out = localize_ny_hourly_to_utc(df)
    assert out["trip_count"].sum() == 220
    assert len(out) == 2
    assert out["hour_utc"].to_list() == [
        datetime(2024, 3, 10, 6, 0, 0, tzinfo=UTC),  # 01:00 EST -> 06:00 UTC
        datetime(2024, 3, 10, 7, 0, 0, tzinfo=UTC),  # 03:00 EDT -> 07:00 UTC
    ]


def test_dst_fall_back_splits_volume_without_duplication() -> None:
    """Ambiguous 2024-11-03 01:00 volume splits across 05:00 UTC and 06:00 UTC conserving sum."""
    df = pl.DataFrame(
        {
            "zone_id": pl.Series([161], dtype=pl.Int64),
            "local_hour_naive": pl.Series([datetime(2024, 11, 3, 1, 0, 0)], dtype=pl.Datetime("us")),
            "trip_count": pl.Series([101], dtype=pl.Int64),
        }
    )
    out = localize_ny_hourly_to_utc(df).sort("hour_utc")
    assert len(out) == 2
    assert out["hour_utc"].to_list() == [
        datetime(2024, 11, 3, 5, 0, 0, tzinfo=UTC),
        datetime(2024, 11, 3, 6, 0, 0, tzinfo=UTC),
    ]
    assert out["trip_count"].to_list() == [50, 51]
    assert int(out["trip_count"].sum()) == 101


def test_pandera_validates_clean_panel_and_rejects_negative_demand() -> None:
    """Valid hourly grid passes Pandera while negative trip_count raises SchemaError."""
    n_hours = 4
    start = datetime(2024, 1, 1, 5, 0, 0, tzinfo=UTC)
    hours = [start + timedelta(hours=i) for i in range(n_hours)]
    clean = pl.DataFrame(
        {
            "zone_id": pl.Series([161] * n_hours, dtype=pl.Int64),
            "hour_utc": pl.Series(hours, dtype=pl.Datetime("us", "UTC")),
            "trip_count": pl.Series([10, 0, 25, 40], dtype=pl.Int64),
            "temperature_2m": pl.Series([5.0] * n_hours, dtype=pl.Float64),
            "precipitation": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "rain": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "snowfall": pl.Series([0.0] * n_hours, dtype=pl.Float64),
            "wind_speed_10m": pl.Series([10.0] * n_hours, dtype=pl.Float64),
            "relative_humidity_2m": pl.Series([65.0] * n_hours, dtype=pl.Float64),
            "local_hour": pl.Series([0, 1, 2, 3], dtype=pl.Int64),
            "is_weekend": pl.Series([0] * n_hours, dtype=pl.Int64),
            "is_holiday": pl.Series([1] * n_hours, dtype=pl.Int64),
            "is_airport_zone": pl.Series([0] * n_hours, dtype=pl.Int64),
        }
    )
    validated = validate_hourly_panel(clean, expected_zones=1, expected_hours=n_hours)
    assert len(validated) == n_hours

    broken = clean.with_columns(pl.Series("trip_count", [10, -1, 25, 40], dtype=pl.Int64))
    with pytest.raises(pandera.errors.SchemaError):
        validate_hourly_panel(broken, expected_zones=1, expected_hours=n_hours)


def test_audit_json_records_canonical_2024_panel_contract() -> None:
    """Verified pipeline audit JSON confirms 8,784 UTC hours, 30 zones, and Pandera pass."""
    audit = load_json_file(resolve_path("reports/data_quality_audit.json"))
    assert audit["valid_2024_rows"] > 40_000_000
    assert audit["dst_fall_back_ambiguous_rows"] > 0
    pv = audit["panel_validation"]
    assert pv["pandera_panel_passed"] is True
    assert pv["unique_zones"] == 30
    assert pv["unique_utc_hours"] == 8784
    assert pv["panel_rows"] == 263520
