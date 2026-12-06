"""Download 2024 NYC TLC Yellow Taxi Parquet files, zone lookup, and Open-Meteo weather."""

from __future__ import annotations

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> tuple[Path, bool, int]:
    """Stream-download a remote file to disk unless already present and non-empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest, False, dest.stat().st_size

    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
    tmp.replace(dest)
    return dest, True, dest.stat().st_size


def download_open_meteo_weather(cfg: dict[str, Any], out_path: Path) -> pl.DataFrame:
    """Fetch hourly 2024 NYC weather in UTC from Open-Meteo Archive API."""
    if out_path.exists() and out_path.stat().st_size > 0:
        logger.info("Weather file already exists: %s", out_path)
        return pl.read_parquet(out_path)

    loc = cfg["data_sources"]["weather_location"]
    params = {
        "latitude": loc["latitude"],
        "longitude": loc["longitude"],
        "start_date": loc["start_date"],
        "end_date": loc["end_date"],
        "hourly": ",".join(loc["hourly_variables"]),
        "timezone": "UTC",
    }
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(cfg["data_sources"]["open_meteo_url"], params=params)
        resp.raise_for_status()
        payload = resp.json()

    hourly = payload["hourly"]
    df = pl.DataFrame(
        {
            "time_str": hourly["time"],
            **{var: hourly[var] for var in loc["hourly_variables"]},
        }
    ).with_columns(
        pl.col("time_str")
        .str.strptime(pl.Datetime("us"), format="%Y-%m-%dT%H:%M")
        .dt.replace_time_zone("UTC")
        .alias("hour_utc")
    ).drop("time_str")

    # Cast numeric weather columns cleanly to Float64
    df = df.with_columns([pl.col(v).cast(pl.Float64) for v in loc["hourly_variables"]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")
    logger.info("Saved Open-Meteo weather (%d hours) to %s", len(df), out_path)
    return df


def run_ingestion(config_path: str | Path | None = None) -> dict[str, Any]:
    """Download all raw NYC TLC 2024 files, zone lookup, and hourly weather."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zone lookup CSV
    zone_dest = raw_dir / "taxi_zone_lookup.csv"
    _, zone_dl, zone_bytes = _download_file(cfg["data_sources"]["zone_lookup_url"], zone_dest)
    shutil.copy2(zone_dest, app_data_dir / "taxi_zone_lookup.csv")
    zone_df = pl.read_csv(zone_dest)

    # 2. 12 monthly TLC Yellow Taxi 2024 Parquet files
    months: list[str] = cfg["data_sources"]["months"]
    tlc_base: str = cfg["data_sources"]["tlc_base_url"]
    tasks = [(m, tlc_base.format(month=m), raw_dir / f"yellow_tripdata_{m}.parquet") for m in months]

    file_stats: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {pool.submit(_download_file, url, path, 240.0): (m, path) for m, url, path in tasks}
        for fut in as_completed(fut_map):
            m, path = fut_map[fut]
            dest, downloaded, size_bytes = fut.result()
            file_stats[m] = {
                "file": dest.name,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "downloaded": downloaded,
            }
            logger.info("%s: %.2f MB (%s)", dest.name, size_bytes / (1024 * 1024), "fetched" if downloaded else "cached")

    # 3. Open-Meteo hourly weather
    weather_path = raw_dir / "nyc_weather_2024.parquet"
    weather_df = download_open_meteo_weather(cfg, weather_path)

    total_tlc_mb = round(sum(v["size_mb"] for v in file_stats.values()), 2)
    summary: dict[str, Any] = {
        "tlc_months": len(months),
        "total_tlc_parquet_mb": total_tlc_mb,
        "monthly_files": dict(sorted(file_stats.items())),
        "zone_lookup_rows": int(len(zone_df)),
        "weather_hours_fetched": int(len(weather_df)),
        "weather_source": "Open-Meteo Archive API (40.7128, -74.0060, UTC)",
    }
    update_metrics_summary("ingestion", summary, cfg["paths"]["metrics_summary_path"])
    logger.info("Ingestion complete: %d TLC files (%.2f MB), %d weather hours.", len(months), total_tlc_mb, len(weather_df))
    return summary


if __name__ == "__main__":
    run_ingestion()
