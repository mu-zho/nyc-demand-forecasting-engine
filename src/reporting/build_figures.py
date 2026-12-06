"""Generate static analytical PNG charts for the case study deck and documentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config, load_metrics_summary, resolve_path

matplotlib.use("Agg")

# GitHub Light palette
TEXT_DARK = "#1f2328"
TEXT_MUTED = "#57606a"
BORDER_SUBTLE = "#d0d7de"
ACCENT_BLUE = "#0969da"
ACCENT_BLUE_LIGHT = "#54aeff"
SUCCESS_GREEN = "#1a7f37"
ALERT_RED = "#cf222e"
NEUTRAL_SLATE = "#6e7781"
IDLE_GRAY = "#8c959f"


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_SUBTLE)
    ax.spines["bottom"].set_color(BORDER_SUBTLE)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=BORDER_SUBTLE, alpha=0.7)
    ax.set_axisbelow(True)


def _build_forecast_fan_chart(holdout: pd.DataFrame, out_path: Path) -> None:
    # Select the highest-volume Manhattan/city zone (prefer Midtown Center 161 if present)
    zone_vols = holdout.groupby(["zone_id", "zone_name"], as_index=False)["trip_count"].sum()
    if 161 in set(zone_vols["zone_id"]):
        target_id = 161
    else:
        target_id = int(zone_vols.sort_values("trip_count", ascending=False).iloc[0]["zone_id"])

    zdf = holdout[holdout["zone_id"] == target_id].sort_values("hour_utc").copy()
    zone_label = str(zdf["zone_name"].iloc[0])

    # Slice a representative 7-day non-holiday November work+weekend window (Nov 11 - Nov 17, 2024)
    zdf["local_ts"] = pd.to_datetime(zdf["hour_utc"]).dt.tz_convert("America/New_York").dt.tz_localize(None)
    window = zdf[(zdf["local_ts"] >= "2024-11-11") & (zdf["local_ts"] < "2024-11-18")].copy()
    if len(window) < 48:
        window = zdf.iloc[:168].copy()

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220, facecolor="#ffffff")
    _apply_clean_style(ax)

    x = window["local_ts"]
    ax.fill_between(
        x,
        window["pred_p10"],
        window["pred_p90"],
        color=ACCENT_BLUE_LIGHT,
        alpha=0.22,
        label="Calibrated 80% band (P10–P90)",
    )
    ax.plot(x, window["pred_p_opt"], color=SUCCESS_GREEN, linewidth=1.6, linestyle="--", label="Newsvendor target (P75)")
    ax.plot(x, window["pred_p50"], color=ACCENT_BLUE, linewidth=1.8, label="Median forecast (P50)")
    ax.plot(x, window["trip_count"], color=TEXT_DARK, linewidth=1.3, alpha=0.9, label="Actual hourly trips")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.set_ylabel("Hourly pickups (trips/hr)", fontsize=10.5, color=TEXT_DARK, fontweight="bold")
    ax.set_xlabel(f"Zone {target_id}: {zone_label} - Holdout week (Nov 11-17, 2024 EST)", fontsize=10, color=TEXT_MUTED)
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor=BORDER_SUBTLE, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def _build_shap_chart(metrics: dict[str, Any], out_path: Path) -> None:
    shap_items = list(metrics["forecasting"]["top_10_shap_features"])[::-1]
    labels = [item["label"] for item in shap_items]
    values = [float(item["mean_abs_shap"]) for item in shap_items]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220, facecolor="#ffffff")
    _apply_clean_style(ax)
    ax.grid(axis="x", linestyle="--", linewidth=0.7, color=BORDER_SUBTLE, alpha=0.7)
    ax.grid(axis="y", visible=False)

    colors = [ACCENT_BLUE if i >= len(values) - 4 else IDLE_GRAY for i in range(len(values))]
    bars = ax.barh(labels, values, color=colors, height=0.62, edgecolor="none")

    max_val = max(values) if values else 1.0
    ax.set_xlim(0, max_val * 1.18)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            ha="left",
            fontsize=9.2,
            color=TEXT_DARK,
            fontweight="bold",
        )

    ax.set_xlabel("Mean |SHAP| impact on P50 (trips/hr)", fontsize=10, color=TEXT_DARK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def _build_cost_chart(metrics: dict[str, Any], out_path: Path) -> None:
    policies = metrics["optimization"]["holdout_policies"]
    order = [
        ("seasonal_naive", "Seasonal Naive\n(t - 168h)"),
        ("point_p50", "Point Forecast\n(LightGBM P50)"),
        ("newsvendor_p_opt", "Newsvendor Optimizer\n(Calibrated P75)"),
    ]
    labels = [lbl for _, lbl in order]
    underage_m = [policies[k]["underage_cost_total_usd"] / 1e6 for k, _ in order]
    overage_m = [policies[k]["overage_cost_total_usd"] / 1e6 for k, _ in order]
    totals_m = [policies[k]["total_cost_usd"] / 1e6 for k, _ in order]
    unmet_rates = [policies[k]["unmet_demand_rate_pct"] for k, _ in order]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220, facecolor="#ffffff")
    _apply_clean_style(ax)

    x = np.arange(len(labels))
    width = 0.50
    ax.bar(x, underage_m, width=width, color=ALERT_RED, alpha=0.88, label="Underage shortfall cost ($18/unmet trip)")
    ax.bar(x, overage_m, width=width, bottom=underage_m, color=IDLE_GRAY, alpha=0.85, label="Overage idle cost ($6/idle unit)")

    max_tot = max(totals_m)
    ax.set_ylim(0, max_tot * 1.24)
    for i, (tot, unmet) in enumerate(zip(totals_m, unmet_rates, strict=True)):
        color = SUCCESS_GREEN if i == 2 else TEXT_DARK
        ax.text(
            i,
            tot + max_tot * 0.025,
            f"${tot:.2f}M\n({unmet:.2f}% unmet)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color=TEXT_DARK, fontweight="bold")
    ax.set_ylabel("Total Holdout Operating Cost ($ Millions)", fontsize=10.5, color=TEXT_DARK, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor=BORDER_SUBTLE, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def _build_drift_chart(metrics: dict[str, Any], out_path: Path) -> None:
    drifts = list(metrics["monitoring"]["column_drifts"])[:10][::-1]
    cols = [d["column"] for d in drifts]
    stats = [float(d["stat_value"]) for d in drifts]
    flagged = [bool(d["drifted"]) for d in drifts]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220, facecolor="#ffffff")
    _apply_clean_style(ax)
    ax.grid(axis="x", linestyle="--", linewidth=0.7, color=BORDER_SUBTLE, alpha=0.7)
    ax.grid(axis="y", visible=False)

    colors = [ALERT_RED if f else IDLE_GRAY for f in flagged]
    bars = ax.barh(cols, stats, color=colors, height=0.62)
    ax.axvline(0.10, color=TEXT_DARK, linestyle="--", linewidth=1.2, label="Drift alert threshold (0.10)")

    max_stat = max(stats) if stats else 1.0
    ax.set_xlim(0, max_stat * 1.18)
    for bar, val in zip(bars, stats, strict=True):
        ax.text(
            val + max_stat * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9.2,
            color=TEXT_DARK,
            fontweight="bold",
        )

    ax.set_xlabel("Drift distance (Train vs Nov-Dec Holdout)", fontsize=10, color=TEXT_DARK, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=BORDER_SUBTLE, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)


def build_all_figures(config_path: str | Path | None = None) -> list[Path]:
    """Build all four analytical PNG charts in reports/figures/."""
    cfg = load_config(config_path)
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    app_data_dir = resolve_path(cfg["paths"]["app_data_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    holdout = pd.read_parquet(app_data_dir / "holdout_predictions.parquet")

    outputs = [
        figures_dir / "forecast_vs_actual_zones.png",
        figures_dir / "shap_demand_drivers.png",
        figures_dir / "newsvendor_cost_comparison.png",
        figures_dir / "temporal_drift_summary.png",
    ]
    _build_forecast_fan_chart(holdout, outputs[0])
    _build_shap_chart(metrics, outputs[1])
    _build_cost_chart(metrics, outputs[2])
    _build_drift_chart(metrics, outputs[3])
    return outputs


if __name__ == "__main__":
    paths = build_all_figures()
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size // 1024} KB)")
