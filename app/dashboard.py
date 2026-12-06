"""Interactive Streamlit dashboard for NYC taxi demand forecasting and fleet capacity optimization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.capacity_optimizer import (  # noqa: E402
    compute_optimal_quantile,
    evaluate_newsvendor_allocation,
    interpolate_quantile_capacity,
)
from src.utils.config import load_json_file  # noqa: E402

st.set_page_config(
    page_title="NYC Demand & Fleet Capacity Engine",
    page_icon=":material/local_taxi:",
    layout="wide",
)

METRICS_PATH = ROOT_DIR / "reports" / "metrics_summary.json"
AUDIT_PATH = ROOT_DIR / "reports" / "data_quality_audit.json"
APP_DATA_DIR = ROOT_DIR / "app" / "data"


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load compact precomputed dashboard artifacts and JSON metrics."""
    metrics = load_json_file(METRICS_PATH)
    audit = load_json_file(AUDIT_PATH)
    zones = pd.read_parquet(APP_DATA_DIR / "top30_zones.parquet")
    folds = pd.read_parquet(APP_DATA_DIR / "backtest_folds.parquet")
    shap_df = pd.read_parquet(APP_DATA_DIR / "global_shap_importance.parquet")
    holdout = pd.read_parquet(APP_DATA_DIR / "holdout_predictions.parquet")
    holdout["local_ts"] = (
        pd.to_datetime(holdout["hour_utc"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    )
    return {
        "metrics": metrics,
        "audit": audit,
        "zones": zones,
        "folds": folds,
        "shap": shap_df,
        "holdout": holdout,
    }


def _render_header(metrics: dict[str, Any]) -> None:
    dq = metrics["data_quality"]
    panel = metrics["panel"]
    opt = metrics["optimization"]
    st.title(":material/local_taxi: NYC Demand Forecasting & Fleet Capacity Engine")
    st.caption(
        "Day-ahead conformal quantile forecasting (h = 24h) paired with exact Newsvendor dispatch sizing across NYC's top demand zones."
    )
    b1, b2, b3, _ = st.columns([1.4, 1.3, 1.3, 3.0])
    with b1:
        st.badge(f"{dq['valid_2024_rows'] / 1e6:.1f}M valid 2024 trips", icon=":material/database:", color="blue")
    with b2:
        st.badge(f"Top {panel['top_n_zones']} zones ({panel['top30_train_volume_share_pct']:.1f}% vol)", icon=":material/location_on:", color="gray")
    with b3:
        st.badge(f"alpha* = {opt['base_unit_costs']['alpha_opt']:.2f} ($18 / $6)", icon=":material/balance:", color="green")


def _render_executive_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    fc = metrics["forecasting"]
    opt = metrics["optimization"]
    holdout_nv = opt["holdout_policies"]["newsvendor_p_opt"]
    holdout_p50 = opt["holdout_policies"]["point_p50"]
    holdout_naive = opt["holdout_policies"]["seasonal_naive"]
    holdout_fc = fc["holdout_test"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Holdout Newsvendor cost",
        f"${holdout_nv['total_cost_usd'] / 1e6:.2f}M",
        delta=f"-{opt['savings_vs_p50_pct']:.2f}% vs P50",
        delta_color="inverse",
        border=True,
        height="stretch",
    )
    c2.metric(
        "Savings vs Point P50",
        f"${opt['savings_vs_p50_usd'] / 1e6:.2f}M",
        delta=f"Unmet {holdout_nv['unmet_demand_rate_pct']:.2f}% (was {holdout_p50['unmet_demand_rate_pct']:.2f}%)",
        delta_color="normal",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    c3.metric(
        "Holdout Point WAPE",
        f"{holdout_fc['lightgbm_point']['wape_pct']:.2f}%",
        delta=f"Naive: {holdout_fc['seasonal_naive']['wape_pct']:.2f}%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    cal_cov = holdout_fc["lightgbm_quantile_calibrated"]["calibrated_80pct_coverage_pct"]
    raw_cov = holdout_fc["lightgbm_quantile_calibrated"]["raw_80pct_coverage_pct"]
    c4.metric(
        "Calibrated 80% coverage",
        f"{cal_cov:.2f}%",
        delta=f"+{cal_cov - raw_cov:.2f} pp vs raw ({raw_cov:.2f}%)",
        delta_color="normal",
        border=True,
        height="stretch",
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="medium")
    with col_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Forecast accuracy across expanding folds and Holdout")
            bt_rows = [
                {
                    "period": f["fold"],
                    "Seasonal Naive": f["naive_wape_pct"],
                    "LightGBM Point": f["lgbm_wape_pct"],
                }
                for f in fc["backtest_3fold"]
            ]
            bt_rows.append(
                {
                    "period": "Holdout (Nov-Dec)",
                    "Seasonal Naive": holdout_fc["seasonal_naive"]["wape_pct"],
                    "LightGBM Point": holdout_fc["lightgbm_point"]["wape_pct"],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": "8%", "right": "4%", "bottom": "12%", "top": "16%", "containLabel": True},
                    "dataset": {
                        "dimensions": ["period", "Seasonal Naive", "LightGBM Point"],
                        "source": bt_rows,
                    },
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "WAPE (%)", "axisLabel": {"formatter": "{value}%"}},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Seasonal Naive",
                            "itemStyle": {"color": "#8c959f"},
                            "tooltip": {"valueFormatter": "%.2f%%"},
                        },
                        {
                            "type": "bar",
                            "name": "LightGBM Point",
                            "itemStyle": {"color": "#0969da"},
                            "tooltip": {"valueFormatter": "%.2f%%"},
                        },
                    ],
                },
                height=320,
                width="stretch",
                alt="Bar chart comparing WAPE (%) of Seasonal Naive versus LightGBM Point across 3 summer backtest folds and Nov-Dec Holdout.",
            )

    with col_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Holdout dispatch policy ledger (43,950 zone-hours)")
            policy_df = pd.DataFrame(
                [
                    {
                        "Policy": "Seasonal Naive (t - 168h)",
                        "Total Cost ($)": holdout_naive["total_cost_usd"],
                        "Underage ($)": holdout_naive["underage_cost_total_usd"],
                        "Overage ($)": holdout_naive["overage_cost_total_usd"],
                        "Unmet (%)": holdout_naive["unmet_demand_rate_pct"],
                    },
                    {
                        "Policy": "Point Forecast (LightGBM P50)",
                        "Total Cost ($)": holdout_p50["total_cost_usd"],
                        "Underage ($)": holdout_p50["underage_cost_total_usd"],
                        "Overage ($)": holdout_p50["overage_cost_total_usd"],
                        "Unmet (%)": holdout_p50["unmet_demand_rate_pct"],
                    },
                    {
                        "Policy": "Newsvendor Optimizer (Calibrated P75)",
                        "Total Cost ($)": holdout_nv["total_cost_usd"],
                        "Underage ($)": holdout_nv["underage_cost_total_usd"],
                        "Overage ($)": holdout_nv["overage_cost_total_usd"],
                        "Unmet (%)": holdout_nv["unmet_demand_rate_pct"],
                    },
                ]
            )
            st.dataframe(
                policy_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Total Cost ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Underage ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Overage ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Unmet (%)": st.column_config.ProgressColumn(min_value=0.0, max_value=20.0, format="%.2f%%"),
                },
                alt="Table showing Holdout operating costs and unmet demand rates across Seasonal Naive, Point P50, and Newsvendor P75 policies.",
            )
            st.caption(
                f"Validation conformal calibration (q_80 = {fc['conformal_calibration_val']['q_80_offset']:.2f}, "
                f"q_opt = {fc['conformal_calibration_val']['q_opt_offset']:.2f}) guards against evening shortfall penalties."
            )


@st.fragment
def _render_zone_forecast_tab(data: dict[str, Any]) -> None:
    zones_df = data["zones"].sort_values("train_trip_count", ascending=False)
    holdout = data["holdout"]
    shap_df = data["shap"]

    zone_options = {
        int(row.zone_id): f"{int(row.zone_id)} - {row.zone_name} ({row.borough})"
        for row in zones_df.itertuples(index=False)
    }
    zone_ids = list(zone_options.keys())
    default_idx = zone_ids.index(161) if 161 in zone_ids else 0

    week_windows = {
        "Nov 11 - Nov 17 (Standard Fall Week)": ("2024-11-11", "2024-11-18"),
        "Nov 18 - Nov 24 (Pre-Thanksgiving)": ("2024-11-18", "2024-11-25"),
        "Nov 25 - Dec 01 (Thanksgiving Week)": ("2024-11-25", "2024-12-02"),
        "Dec 02 - Dec 08 (Early December)": ("2024-12-02", "2024-12-09"),
        "Dec 09 - Dec 15 (Peak Holiday Week)": ("2024-12-09", "2024-12-16"),
        "Dec 16 - Dec 22 (Pre-Christmas)": ("2024-12-16", "2024-12-23"),
        "Dec 23 - Dec 31 (Year-End Holiday)": ("2024-12-23", "2025-01-01"),
    }

    with st.container(border=True):
        f1, f2 = st.columns([1.2, 1.0])
        selected_zone = f1.selectbox(
            "Select NYC Taxi Zone",
            options=zone_ids,
            index=default_idx,
            format_func=lambda zid: zone_options[zid],
        )
        selected_window_label = f2.selectbox("Holdout evaluation week", options=list(week_windows.keys()))

    start_str, end_str = week_windows[selected_window_label]
    zdf = holdout[
        (holdout["zone_id"] == selected_zone)
        & (holdout["local_ts"] >= pd.Timestamp(start_str))
        & (holdout["local_ts"] < pd.Timestamp(end_str))
    ].sort_values("local_ts")

    zone_wape = (
        100.0 * np.sum(np.abs(zdf["trip_count"] - zdf["pred_p50"])) / max(float(zdf["trip_count"].sum()), 1.0)
    )
    zone_naive_wape = (
        100.0 * np.sum(np.abs(zdf["trip_count"] - zdf["lag_168h"])) / max(float(zdf["trip_count"].sum()), 1.0)
    )
    zone_cov = float(np.mean((zdf["trip_count"] >= zdf["pred_p10"]) & (zdf["trip_count"] <= zdf["pred_p90"])) * 100.0)
    peak_trips = int(zdf["trip_count"].max())
    wet_hours = int((zdf["precipitation"] > 0.1).sum())
    temp_min = float(zdf["temperature_2m"].min())
    temp_max = float(zdf["temperature_2m"].max())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Zone mean demand",
        f"{zdf['trip_count'].mean():.1f} trips/hr",
        delta=f"Peak: {peak_trips} trips/hr",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Window P50 WAPE",
        f"{zone_wape:.2f}%",
        delta=f"Naive: {zone_naive_wape:.2f}%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Window 80% coverage",
        f"{zone_cov:.1f}%",
        delta="Target: 80.0%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    m4.metric(
        "Weather regime",
        f"{temp_min:.0f} to {temp_max:.0f} C",
        delta=f"{wet_hours} precip hrs",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    series_rows = [
        {
            "hour": ts.strftime("%b %d %H:%M"),
            "Actual": int(act),
            "Median P50": round(float(p50), 1),
            "Target P75": round(float(p75), 1),
            "P10 Low": round(float(p10), 1),
            "P90 High": round(float(p90), 1),
        }
        for ts, act, p50, p75, p10, p90 in zip(
            zdf["local_ts"],
            zdf["trip_count"],
            zdf["pred_p50"],
            zdf["pred_p_opt"],
            zdf["pred_p10"],
            zdf["pred_p90"],
            strict=True,
        )
    ]

    with st.container(border=True):
        st.subheader(f"Hourly probabilistic forecast: {zone_options[selected_zone]}")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": "5%", "right": "3%", "bottom": "14%", "top": "14%", "containLabel": True},
                "dataset": {
                    "dimensions": ["hour", "Actual", "Median P50", "Target P75", "P10 Low", "P90 High"],
                    "source": series_rows,
                },
                "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
                "yAxis": {"type": "value", "name": "Trips / hr"},
                "series": [
                    {"type": "line", "name": "Actual", "showSymbol": False, "lineStyle": {"color": "#1f2328", "width": 2}, "itemStyle": {"color": "#1f2328"}},
                    {"type": "line", "name": "Median P50", "showSymbol": False, "lineStyle": {"color": "#0969da", "width": 2}, "itemStyle": {"color": "#0969da"}},
                    {"type": "line", "name": "Target P75", "showSymbol": False, "lineStyle": {"color": "#1a7f37", "width": 2, "type": "dashed"}, "itemStyle": {"color": "#1a7f37"}},
                    {"type": "line", "name": "P90 High", "showSymbol": False, "lineStyle": {"color": "#54aeff", "width": 1.2, "type": "dotted"}, "itemStyle": {"color": "#54aeff"}},
                    {"type": "line", "name": "P10 Low", "showSymbol": False, "lineStyle": {"color": "#8c959f", "width": 1.2, "type": "dotted"}, "itemStyle": {"color": "#8c959f"}},
                ],
            },
            height=360,
            width="stretch",
            alt="Time-series chart comparing actual pickups against Median P50, Target P75, P10 Low, and P90 High.",
        )

    with st.container(border=True):
        st.subheader("Global SHAP feature drivers (day-ahead P_opt model)")
        top_shap = shap_df.head(10).iloc[::-1]
        shap_rows = [
            {"feature": str(r.label), "shap": round(float(r.mean_abs_shap), 2)}
            for r in top_shap.itertuples(index=False)
        ]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "4%", "right": "6%", "bottom": "10%", "top": "6%", "containLabel": True},
                "dataset": {"dimensions": ["feature", "shap"], "source": shap_rows},
                "xAxis": {"type": "value", "name": "Mean |SHAP| (trips/hr)"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Mean |SHAP|",
                        "itemStyle": {"color": "#0969da"},
                        "tooltip": {"valueFormatter": "%.2f"},
                    }
                ],
            },
            height=300,
            width="stretch",
            alt="Horizontal bar chart ranking the top 10 day-ahead features by mean absolute SHAP impact.",
        )


@st.fragment
def _render_capacity_simulator_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    opt = metrics["optimization"]
    holdout = data["holdout"]

    if "sim_cu" not in st.session_state:
        st.session_state["sim_cu"] = 18.0
    if "sim_co" not in st.session_state:
        st.session_state["sim_co"] = 6.0

    with st.container(border=True):
        st.subheader("Asymmetric cost presets and parameters")
        p1, p2, p3 = st.columns(3)
        if p1.button("Conservative ($14 / $7)", width="stretch"):
            st.session_state["sim_cu"] = 14.0
            st.session_state["sim_co"] = 7.0
        if p2.button("Base Case ($18 / $6)", type="primary", width="stretch"):
            st.session_state["sim_cu"] = 18.0
            st.session_state["sim_co"] = 6.0
        if p3.button("Peak Surge ($24 / $6)", width="stretch"):
            st.session_state["sim_cu"] = 24.0
            st.session_state["sim_co"] = 6.0

        s1, s2 = st.columns(2)
        c_u = float(
            s1.slider(
                "Underage penalty c_u ($ per unmet trip)",
                min_value=6.0,
                max_value=36.0,
                step=1.0,
                key="sim_cu",
            )
        )
        c_o = float(
            s2.slider(
                "Overage cost c_o ($ per idle capacity unit)",
                min_value=2.0,
                max_value=20.0,
                step=0.5,
                key="sim_co",
            )
        )

    alpha_sim = compute_optimal_quantile(c_u, c_o)
    y = holdout["trip_count"].to_numpy(dtype=float)
    q_naive = holdout["lag_168h"].to_numpy(dtype=float)
    q_p50 = holdout["pred_p50"].to_numpy(dtype=float)
    q_sim = interpolate_quantile_capacity(
        holdout["pred_p10"].to_numpy(dtype=float),
        q_p50,
        holdout["pred_p_opt"].to_numpy(dtype=float),
        holdout["pred_p90"].to_numpy(dtype=float),
        alpha_sim,
    )
    res_naive = evaluate_newsvendor_allocation(y, q_naive, c_u, c_o)
    res_p50 = evaluate_newsvendor_allocation(y, q_p50, c_u, c_o)
    res_sim = evaluate_newsvendor_allocation(y, q_sim, c_u, c_o)
    savings_p50 = res_p50["total_cost_usd"] - res_sim["total_cost_usd"]
    savings_pct = 100.0 * savings_p50 / max(res_p50["total_cost_usd"], 1.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Critical fractile alpha*",
        f"{alpha_sim:.3f}",
        delta=f"c_u ${c_u:.0f} / c_o ${c_o:.1f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k2.metric(
        "Simulated Holdout cost",
        f"${res_sim['total_cost_usd'] / 1e6:.2f}M",
        delta=f"Naive: ${res_naive['total_cost_usd'] / 1e6:.2f}M",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Savings vs Median P50",
        f"${savings_p50 / 1e6:.2f}M",
        delta=f"{savings_pct:.2f}% reduction",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Unmet demand rate",
        f"{res_sim['unmet_demand_rate_pct']:.2f}%",
        delta=f"P50: {res_p50['unmet_demand_rate_pct']:.2f}%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    c_left, c_right = st.columns([1.15, 1.0], gap="medium")
    with c_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Simulated cost breakdown ($ Millions)")
            bar_rows = [
                {
                    "policy": "Seasonal Naive",
                    "Underage": round(res_naive["underage_cost_total_usd"], 0),
                    "Overage": round(res_naive["overage_cost_total_usd"], 0),
                },
                {
                    "policy": "Point P50",
                    "Underage": round(res_p50["underage_cost_total_usd"], 0),
                    "Overage": round(res_p50["overage_cost_total_usd"], 0),
                },
                {
                    "policy": f"Newsvendor (alpha*={alpha_sim:.2f})",
                    "Underage": round(res_sim["underage_cost_total_usd"], 0),
                    "Overage": round(res_sim["overage_cost_total_usd"], 0),
                },
            ]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": "8%", "right": "4%", "bottom": "10%", "top": "16%", "containLabel": True},
                    "dataset": {"dimensions": ["policy", "Underage", "Overage"], "source": bar_rows},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Cost ($)", "axisLabel": {"formatter": "compact"}},
                    "series": [
                        {
                            "type": "bar",
                            "stack": "total",
                            "name": "Underage",
                            "itemStyle": {"color": "#cf222e"},
                            "tooltip": {"valueFormatter": "dollar"},
                        },
                        {
                            "type": "bar",
                            "stack": "total",
                            "name": "Overage",
                            "itemStyle": {"color": "#8c959f"},
                            "tooltip": {"valueFormatter": "dollar"},
                        },
                    ],
                },
                height=320,
                width="stretch",
                alt="Stacked bar chart comparing simulated underage and overage costs across Seasonal Naive, Point P50, and Newsvendor policies.",
            )

    with c_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Sensitivity scenarios & weather noise resilience")
            sens_df = pd.DataFrame(opt["sensitivity_scenarios"]).rename(
                columns={
                    "scenario": "Scenario",
                    "alpha_opt": "alpha*",
                    "newsvendor_cost_usd": "Newsvendor ($)",
                    "savings_vs_p50_usd": "Savings vs P50 ($)",
                    "unmet_demand_rate_pct": "Unmet (%)",
                }
            )[["Scenario", "alpha*", "Newsvendor ($)", "Savings vs P50 ($)", "Unmet (%)"]]
            st.dataframe(
                sens_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "alpha*": st.column_config.NumberColumn(format="%.2f"),
                    "Newsvendor ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Savings vs P50 ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Unmet (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
                alt="Sensitivity table showing savings across Conservative, Base Case, and Peak Surge unit-cost scenarios.",
            )
            wn = opt["weather_noise_stress_test"]
            st.info(
                f"**24h Weather Forecast Noise Stress Test ({wn['n_draws']} Monte Carlo draws):** "
                f"Perturbing temperature (+/-{wn['temp_std_c']:.1f}C), wind (+/-{wn['wind_std_kmh']:.1f} km/h), and "
                f"rain flips ({int(wn['precip_flip_prob']*100)}%) changes Newsvendor cost by **+{wn['cost_delta_pct']:.2f}%** "
                f"(${wn['clean_newsvendor_cost_usd']/1e6:.2f}M -> ${wn['noisy_newsvendor_cost_usd']/1e6:.2f}M) "
                f"and maintains **{wn['noisy_80pct_coverage_pct']:.2f}%** interval coverage.",
                icon=":material/thunderstorm:",
            )


def _render_drift_audit_tab(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    audit = data["audit"]
    mon = metrics["monitoring"]

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Drifted columns (Train vs Holdout)",
        f"{mon['drifted_columns_count']} / {mon['monitored_columns']}",
        delta=f"{mon['drift_share_pct']:.2f}% drifted (alpha=0.10)",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    top_col = mon["column_drifts"][0]
    m2.metric(
        "Largest regime shift",
        top_col["column"],
        delta=f"stat {top_col['stat_value']:.3f} ({top_col['shift_summary']})",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Validated 2024 pickups",
        f"{audit['valid_2024_rows']:,}",
        delta=f"from {audit['raw_total_rows']:,} raw rows",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    c1, c2 = st.columns([1.1, 1.0], gap="medium")
    drifts_df = pd.DataFrame(mon["column_drifts"])
    with c1:
        with st.container(border=True, height="stretch"):
            st.subheader("Evidently column drift distances (threshold = 0.10)")
            chart_rows = [
                {
                    "column": str(r.column),
                    "Drifted": round(float(r.stat_value), 4) if r.drifted else 0.0,
                    "Stable": round(float(r.stat_value), 4) if not r.drifted else 0.0,
                }
                for r in drifts_df.iloc[:12].iloc[::-1].itertuples(index=False)
            ]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": "4%", "right": "6%", "bottom": "8%", "top": "14%", "containLabel": True},
                    "dataset": {"dimensions": ["column", "Drifted", "Stable"], "source": chart_rows},
                    "xAxis": {"type": "value", "name": "Distance"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {"type": "bar", "stack": "s", "name": "Drifted", "itemStyle": {"color": "#cf222e"}, "tooltip": {"valueFormatter": "%.3f"}},
                        {"type": "bar", "stack": "s", "name": "Stable", "itemStyle": {"color": "#8c959f"}, "tooltip": {"valueFormatter": "%.3f"}},
                    ],
                },
                height=340,
                width="stretch",
                alt="Horizontal bar chart of Wasserstein and Jensen-Shannon drift distances across monitored demand and weather signals.",
            )

    with c2:
        with st.container(border=True, height="stretch"):
            st.subheader("Drift audit details")
            st.dataframe(
                drifts_df[["column", "method", "stat_value", "drifted", "shift_summary"]],
                hide_index=True,
                width="stretch",
                height=340,
                column_config={
                    "column": st.column_config.TextColumn("Column"),
                    "method": st.column_config.TextColumn("Test"),
                    "stat_value": st.column_config.ProgressColumn("Distance", min_value=0.0, max_value=1.0, format="%.3f"),
                    "drifted": st.column_config.CheckboxColumn("Drifted"),
                    "shift_summary": st.column_config.TextColumn("Train -> Holdout"),
                },
                alt="Evidently drift table comparing Train Jan-Aug distributions against Holdout Nov-Dec distributions.",
            )

    a1, a2 = st.columns([1.05, 1.0], gap="medium")
    with a1:
        with st.container(border=True, height="stretch"):
            st.subheader("Raw NYC TLC 2024 ingestion funnel")
            funnel_df = pd.DataFrame(
                [
                    {"Stage": "Raw 12-month NYC TLC Parquets", "Rows": audit["raw_total_rows"]},
                    {"Stage": "Dropped out-of-2024 timestamps", "Rows": -audit["out_of_2024_rows"]},
                    {"Stage": "Dropped invalid duration (<1 or >180 min)", "Rows": -audit["invalid_duration_rows"]},
                    {"Stage": "Dropped invalid pickup zone IDs", "Rows": -audit["invalid_location_rows"]},
                    {"Stage": "Valid 2024 citywide pickups", "Rows": audit["valid_2024_rows"]},
                    {"Stage": "Top-30 hourly panel total trips", "Rows": metrics["panel"]["total_panel_trips"]},
                ]
            )
            st.dataframe(
                funnel_df,
                hide_index=True,
                width="stretch",
                column_config={"Rows": st.column_config.NumberColumn(format="%,d")},
                alt="Audit ledger reconciling raw 41.17M NYC TLC trips down to 41.00M valid trips and Top-30 panel volume.",
            )

    with a2:
        with st.container(border=True, height="stretch"):
            st.subheader("DST governance & Pandera validation")
            pv = audit["panel_validation"]
            st.markdown(
                f"- **Pandera schema passed:** `{pv['pandera_panel_passed']}` (`{pv['panel_rows']:,}` rows = `{pv['unique_zones']}` zones x `{pv['unique_utc_hours']:,}` UTC hours)\n"
                f"- **Spring-Forward (`2024-03-10 02:00`):** `{audit['dst_spring_forward_nonexistent_rows']}` nonexistent rows audited & excluded\n"
                f"- **Fall-Back (`2024-11-03 01:00`):** `{audit['dst_fall_back_ambiguous_rows']:,}` ambiguous trips split 50/50 onto `05:00 UTC` (EDT) and `06:00 UTC` (EST)\n"
                f"- **Zero-fill coverage:** `{pv['zero_demand_hours_pct']:.2f}%` zero-demand hours explicitly retained"
            )


def main() -> None:
    """Render the multi-tab Streamlit application."""
    data = load_dashboard_data()
    _render_header(data["metrics"])

    t_exec, t_zone, t_sim, t_drift = st.tabs(
        [
            ":material/analytics: Executive summary & backtest",
            ":material/query_stats: Zone forecast & weather impact",
            ":material/tune: Fleet capacity cost simulator",
            ":material/monitoring: Temporal drift & data audit",
        ],
        on_change="rerun",
    )
    with t_exec:
        _render_executive_tab(data)
    with t_zone:
        _render_zone_forecast_tab(data)
    with t_sim:
        _render_capacity_simulator_tab(data)
    with t_drift:
        _render_drift_audit_tab(data)


if __name__ == "__main__":
    main()
