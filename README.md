# NYC Demand Forecasting & Fleet Capacity Optimization Engine

[![CI](https://github.com/mu-zho/nyc-demand-forecasting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/nyc-demand-forecasting-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Day-ahead probabilistic taxi demand forecasting (`h = 24h`), Split Conformal calibration, and exact Newsvendor fleet capacity optimization built on 41.17M raw 2024 NYC TLC trips and Open-Meteo hourly weather. Maps calibrated demand distributions to cost-minimizing dispatch targets (`alpha* = 0.75`) instead of symmetric `P50` medians. All metrics below come from [`reports/metrics_summary.json`](reports/metrics_summary.json) and match [`docs/NYC_Demand_Forecasting_Case_Study.pdf`](docs/NYC_Demand_Forecasting_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Capacity Simulator](https://nyc-demand-forecasting-engine.streamlit.app/) | [View 9-Slide Case Study PDF](docs/NYC_Demand_Forecasting_Case_Study.pdf)

---

## Business Impact & Executive Summary

Symmetric point forecasts (`P50`) under-allocate vehicles during high-variance evening and holiday peaks because dispatch penalties are asymmetric: an unserved trip costs **$18.00** in lost margin and rider churn (`c_u`), whereas an idle unit costs **$6.00/hour** (`c_o`). Sizing capacity at the exact Newsvendor critical fractile `alpha* = c_u / (c_u + c_o) = 0.75` cuts Nov–Dec Holdout operating costs from **$16,448,250** (`P50`) to **$12,300,936**, saving **$4,147,314 (25.21%)** over `P50` and **$5,365,236 (30.37%)** over Seasonal Naive while lowering unmet demand from **12.45%** to **4.05%**:

| Policy | Holdout WAPE | Total Operating Cost | Underage Cost ($18/trip) | Overage Cost ($6/unit) | Unmet Demand Rate | Savings vs Policy |
|---|---:|---:|---:|---:|---:|---:|
| **Seasonal Naive (`t - 168h`)** | `27.72%` | `$17,666,172` | `$12,038,094` | `$5,628,078` | `11.54%` | Baseline |
| **Point Forecast (`LightGBM P50`)** | `22.41%` (`21.37%` Point) | `$16,448,250` | `$12,985,524` | `$3,462,726` | `12.45%` | `+6.89%` vs Naive |
| **Newsvendor Optimizer (`Calibrated P75`)** | `22.41%` (`P50`) | **`$12,300,936`** | **`$4,224,186`** | **`$8,076,750`** | **`4.05%`** | **`-25.21%` vs P50 / `-30.37%` vs Naive** |

> **Calibration & Backtest note:** Across 3 expanding summer folds (`Jun – Aug 2024`), LightGBM averages **17.00% WAPE** vs **22.08%** for Seasonal Naive (`16.65%`, `19.04%`, `15.30%`). Split Conformal calibration (`q_80 = 8.088`, `q_opt = 13.323` on Validation) lifts 80% `[P10, P90]` empirical coverage from **65.06% -> 80.53%** on Validation and from **59.81% -> 76.12%** on the Nov–Dec holiday Holdout.

<p>
  <img src="reports/figures/forecast_vs_actual_zones.png" width="49%" alt="Midtown Center Probabilistic Day-Ahead Forecast Band" />
  <img src="reports/figures/newsvendor_cost_comparison.png" width="49%" alt="Newsvendor Holdout Cost Comparison" />
</p>

### Financial Sensitivity & Weather Noise Analysis (Holdout `>= 2024-11-01`)

Evaluated across `43,950` zone-hours using piecewise-linear calibrated quantile interpolation (`interpolate_quantile_capacity`), plus a 5-draw Monte Carlo stress test adding 24h weather forecast errors (`+/-1.5 C`, `+/-3.5 km/h` wind, `15%` rain flips):

| Scenario | Cost Ratio (`c_u / c_o`) | Fractile (`alpha*`) | Newsvendor Cost | Savings vs `P50` | Unmet Demand Rate |
|---|---|---:|---:|---:|---:|
| **Conservative** | `$14.00 / $7.00` | `0.67` | `$12,170,599` | `$1,969,100` | `6.01%` |
| **Base Case (Config Default)** | `$18.00 / $6.00` | `0.75` | **`$12,300,936`** | **`$4,147,314`** | **`4.05%`** |
| **Peak Surge** | `$24.00 / $6.00` | `0.80` | `$13,492,164` | `$7,284,594` | `3.37%` |

- **Weather Forecast Noise Stress Test:** Perturbing Holdout weather inputs across 5 draws shifts Base Case Newsvendor cost by only **+0.21%** (`$12,300,906 -> $12,326,136`) while preserving **76.42%** interval coverage.

---

## System Architecture

```mermaid
flowchart LR
    A["12 NYC TLC Parquets 2024 (41.17M trips)"] --> B["DuckDB Streaming + DST UTC Grid (8,784 hrs)"]
    W["Open-Meteo Hourly Weather (8,808 hrs)"] --> B
    B --> C["Pandera Contract & Top-30 Zero-Fill Panel (263,520 rows)"]
    C --> D["Day-Ahead Features (shift >= 24h, 35 inputs)"]
    D --> E["LightGBM Point + Quantiles (P10, P50, P75, P90)"]
    E --> F["Split Conformal Calibration + SHAP Explainability"]
    F --> G["Newsvendor Capacity Optimizer + Noise Stress Test"]
    F --> H["Evidently Seasonal Drift Monitor (15 signals)"]
    G --> I["FastAPI Service & 4-Tab Streamlit Simulator"]
```

A centralized YAML contract ([`configs/config.yaml`](configs/config.yaml)) and single-source JSON store ([`reports/metrics_summary.json`](reports/metrics_summary.json)) synchronize DuckDB streaming aggregation, LightGBM training/MLflow tracking, FastAPI serving (`/forecast`, `/optimize-capacity`, Swagger `/docs`), and the 4-tab Streamlit simulator.

---

## Key Engineering Decisions

### 1. DuckDB Streaming & Daylight Saving Time Governance

Scans all 12 monthly TLC files (`660.92 MB`) via `union_by_name=true` (`41,169,720 -> 41,002,579` valid 2024 pickups) ([`src/features/build_panel.py`](src/features/build_panel.py), [`src/data/validate.py`](src/data/validate.py)). Excludes nonexistent `2024-03-10 02:00` Spring-Forward rows (`0` rows), splits `9,869` ambiguous `2024-11-03 01:00` Fall-Back trips 50/50 onto `05:00 UTC` (EDT) and `06:00 UTC` (EST), zero-fills empty hours (`0.67%`), and passes Pandera schema validation (`30` Train-selected zones x `8,784` UTC hours = `263,520` rows, `79.65%` city volume).

### 2. Strict Day-Ahead Anti-Leakage (`h = 24h`)

Every autoregressive lag (`lag_24h` through `lag_336h`), rolling statistic (`*_s24`), and daily target encoding (`zone_hour_te_s24`) enforces `shift >= 24h` with past-date-only cumulative averages and Train-only Top-30 selection (`< 2024-09-01`) ([`tests/test_anti_leakage.py`](tests/test_anti_leakage.py)).

### 3. Monotonic Split Conformal Quantiles & SHAP Drivers

Fits Validation conformal offsets (`q_80`, `q_opt`) on `[P10, P90]` and `P75`, followed by row-wise monotonic sorting (`0 <= P10 <= P50 <= P_opt <= P90`), serialized into a `3.14 MB` Joblib bundle whose runtime optimization module stays decoupled from heavy training packages ([`src/models/train_forecast.py`](src/models/train_forecast.py)).

<p align="center">
  <img src="reports/figures/shap_demand_drivers.png" width="72%" alt="Top Day-Ahead SHAP Demand Drivers" />
</p>

### 4. Evidently Seasonal Drift Monitoring

Comparing Train (`165,570` rows) against Nov–Dec Holdout (`43,950` rows) flags **11 of 15** monitored signals (**73.33%**) above `0.10` ([`src/monitoring/drift_report.py`](src/monitoring/drift_report.py)), led by `temperature_2m` (`Wasserstein = 0.860`, mean `14.55 -> 5.74 C`) and holiday demand lift (`120.11 -> 131.89` trips/hr), signaling scheduled monthly recalibration.

<p align="center">
  <img src="reports/figures/temporal_drift_summary.png" width="72%" alt="Evidently Temporal Drift Distance Summary" />
</p>

---

## Project Structure

```text
nyc-demand-forecasting-engine/
├── .github/workflows/ci.yml        # GitHub Actions: Ruff + Pytest on every push
├── .python-version                 # Pinned Python 3.12 runtime
├── .streamlit/config.toml          # Dual GitHub Light / Dark theme config
├── app/
│   ├── dashboard.py                # 4-tab Streamlit simulator & monitoring workbench
│   └── data/                       # Compact tracked demo bundle (3.14 MB model + holdout)
├── configs/
│   └── config.yaml                 # Centralized data URLs, splits, LightGBM & cost params
├── docs/
│   └── NYC_Demand_Forecasting_Case_Study.pdf # 9-slide minimalist PDF case study
├── reports/
│   ├── figures/                    # 4 tracked Matplotlib analytical PNG charts
│   ├── data_quality_audit.json     # Raw-to-panel reconciliation & DST audit log
│   └── metrics_summary.json        # Single source of truth for all metrics & drift
├── src/
│   ├── api/main.py                 # FastAPI service (/health, /model-info, /forecast, /optimize-capacity)
│   ├── data/{ingest.py,validate.py} # NYC TLC 2024 + Open-Meteo ingest & DuckDB/Pandera audit
│   ├── features/build_panel.py     # DST-safe UTC panel & >=24h shifted day-ahead features
│   ├── models/{train_forecast.py,capacity_optimizer.py} # LightGBM, CQR, SHAP & Newsvendor
│   ├── monitoring/drift_report.py  # Evidently AI Train vs Holdout drift summary
│   ├── reporting/build_figures.py  # Static PNG figure builder from metrics_summary.json
│   └── utils/config.py             # Config & atomic JSON state helpers
├── tests/                          # 26 automated tests (anti-leakage, DST, calibration, OR, API, UI)
├── Dockerfile
├── docker-compose.yml              # API (:8000) + Dashboard (:8501)
├── Makefile
├── pyproject.toml
└── requirements.txt                # Lean runtime dependency list for Streamlit Community Cloud
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional). Streamlit Community Cloud, FastAPI, and the automated test suite run directly from `app/data/` and `reports/metrics_summary.json` without downloading the raw 2024 Parquet files.

```bash
# 1. Install dependencies & verify lint/tests
uv sync --all-groups
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI (/docs) and 4-tab Streamlit simulator (:8501)
make api
make dashboard

# 3. Or run full stack via Docker Compose
docker compose up --build

# 4. Reproduce full 41.17M-row NYC TLC + Open-Meteo pipeline
make ingest panel validate train optimize drift figures
```

---

## License & Author

- Source code licensed under the [MIT License](LICENSE); public trip records provided by [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) and hourly weather via [Open-Meteo Archive API](https://open-meteo.com/).
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
