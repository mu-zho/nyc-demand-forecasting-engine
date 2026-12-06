# NYC Demand Forecasting & Fleet Capacity Optimization Engine

Day-ahead probabilistic taxi demand forecasting (`h = 24h`) and exact Newsvendor fleet capacity optimization built on 41.17M raw 2024 NYC TLC trips and Open-Meteo hourly weather. Calibrated quantile dispatch (`P75` at `alpha* = 0.75`) cuts Holdout operating costs from **$16.45M** (median `P50` dispatch) to **$12.30M**, saving **$4.15M (25.21%)** over `P50` and **$5.37M (30.37%)** over a Seasonal Naive baseline while reducing unmet demand from **12.45%** to **4.05%**.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Polars & DuckDB](https://img.shields.io/badge/Data-Polars_%2B_DuckDB-FF9900)](https://duckdb.org/)
[![LightGBM + Conformal](https://img.shields.io/badge/Forecasting-LightGBM_%2B_CQR-0969DA)](https://lightgbm.readthedocs.io/)
[![Newsvendor OR](https://img.shields.io/badge/Optimization-Exact_Newsvendor-1A7F37)](https://en.wikipedia.org/wiki/Newsvendor_model)
[![FastAPI + Streamlit](https://img.shields.io/badge/Serving-FastAPI_%2B_Streamlit-FF4B4B)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6E7781.svg)](LICENSE)

- **Live Streamlit Demo:** https://nyc-demand-forecasting-engine.streamlit.app/
- **Executive Case Study Deck:** [docs/NYC_Demand_Forecasting_Case_Study.pdf](docs/NYC_Demand_Forecasting_Case_Study.pdf)

---

## Business Impact / Executive Summary

Symmetric point forecasts (`P50`) under-allocate vehicles during peak commuter and holiday hours because taxi dispatch economics are asymmetric: an unserved ride costs **$18.00** in lost margin and rider churn (`c_u`), whereas an idle capacity unit costs **$6.00/hour** (`c_o`). The cost-minimizing dispatch target is the exact Newsvendor critical fractile `alpha* = c_u / (c_u + c_o) = 0.75` (`P75`).

### Holdout Evaluation (Nov 1 – Dec 31, 2024 | 43,950 zone-hours)

| Policy | Forecast WAPE | Total Operating Cost | Underage Cost ($18/trip) | Overage Cost ($6/unit) | Unmet Demand Rate | Savings vs Policy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seasonal Naive (`t - 168h`)** | 27.72% | $17,666,172 | $12,038,094 | $5,628,078 | 11.54% | - |
| **Point Forecast (`LightGBM P50`)** | 22.41% (Point: 21.37%) | $16,448,250 | $12,985,524 | $3,462,726 | 12.45% | +6.89% vs Naive |
| **Newsvendor Optimizer (`Calibrated P75`)** | 22.41% (`P50`) | **$12,300,936** | **$4,224,186** | **$8,076,750** | **4.05%** | **-25.21% vs P50 / -30.37% vs Naive** |

### Robustness Highlights

- **3-Fold Expanding Backtest (`Jun – Aug 2024`):** Global LightGBM achieves **17.00% mean WAPE** vs **22.08%** for Seasonal Naive across folds (`16.65%`, `19.04%`, `15.30%`).
- **Conformal Calibration (`Split CQR`):** Validation-calibrated offsets (`q_80 = 8.088`, `q_opt = 13.323`) lift empirical 80% `[P10, P90]` coverage from **65.06% -> 80.53%** on Validation and from **59.81% -> 76.12%** on the Nov-Dec holiday Holdout.
- **Cost Sensitivity & Weather Forecast Noise:** Across `Conservative ($14/$7)`, `Base Case ($18/$6)`, and `Peak Surge ($24/$6)` regimes, savings vs `P50` range from **$1.97M to $7.28M**. Perturbing 24h weather inputs (`+/-1.5 C`, `+/-3.5 km/h` wind, `15%` rain flips over 5 Monte Carlo draws) shifts Holdout Newsvendor cost by only **+0.21%** (`$12.30M -> $12.33M`) while preserving **76.42%** coverage.

![Newsvendor Cost Comparison](reports/figures/newsvendor_cost_comparison.png)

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

1. **Streaming Ingestion & Governance:** DuckDB scans all 12 monthly TLC files (`660.92 MB`) directly on disk via `union_by_name=true`, dropping invalid timestamps, bad durations (`< 1` or `> 180` min), and unknown zone IDs (`41,169,720 -> 41,002,579` valid rows).
2. **DST Normalization & Panel Construction:** Local `America/New_York` hourly counts map onto a monotonic `8,784`-hour UTC grid (`2024` leap year) with zero-pickup hours filled explicitly (`0.67%`), yielding `263,520` Pandera-validated zone-hours across the Train-selected Top-30 zones (**79.65%** of Train citywide volume).
3. **Probabilistic Forecasting & Serving:** Five LightGBM models (`point`, `P10`, `P50`, `P75`, `P90`) are serialized into a compact `3.14 MB` Joblib bundle powering the FastAPI service (`/forecast`, `/optimize-capacity`, `/model-info`, `/health`) and Streamlit simulator.

---

## Key Engineering Decisions

- **Daylight Saving Time (`America/New_York` -> UTC):** Spring-Forward nonexistent `2024-03-10 02:00` pickups (`0` valid rows) are excluded; Fall-Back ambiguous `2024-11-03 01:00` pickups (`9,869` rows) are split 50/50 across `05:00 UTC` (EDT) and `06:00 UTC` (EST) so hour volume stays conserved without artificial double-hour spikes.
- **Strict Day-Ahead Anti-Leakage (`h = 24h`):** Every autoregressive lag (`lag_24h`, `lag_48h`, `lag_72h`, `lag_168h`, `lag_336h`), rolling window (`rolling_*_s24`, `same_hour_7d_mean_s24`), and daily target encoding (`zone_hour_te_s24`) uses `shift >= 24h` / past-date-only cumulative averages. Top-30 zones are frozen using Train (`< 2024-09-01`) demand only.
- **Monotonic Conformal Quantiles:** Raw LightGBM quantile curves undergo Split Conformalized Quantile Regression (`q_80` for `[P10, P90]`) plus one-sided residual calibration (`q_opt` for `P75`), followed by row-wise sorting (`0 <= P10 <= P50 <= P_opt <= P90`) to eliminate quantile crossing.
- **Evidently Seasonal Drift Monitoring:** Comparing Train (`165,570` rows) against Nov-Dec Holdout (`43,950` rows) flags **11 of 15** monitored signals (**73.33%**) above the `0.10` drift threshold, led by `temperature_2m` (`Wasserstein = 0.860`, mean `14.55 -> 5.74 C`) and `trip_count` holiday lift (`120.11 -> 131.89` trips/hr), motivating monthly recalibration.

---

## Project Structure

```text
project-003/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff lint + Pytest)
├── .streamlit/config.toml          # Dual GitHub Light / Dark dashboard theme
├── app/
│   ├── dashboard.py                # 4-tab Streamlit 1.68 simulator & monitor
│   └── data/                       # Compact tracked demo artifacts (<= 5 MB bundle)
├── configs/
│   └── config.yaml                 # Data URLs, splits, LightGBM & Newsvendor params
├── docs/
│   └── NYC_Demand_Forecasting_Case_Study.pdf
├── reports/
│   ├── data_quality_audit.json     # Raw-to-panel reconciliation & DST audit
│   ├── figures/                    # Static analytical PNG charts
│   └── metrics_summary.json        # Single source of truth for all metrics
├── src/
│   ├── api/main.py                 # FastAPI service (/forecast, /optimize-capacity)
│   ├── data/
│   │   ├── ingest.py               # NYC TLC 2024 + Open-Meteo downloader
│   │   └── validate.py             # DuckDB audit & Pandera panel schema checks
│   ├── features/build_panel.py     # DST-safe UTC panel & >=24h shifted features
│   ├── models/
│   │   ├── train_forecast.py       # Expanding CV, LightGBM, CQR, SHAP & MLflow
│   │   └── capacity_optimizer.py   # Newsvendor optimization & weather noise test
│   ├── monitoring/drift_report.py  # Evidently Jan-Aug vs Nov-Dec drift report
│   ├── reporting/build_figures.py  # Static PNG figure generator
│   └── utils/config.py             # Config & atomic JSON state helpers
├── tests/                          # 24+ unit, API, anti-leakage & UI tests
├── Dockerfile                      # Containerized FastAPI / Streamlit runtime
├── docker-compose.yml              # Multi-service API + Dashboard orchestration
├── Makefile                        # Reproducible pipeline, lint, and test targets
├── pyproject.toml                  # uv project & dependency specification
├── requirements.txt                # Lean runtime requirements for Streamlit Cloud
└── LICENSE                         # MIT License
```

---

## Quickstart

### Local Execution (`uv`)

```bash
# 1. Install environment dependencies (Python 3.12)
uv sync --all-groups

# 2. Download real 2024 NYC TLC Parquets & weather, audit, build panel, train, optimize, monitor
uv run python -m src.data.ingest
uv run python -m src.features.build_panel
uv run python -m src.data.validate
uv run python -m src.models.train_forecast
uv run python -m src.models.capacity_optimizer
uv run python -m src.monitoring.drift_report
uv run python -m src.reporting.build_figures

# 3. Launch API and interactive dashboard
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
uv run streamlit run app/dashboard.py
```

### Verification & Docker

```bash
# Code quality & automated test suite
uv run ruff check .
uv run pytest -v

# Run API + Streamlit stack via Docker Compose
docker compose up --build
```
