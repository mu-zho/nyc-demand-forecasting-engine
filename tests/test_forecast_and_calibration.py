"""Probabilistic forecasting, conformal calibration, and bundle size tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.train_forecast import (
    apply_calibrated_quantiles,
    compute_pinball_loss,
    compute_wape,
    fit_conformal_offsets,
)
from src.utils.config import load_metrics_summary, resolve_path


def test_compute_wape_and_pinball_loss_exact_values() -> None:
    """Verify WAPE and asymmetric Pinball loss calculations match exact formulas."""
    y = np.array([100.0, 200.0])
    y_hat = np.array([90.0, 220.0])
    # |10| + |20| = 30 over sum(y)=300 -> 10.0%
    assert compute_wape(y, y_hat) == pytest.approx(10.0)

    # For alpha=0.75: error1 = +10 -> 0.75*10 = 7.5; error2 = -20 -> 0.25*20 = 5.0; mean = 6.25
    assert compute_pinball_loss(y, y_hat, alpha=0.75) == pytest.approx(6.25)


def test_conformal_calibration_lifts_undercovered_intervals() -> None:
    """Split CQR must widen narrow validation intervals toward target 80% coverage."""
    rng = np.random.default_rng(42)
    y_val = 100.0 + rng.normal(0.0, 20.0, size=1000)
    p10_raw = np.full(1000, 95.0)
    p_opt_raw = np.full(1000, 102.0)
    p90_raw = np.full(1000, 105.0)

    offsets = fit_conformal_offsets(y_val, p10_raw, p_opt_raw, p90_raw, alpha_opt=0.75, target_cov=0.80)
    assert offsets["q_80"] > 5.0

    p10_c, _, _, p90_c = apply_calibrated_quantiles(p10_raw, np.full(1000, 100.0), p_opt_raw, p90_raw, offsets)
    cov = float(np.mean((y_val >= p10_c) & (y_val <= p90_c)))
    assert cov >= 0.78


def test_apply_calibrated_quantiles_enforces_nonnegativity_and_monotonicity() -> None:
    """Calibrated quantile outputs must be non-negative and satisfy P10 <= P50 <= P_opt <= P90."""
    p10_raw = np.array([5.0, 80.0])
    p50_raw = np.array([-2.0, 60.0])
    p_opt_raw = np.array([4.0, 75.0])
    p90_raw = np.array([3.0, 70.0])
    offsets = {"q_80": 4.0, "q_opt": 6.0}

    p10, p50, p_opt, p90 = apply_calibrated_quantiles(p10_raw, p50_raw, p_opt_raw, p90_raw, offsets)
    assert np.all(p10 >= 0.0)
    assert np.all(p10 <= p50)
    assert np.all(p50 <= p_opt)
    assert np.all(p_opt <= p90)


def test_model_bundle_is_lightweight_and_beats_naive_on_holdout() -> None:
    """Tracked Joblib bundle must stay <= 5 MB and LightGBM must outperform Seasonal Naive."""
    bundle_path = resolve_path("app/data/forecast_bundle.joblib")
    assert bundle_path.exists()
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    assert size_mb <= 5.0

    metrics = load_metrics_summary()
    holdout = metrics["forecasting"]["holdout_test"]
    assert holdout["lightgbm_point"]["wape_pct"] < holdout["seasonal_naive"]["wape_pct"]
    assert (
        holdout["lightgbm_quantile_calibrated"]["calibrated_80pct_coverage_pct"]
        > holdout["lightgbm_quantile_calibrated"]["raw_80pct_coverage_pct"]
    )
