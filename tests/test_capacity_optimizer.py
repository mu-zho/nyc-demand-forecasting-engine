"""Exact Newsvendor fleet capacity optimization tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.capacity_optimizer import (
    compute_optimal_quantile,
    evaluate_newsvendor_allocation,
    interpolate_quantile_capacity,
)
from src.utils.config import load_metrics_summary


def test_compute_optimal_quantile_fractile_and_validation() -> None:
    """Verify alpha* = c_u / (c_u + c_o) and positive cost guards."""
    assert compute_optimal_quantile(18.0, 6.0) == pytest.approx(0.75)
    assert compute_optimal_quantile(14.0, 7.0) == pytest.approx(2.0 / 3.0)
    assert compute_optimal_quantile(24.0, 6.0) == pytest.approx(0.80)

    with pytest.raises(ValueError):
        compute_optimal_quantile(0.0, 6.0)
    with pytest.raises(ValueError):
        compute_optimal_quantile(18.0, -1.0)


def test_evaluate_newsvendor_allocation_dollar_accounting() -> None:
    """Verify exact underage and overage dollar totals and demand-unmet percentages."""
    y = np.array([100.0, 40.0])
    cap = np.array([80.0, 50.0])
    # Hour 1: 20 unmet * $18 = $360; Hour 2: 10 excess * $6 = $60 -> Total = $420
    res = evaluate_newsvendor_allocation(y, cap, underage_cost=18.0, overage_cost=6.0)
    assert res["unmet_trips"] == 20
    assert res["excess_capacity_units"] == 10
    assert res["underage_cost_total_usd"] == pytest.approx(360.0)
    assert res["overage_cost_total_usd"] == pytest.approx(60.0)
    assert res["total_cost_usd"] == pytest.approx(420.0)
    assert res["unmet_demand_rate_pct"] == pytest.approx(20.0 / 140.0 * 100.0, abs=0.01)


def test_interpolate_quantile_capacity_piecewise_linearity() -> None:
    """Verify piecewise linear quantile lookup handles anchors and midpoint targets."""
    p10 = np.array([20.0])
    p50 = np.array([60.0])
    p75 = np.array([80.0])
    p90 = np.array([110.0])

    assert interpolate_quantile_capacity(p10, p50, p75, p90, 0.75)[0] == pytest.approx(80.0)
    assert interpolate_quantile_capacity(p10, p50, p75, p90, 0.625)[0] == pytest.approx(70.0)
    # Tail extrapolation using segment slopes: p10 - 0.05*(40/0.4) = 15.0; p90 + 0.05*(30/0.15) = 120.0
    assert interpolate_quantile_capacity(p10, p50, p75, p90, 0.05)[0] == pytest.approx(15.0)
    assert interpolate_quantile_capacity(p10, p50, p75, p90, 0.95)[0] == pytest.approx(120.0)


def test_holdout_newsvendor_beats_p50_and_naive_on_cost_and_unmet_rate() -> None:
    """Newsvendor P_opt must deliver positive Holdout dollar savings over P50 and Naive."""
    metrics = load_metrics_summary()
    opt = metrics["optimization"]
    assert opt["savings_vs_p50_usd"] > 0.0
    assert opt["savings_vs_naive_usd"] > 0.0
    assert (
        opt["holdout_policies"]["newsvendor_p_opt"]["unmet_demand_rate_pct"]
        < opt["holdout_policies"]["point_p50"]["unmet_demand_rate_pct"]
    )
