"""FastAPI serving endpoint contract and inference tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_and_model_info_endpoints() -> None:
    """GET /health and /model-info report loaded 35-feature bundle and Holdout metrics."""
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert h["feature_count"] == 35
    assert h["supported_zones"] == 30

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["alpha_opt"] == 0.75
    assert info["top_zones_count"] == 30
    assert info["holdout_optimization"]["savings_vs_p50_usd"] > 0


def test_forecast_endpoint_returns_monotonic_quantiles_and_shap() -> None:
    """POST /forecast returns calibrated monotonic quantiles and top-5 SHAP explanations."""
    payload = {
        "zone_id": 161,
        "target_hour_iso": "2024-11-15T18:00:00",
        "temperature_2m": 7.5,
        "rain": 0.8,
        "snowfall": 0.0,
        "wind_speed_10m": 14.0,
        "relative_humidity_2m": 78.0,
        "lag_24h": 420.0,
        "lag_168h": 465.0,
    }
    resp = client.post("/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["zone_id"] == 161
    assert 0.0 <= body["p10"] <= body["p50"] <= body["p_opt"] <= body["p90"]
    assert body["interval_width_80pct"] == round(body["p90"] - body["p10"], 2)
    assert len(body["top_shap_drivers"]) == 5


def test_forecast_endpoint_rejects_unmodeled_zone() -> None:
    """POST /forecast returns 422 when zone_id is outside Top-30 modeled zones."""
    resp = client.post(
        "/forecast",
        json={"zone_id": 1, "lag_24h": 10.0, "lag_168h": 12.0},
    )
    assert resp.status_code == 422


def test_optimize_capacity_endpoint() -> None:
    """POST /optimize-capacity computes exact alpha* and positive safety buffer."""
    resp = client.post(
        "/optimize-capacity",
        json={
            "p10": 120.0,
            "p50": 200.0,
            "p75": 240.0,
            "p90": 290.0,
            "underage_cost_usd": 18.0,
            "overage_cost_usd": 6.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["alpha_opt"] == 0.75
    assert body["recommended_capacity_units"] == 240.0
    assert body["safety_buffer_units"] == 40.0
