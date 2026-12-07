"""Streamlit smoke test, PDF validation, Single-Source-of-Truth, and repo hygiene tests."""

from __future__ import annotations

import re
import subprocess
import sys

from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.utils.config import load_metrics_summary, resolve_path


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    """AppTest must render app/dashboard.py cleanly with 4 tabs and metrics."""
    at = AppTest.from_file(str(resolve_path("app/dashboard.py")), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 4


def test_case_study_pdf_has_exact_nine_pages_and_no_cliche_copy() -> None:
    """Verify docs/NYC_Demand_Forecasting_Case_Study.pdf has 9 slides and clean text."""
    pdf_path = resolve_path("docs/NYC_Demand_Forecasting_Case_Study.pdf")
    assert pdf_path.exists()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 9

    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "41,002,579" in full_text
    assert "76.12%" in full_text
    assert "\u2014" not in full_text
    for banned in ("seamless", "leverage", "cutting-edge", "end-to-end"):
        assert banned not in full_text.lower()


def test_single_source_of_truth_parity_between_json_and_readme() -> None:
    """Metrics reported in README.md must match reports/metrics_summary.json exactly."""
    metrics = load_metrics_summary()
    readme_text = resolve_path("README.md").read_text(encoding="utf-8")

    fc = metrics["forecasting"]
    opt = metrics["optimization"]
    mon = metrics["monitoring"]

    expected_tokens = [
        f"{fc['holdout_test']['lightgbm_point']['wape_pct']:.2f}%",
        f"{fc['holdout_test']['seasonal_naive']['wape_pct']:.2f}%",
        f"{fc['holdout_test']['lightgbm_quantile_calibrated']['calibrated_80pct_coverage_pct']:.2f}%",
        f"${int(opt['holdout_policies']['newsvendor_p_opt']['total_cost_usd']):,}",
        f"${int(opt['holdout_policies']['point_p50']['total_cost_usd']):,}",
        f"{opt['savings_vs_p50_pct']:.2f}%",
        f"{opt['savings_vs_naive_pct']:.2f}%",
        f"**{mon['drifted_columns_count']} of {mon['monitored_columns']}**",
        f"{mon['drift_share_pct']:.2f}%",
    ]
    for token in expected_tokens:
        assert token in readme_text, f"Expected metric token '{token}' missing from README.md"

    # Must match Python 3.12 badge & Live Demo URL placement
    assert "Python-3.12" in readme_text
    assert "https://nyc-demand-forecasting-engine.streamlit.app/" in readme_text
    assert "evidently_drift_report.html)" not in readme_text


def test_readme_copy_hygiene_has_no_em_dashes_or_cliches() -> None:
    """README copy must avoid em dashes and generic boilerplate wording."""
    readme_text = resolve_path("README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme_text
    for banned in (
        "seamless",
        "robust",
        "leverage",
        "unlock",
        "cutting-edge",
        "end-to-end",
        "production-grade",
        "actionable insights",
    ):
        assert not re.search(rf"\b{re.escape(banned)}\b", readme_text, flags=re.IGNORECASE), (
            f"Found disallowed cliché '{banned}' in README.md"
        )


def test_repo_hygiene_no_pdf_generator_script_or_reportlab() -> None:
    """Temporary PDF generator script, reportlab dep, and agent folders must be absent."""
    assert not resolve_path("_build_pdf_tmp.py").exists()
    assert not resolve_path(".agents").exists()
    assert not resolve_path("DESIGN.md").exists()

    pyproject_text = resolve_path("pyproject.toml").read_text(encoding="utf-8").lower()
    assert "reportlab" not in pyproject_text


def test_dashboard_runtime_imports_stay_decoupled_from_training_deps() -> None:
    """Importing capacity optimizer for Streamlit UI must not eagerly load training packages."""
    code = (
        "import sys, src.models.capacity_optimizer; "
        "heavy = {'polars', 'duckdb', 'pandera', 'mlflow'} & set(sys.modules); "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(resolve_path(".")),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
