.PHONY: setup ingest panel validate train optimize drift figures api dashboard lint test

setup:
	uv sync --all-groups

ingest:
	uv run python -m src.data.ingest

panel:
	uv run python -m src.features.build_panel

validate:
	uv run python -m src.data.validate

train:
	uv run python -m src.models.train_forecast

optimize:
	uv run python -m src.models.capacity_optimizer

drift:
	uv run python -m src.monitoring.drift_report

figures:
	uv run python -m src.reporting.build_figures

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	uv run streamlit run app/dashboard.py

lint:
	uv run ruff check .

test:
	uv run pytest -v
