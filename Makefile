setup:
	uv sync

# --- DVC ---
pipeline:
	uv run dvc repro

dag:
	uv run dvc dag

params-diff:
	uv run dvc params diff

# --- MLflow ---
mlflow-ui:
	uv run mlflow ui

train:
	uv run python src/train.py

experiment:
	uv run python src/experiment.py

registry:
	uv run python src/register_model.py

evaluate:
	uv run python src/evaluate.py

# --- Evidently ---
monitor:
	uv run python src/monitor.py
	start reports/drift_report.html

# --- Demo completo ---
demo: pipeline evaluate registry monitor
