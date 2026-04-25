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

evaluate:
	uv run python src/evaluate.py

# --- App ---
app:
	uv run streamlit run src/app.py

# --- Demo completo ---
demo: pipeline evaluate
	start reports/drift_report.html
