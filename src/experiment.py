"""
Hyperparameter sweep para MLflow — demuestra el poder de comparación de runs.

Corre 27 combinaciones de XGBoost y las registra todas en la UI.
Luego se puede ordenar por RMSE, filtrar, comparar — eso es MLflow.

Uso: uv run python src/experiment.py
"""
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import yaml
from itertools import product
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mlflow.set_experiment("bike-sharing-demand")

train = pd.read_csv("data/processed/train.csv")
test  = pd.read_csv("data/processed/test.csv")

META_COLS = ["dteday", "mnth", "yr"]
TARGET    = "cnt"
FEATURES  = [c for c in train.columns if c not in META_COLS + [TARGET]]

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

params_base = yaml.safe_load(open("params.yaml"))
feature_set = params_base["prepare"]["feature_set"]

# Grid de hiperparámetros
N_ESTIMATORS   = [50, 100, 200]
MAX_DEPTH      = [3, 6, 9]
LEARNING_RATES = [0.05, 0.1, 0.3]

total = len(N_ESTIMATORS) * len(MAX_DEPTH) * len(LEARNING_RATES)
print(f"Corriendo {total} experimentos en MLflow...\n")

best_rmse = float("inf")
best_params = None

for i, (n_est, depth, lr) in enumerate(product(N_ESTIMATORS, MAX_DEPTH, LEARNING_RATES), 1):
    run_name = f"xgb-n{n_est}-d{depth}-lr{lr}"
    with mlflow.start_run(run_name=run_name):
        run_params = {
            "n_estimators":  n_est,
            "max_depth":     depth,
            "learning_rate": lr,
            "random_state":  42,
            "feature_set":   feature_set,
        }
        mlflow.log_params(run_params)

        model = XGBRegressor(
            n_estimators=n_est,
            max_depth=depth,
            learning_rate=lr,
            random_state=42,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae  = mean_absolute_error(y_test, preds)
        r2   = r2_score(y_test, preds)
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})

        marker = " ← mejor hasta ahora" if rmse < best_rmse else ""
        if rmse < best_rmse:
            best_rmse   = rmse
            best_params = run_params

        print(f"[{i:02d}/{total}] {run_name}: RMSE={rmse:.0f}{marker}")

print(f"\nMejor combinación encontrada:")
for k, v in best_params.items():
    print(f"  {k}: {v}")
print(f"  RMSE: {best_rmse:.0f} bicicletas/día")
print("\nAbrí MLflow UI para comparar todos los runs:")
print("  mlflow ui  →  http://localhost:5000")
