"""
Evalúa el modelo guardado por DVC (models/best_model.pkl) sobre el test set.
Muestra el acumulado mensual predicho vs real.
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

test = pd.read_csv("data/processed/test.csv")

META_COLS = ["dteday", "yr"]
TARGET    = "cnt"
FEATURES  = [c for c in test.columns if c not in META_COLS + [TARGET]]

X_test, y_test = test[FEATURES], test[TARGET]

model = joblib.load("models/best_model.pkl")
preds = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, preds))
mae  = mean_absolute_error(y_test, preds)
r2   = r2_score(y_test, preds)

print("=== Métricas globales (test) ===")
print(f"RMSE : {rmse:.0f} bicicletas/día")
print(f"MAE  : {mae:.0f}")
print(f"R²   : {r2:.4f}")

# Acumulado mensual: la métrica que el negocio entiende
monthly = test[["dteday", TARGET]].copy()
monthly["month"] = pd.to_datetime(monthly["dteday"]).dt.month
monthly["predicted"] = preds
summary = (
    monthly.groupby("month")
    .agg(actual=("cnt", "sum"), predicted=("predicted", "sum"))
    .assign(error_pct=lambda d: (abs(d["actual"] - d["predicted"]) / d["actual"] * 100).round(1))
    .reset_index()
)
summary.columns = ["Mes", "Actual (rentals)", "Predicho (rentals)", "Error %"]

print("\n=== Acumulado mensual ===")
print(summary.to_string(index=False))
