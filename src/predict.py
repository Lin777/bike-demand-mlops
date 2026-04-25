"""
Inferencia sobre datos de produccion.
Solo corre si gate.py paso (gate.ok existe y DVC lo valido).
"""
import joblib
import pandas as pd
import numpy as np

model = joblib.load("models/best_model.pkl")

production = pd.read_csv("data/processed/production.csv")

META_COLS = ["dteday", "yr", "cnt"]
FEATURES  = [c for c in production.columns if c not in META_COLS]

preds = model.predict(production[FEATURES])

output = production[["dteday"]].copy()
output["predicted_rentals"] = np.round(preds).astype(int)

# Acumulado mensual predicho
output["month"] = pd.to_datetime(output["dteday"]).dt.month
monthly = (
    output.groupby("month")["predicted_rentals"]
    .sum()
    .reset_index()
    .rename(columns={"predicted_rentals": "total_predicho"})
)

output.to_csv("data/processed/predictions.csv", index=False)

print("=== Predicciones generadas ===")
print(f"Dias procesados : {len(output)}")
print(f"Rango predicciones: {preds.min():.0f} - {preds.max():.0f} rentals/dia")
print()
print("Acumulado mensual predicho:")
print(monthly.to_string(index=False))
print()
print("Guardado en data/processed/predictions.csv")
