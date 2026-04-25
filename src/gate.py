"""
Gate de inferencia: valida que los datos nuevos no tienen drift critico
antes de permitir que el pipeline genere predicciones.

Si temp_celsius o atemp_celsius tienen drift severo → sys.exit(1)
El stage 'predict' de DVC nunca corre si este script falla.
"""
import sys
import pandas as pd
from datetime import datetime
from evidently import Report
from evidently.presets import DataDriftPreset

CRITICAL_FEATURES = ["temp_celsius", "atemp_celsius"]
DRIFT_THRESHOLD   = 0.05

reference = pd.read_csv("data/processed/train.csv")
current   = pd.read_csv("data/processed/production.csv")

META_COLS    = ["dteday", "yr", "cnt"]
feature_cols = [c for c in reference.columns if c not in META_COLS]

report = Report([DataDriftPreset()])
result = report.run(
    reference_data=reference[feature_cols],
    current_data=current[feature_cols],
)

d       = result.dict()
metrics = d["metrics"]

# Extraer p-valor por columna
drift_by_col = {}
for m in metrics[1:]:
    if "ValueDrift" in m["metric_name"]:
        drift_by_col[m["config"]["column"]] = float(m["value"])

print("=== Gate de inferencia ===")
print(f"{'Feature':<20} {'p-valor':<12} {'Estado'}")
print("-" * 44)

critical_failures = []
for col in feature_cols:
    pval   = drift_by_col.get(col, 1.0)
    drifted = pval < DRIFT_THRESHOLD
    is_critical = col in CRITICAL_FEATURES and drifted
    status = "FALLO CRITICO" if is_critical else ("drift" if drifted else "OK")
    print(f"{col:<20} {pval:<12.4f} {status}")
    if is_critical:
        critical_failures.append((col, pval))

print()

if critical_failures:
    print("ERROR: Drift critico detectado en features de temperatura.")
    print("       El modelo fue entrenado con Celsius.")
    print("       Los datos nuevos parecen estar en Fahrenheit.")
    print()
    for col, pval in critical_failures:
        print(f"  {col}: p={pval:.4f} (umbral={DRIFT_THRESHOLD})")
    print()
    print("Accion: revisar el proveedor de datos antes de generar predicciones.")
    sys.exit(1)

# Si llega hasta aca, los datos son seguros
print("Gate superado. Datos validados para inferencia.")
with open("data/processed/gate.ok", "w") as f:
    f.write(datetime.now().isoformat())
