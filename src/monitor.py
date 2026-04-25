import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

reference = pd.read_csv("data/processed/train.csv")
current   = pd.read_csv("data/processed/production.csv")

META_COLS = ["dteday", "yr", "cnt"]
feature_cols = [c for c in reference.columns if c not in META_COLS]

report = Report([DataDriftPreset()])
result = report.run(
    reference_data=reference[feature_cols],
    current_data=current[feature_cols],
)
result.save_html("reports/drift_report.html")

d = result.dict()
metrics = d["metrics"]

drifted_count = int(metrics[0]["value"]["count"])
drift_detected = drifted_count > 0

print(f"Drift detectado : {drift_detected}")
print(f"Columnas con drift: {drifted_count} / {len(feature_cols)}")
print()

# Separar features de temperatura del resto para la narrativa
TEMP_COLS = {"temp_celsius", "atemp_celsius"}

temp_rows  = []
other_rows = []
for m in metrics[1:]:
    if "ValueDrift" not in m["metric_name"]:
        continue
    col     = m["config"]["column"]
    pval    = float(m["value"])
    drifted = pval < 0.05
    row = (col, pval, "<-- DRIFT SEVERO" if drifted else "OK")
    if col in TEMP_COLS:
        temp_rows.append(row)
    else:
        other_rows.append(row)

print("=== Temperatura (el bug de API) ===")
print(f"{'Columna':<20} {'p-valor':<12} {'Resultado'}")
print("-" * 46)
for col, pval, flag in temp_rows:
    print(f"{col:<20} {pval:<12.4f} {flag}")

print()
print("=== Resto de features ===")
print(f"{'Columna':<20} {'p-valor':<12} {'Resultado'}")
print("-" * 46)
for col, pval, flag in other_rows:
    print(f"{col:<20} {pval:<12.4f} {flag}")

print()
print("Reporte guardado en reports/drift_report.html")
