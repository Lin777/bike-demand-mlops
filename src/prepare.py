import pandas as pd
import numpy as np
import yaml
from pathlib import Path


params = yaml.safe_load(open("params.yaml"))
feature_set = params["prepare"]["feature_set"]

df = pd.read_csv("data/raw/hour.csv")

# Desnormalizar temperatura a Celsius
df["temp_celsius"]  = df["temp"]  * 41
df["atemp_celsius"] = df["atemp"] * 50

# Agregar hora → día (target: total de rentals por día)
daily = (
    df.groupby(["dteday", "yr", "mnth", "weekday", "season", "holiday", "workingday"])
    .agg(
        cnt          = ("cnt",          "sum"),
        temp_celsius = ("temp_celsius", "mean"),
        atemp_celsius= ("atemp_celsius","mean"),
        hum          = ("hum",          "mean"),
        windspeed    = ("windspeed",    "mean"),
    )
    .reset_index()
    .sort_values("dteday")
    .reset_index(drop=True)
)

BASIC_FEATURES = [
    "temp_celsius", "atemp_celsius", "hum", "windspeed",
    "season", "mnth", "weekday", "holiday", "workingday",
]
META_COLS = ["dteday", "yr"]   # mnth va solo en FEATURES, no duplicado
TARGET = "cnt"

if feature_set == "temporal":
    # Codificación cíclica: le dice al modelo que enero y diciembre son adyacentes
    daily["month_sin"]   = np.sin(2 * np.pi * daily["mnth"]    / 12)
    daily["month_cos"]   = np.cos(2 * np.pi * daily["mnth"]    / 12)
    daily["weekday_sin"] = np.sin(2 * np.pi * daily["weekday"] / 7)
    daily["weekday_cos"] = np.cos(2 * np.pi * daily["weekday"] / 7)
    FEATURES = BASIC_FEATURES + ["month_sin", "month_cos", "weekday_sin", "weekday_cos"]
else:
    FEATURES = BASIC_FEATURES

ALL_COLS = FEATURES + META_COLS + [TARGET]

# Split temporal: año 0 → train/test, año 1 → producción
yr0 = daily[daily["yr"] == 0][ALL_COLS].reset_index(drop=True)
yr1 = daily[daily["yr"] == 1][ALL_COLS].copy().reset_index(drop=True)

# Split cronológico (no shuffle — datos de tiempo)
split = int(len(yr0) * 0.8)
train = yr0.iloc[:split]
test  = yr0.iloc[split:]

# Bug de API: el proveedor de año 2 cambió unidades a Fahrenheit sin avisar
yr1["temp_celsius"]  = yr1["temp_celsius"]  * 9 / 5 + 32
yr1["atemp_celsius"] = yr1["atemp_celsius"] * 9 / 5 + 32
production = yr1.copy()

Path("data/processed").mkdir(parents=True, exist_ok=True)

train.to_csv("data/processed/train.csv",      index=False)
test.to_csv( "data/processed/test.csv",       index=False)
production.to_csv("data/processed/production.csv", index=False)

print(f"Feature set : {feature_set} ({len(FEATURES)} features)")
print(f"Train       : {len(train)} dias | Test: {len(test)} dias | Produccion: {len(production)} dias")
print(f"Rango temp TRAIN : {train['temp_celsius'].min():.1f} - {train['temp_celsius'].max():.1f} C")
print(f"Rango temp PROD  : {production['temp_celsius'].min():.1f} - {production['temp_celsius'].max():.1f} F  <-- BUG")
