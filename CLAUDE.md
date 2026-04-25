# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Demo MLOps en vivo para FLISOL 2026. El objetivo es mostrar DVC, MLflow y Evidently resolviendo un problema real: un bug silencioso de producción donde un proveedor cambió la API de Celsius a Fahrenheit sin avisar. La narrativa importa tanto como el código.

## Commands

```bash
# Setup
uv sync

# Pipeline completo (DVC): prepare → train → monitor → register
uv run dvc repro

# Ver el grafo del pipeline
uv run dvc dag

# Ver qué parámetros cambiaron entre corridas
uv run dvc params diff

# Entrenar 3 modelos base (linear, RF, XGBoost) con MLflow tracking
uv run python src/train.py

# Grid search de 27 combinaciones de XGBoost → MLflow UI
uv run python src/experiment.py

# Abrir MLflow UI
uv run mlflow ui        # → http://localhost:5000

# Evaluar modelo en test set
uv run python src/evaluate.py

# App interactiva con gate de drift + predicciones
uv run streamlit run src/app.py   # → http://localhost:8501

# Demo completo: pipeline + evaluate + abre drift_report.html
make demo

# App por separado (segunda terminal)
make app
```

## Architecture

El pipeline DVC tiene dos ramas independientes desde `prepare`:

```
data/raw/hour.csv
       │
    prepare            ← params: prepare.feature_set
       ├── train.csv
       ├── test.csv
       └── production.csv
            ├── train  ← params: xgboost, random_forest
            │     └── models/best_model.pkl
            │              └── register → models/registered.txt
            │                       (MLflow Registry: Production)
            └── monitor
                  └── reports/drift_report.html
```

`train` y `monitor` no se bloquean entre sí — DVC los puede correr en paralelo.

La app (`src/app.py`) vive fuera del pipeline DVC: carga el modelo desde el MLflow Registry
y corre el gate de drift de forma interactiva cuando el usuario sube un CSV.

## Data flow

- `hour.csv` (17 379 filas horarias) → `prepare.py` → agrega a nivel diario (730 días)
- `yr=0` (año 1) → `train.csv` (80% cronológico) + `test.csv` (20% final)
- `yr=1` (año 2) → `production.csv` con temperatura convertida a Fahrenheit (el bug)
- `models/best_model.pkl` es el modelo ganador guardado por DVC; MLflow guarda todos los runs en `mlruns/`
- `register_model.py` promueve el mejor run a `Production` en el Registry y escribe `models/registered.txt`

## Key parameters (params.yaml)

- `prepare.feature_set: basic | temporal` — controla qué features genera `prepare.py`
  - `basic`: temp, hum, windspeed, season, mnth, weekday, holiday, workingday
  - `temporal`: basic + codificación cíclica sin/cos de mes y día de semana
  - Cambiar este param invalida `prepare` **y** `train` en DVC
- `xgboost.*` / `random_forest.*` — solo invalidan `train`, `prepare` queda cacheado

## Feature columns vs meta columns

Los CSVs procesados tienen tres tipos de columnas:
- **Features** (`FEATURES`): columnas usadas como input del modelo — detectadas automáticamente excluyendo `META_COLS` y `cnt`
- **Meta** (`META_COLS = ["dteday", "yr"]`): solo para trazabilidad y agregación mensual
- **Target** (`cnt`): total de bicicletas rentadas en el día

`src/train.py`, `src/evaluate.py` y `src/monitor.py` derivan `FEATURES` dinámicamente desde las columnas del CSV, por lo que son compatibles con ambos `feature_set`.

## MLflow experiment structure

- Experimento: `"bike-sharing-demand"`
- `src/train.py` genera 3 runs: `baseline-linear`, `random-forest`, `xgboost`
- `src/experiment.py` genera 27 runs: `xgb-n{n}-d{depth}-lr{lr}`
- Cada run loguea: `rmse`, `mae`, `r2`, params, modelo serializado, y CSV de acumulado mensual como artefacto
- `src/register_model.py` busca el run con menor RMSE y lo promueve a `Production` en el Registry

## App interactiva (src/app.py)

Gate de inferencia visual con Streamlit:
- Sidebar: muestra modelo activo (versión, stage, RMSE/MAE/R² desde MLflow Registry)
- Upload CSV → Evidently compara contra `train.csv` como referencia
- Si hay drift en `temp_celsius` o `atemp_celsius` → banner rojo, predicciones bloqueadas, alerta de email
- Si no hay drift → predicciones con gráfico y métricas

Archivos de prueba para la demo:
- `data/processed/test.csv` → sin drift, predice normal
- `data/processed/production.csv` → drift severo (Fahrenheit)

Email: configurar `.env` (ver `.env.example`). Sin `.env`, muestra preview del email.

## Evidently drift detection

`src/monitor.py` compara `train.csv` (Celsius) vs `production.csv` (Fahrenheit).
- `temp_celsius` y `atemp_celsius` → p-valor 0.0000, drift severo (el bug plantado)
- `mnth` y `season` muestran drift por diferencia de ventana temporal (año 1 = 80%, año 2 = 100%) — esto es esperado y explicable en la demo
- `windspeed`, `weekday`, `holiday`, `workingday` → sin drift

## Windows considerations

- Usar rutas relativas en scripts (no `/tmp`) — el repo corre en Windows con bash/uv
- Los prints en consola usan solo ASCII (sin `←`, `–`, `°`) por el encoding cp1252 del terminal
- `make demo` usa `start` (no `open`) para abrir el HTML en Windows
