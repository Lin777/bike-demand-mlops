# bike-mlops — FLISOL 2026

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **"Entrenamos un modelo para predecir demanda de bicicletas usando temperaturas en Celsius.
> Un día el proveedor de datos cambió su API y empezó a mandar temperaturas en Fahrenheit.
> El modelo no lanzó ningún error — simplemente empezó a predecir basura.
> Evidently fue el único que levantó la mano."**

Demo en vivo de la charla _"De la Teoría al Mundo Real"_ — FLISOL 2026.  
Pipeline MLOps completo con DVC, MLflow y Evidently, corriendo 100% en local.

---

## Stack

| Herramienta | Rol |
|---|---|
| `uv` | Gestión de dependencias y entorno virtual |
| `DVC` | Versionado de datos y pipeline con caché inteligente |
| `MLflow` | Tracking de experimentos, comparación y Model Registry |
| `Evidently` | Detección de data drift |
| `scikit-learn` + `xgboost` | Modelos de regresión |

**Dataset:** [Bike Sharing Dataset (UCI)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)  
17 379 registros horarios → agregados a nivel diario (730 días).  
**Target:** total de bicicletas rentadas por día, reportado como acumulado mensual.

---

## Setup

```bash
git clone https://github.com/tu-usuario/bike-mlops
cd bike-mlops
uv sync
```

Descargá `hour.csv` del [UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
y colocalo en `data/raw/hour.csv`. Luego:

```bash
dvc init
dvc repro
```

El pipeline genera automáticamente `train.csv`, `test.csv`, `production.csv` y `reports/drift_report.html`.

---

## Demo — 3 momentos en menos de 5 minutos

### 1. DVC — el pipeline inteligente

```bash
dvc repro
```

```
Running stage 'prepare'...   Feature set : basic (9 features)
                              Train: 292 dias | Test: 73 dias | Produccion: 366 dias
                              Rango temp TRAIN : 2.4 - 34.8 C
                              Rango temp PROD  : 39.9 - 95.6 F  <-- BUG

Running stage 'train'...     baseline-linear: RMSE=967
                              random-forest  : RMSE=949
                              xgboost        : RMSE=834  ← mejor

Running stage 'monitor'...   Drift detectado: True
                              Columnas con drift: 5 / 9
```

**El momento clave de DVC — caché en acción:**

```bash
# Cambiar solo los hiperparámetros en params.yaml (n_estimators: 100 → 200)
dvc repro
```

```
Stage 'prepare' didn't change, skipping    ← los datos no cambiaron, no se reprocesan
Running stage 'train'...                   ← solo lo que cambió vuelve a correr
```

```bash
# Ahora cambiar el feature set (basic → temporal)
dvc repro
```

```
Running stage 'prepare'...                 ← los features cambiaron, todo se recalcula
Running stage 'train'...
```

```bash
# Ver el grafo del pipeline
dvc dag

# Ver exactamente qué parámetros cambiaron
dvc params diff
```

`basic` usa temperatura, humedad, viento, temporada, mes y día de semana.  
`temporal` agrega codificación cíclica sin/cos, para que el modelo entienda
que diciembre y enero son adyacentes, no extremos opuestos del año.

---

### 2. MLflow — experimentación y comparación

```bash
# 3 modelos base
uv run python src/train.py

# Grid search: 27 combinaciones de XGBoost
uv run python src/experiment.py

# Abrir la UI
mlflow ui    # → http://localhost:5000
```

En la UI podés:
- Ordenar todos los runs por `rmse` con un click
- Filtrar por `feature_set=basic` vs `temporal`
- Comparar curvas de cualquier par de runs
- Ver el acumulado mensual predicho vs real (artefacto CSV por run)

```bash
# Promover el mejor modelo al Registry
uv run python src/register_model.py
```

```
Mejor run: 0844ec84... | RMSE: 834.23
Modelo v1 promovido a Staging
Modelo v1 promovido a Production
```

**Acumulado mensual (XGBoost sobre test set):**

| Mes | Actual (rentals) | Predicho | Error % |
|-----|-----------------|----------|---------|
| Oct | 43 989          | 41 214   | 6.3%    |
| Nov | 102 167         | 97 811   | 4.3%    |
| Dic | 87 323          | 83 757   | 4.1%    |

> **¿Hasta cuándo podemos predecir?**
> El modelo usa temperatura como feature. Para pronósticos futuros necesitás
> forecasts meteorológicos, confiables hasta ~2 semanas. Más allá, usás
> promedios históricos por mes — la estacionalidad ya está capturada en el modelo.

---

### 3. Evidently — el bug de Fahrenheit

```bash
uv run python src/monitor.py
```

```
Drift detectado : True
Columnas con drift: 5 / 9

=== Temperatura (el bug de API) ===
Columna              p-valor      Resultado
----------------------------------------------
temp_celsius         0.0000       <-- DRIFT SEVERO
atemp_celsius        0.0000       <-- DRIFT SEVERO

=== Resto de features ===
Columna              p-valor      Resultado
----------------------------------------------
hum                  0.0256       <-- DRIFT SEVERO
windspeed            0.0820       OK
mnth                 0.0000       <-- DRIFT SEVERO
season               0.0000       <-- DRIFT SEVERO
weekday              1.0000       OK
holiday              0.6347       OK
workingday           0.8844       OK
```

`temp_celsius` y `atemp_celsius` muestran p-valor exactamente 0.
El rango de entrenamiento era 2–35 °C. El rango de producción es 40–96 °F.
Son distribuciones completamente separadas — imposible de confundir con ruido.

`mnth` y `season` también muestran drift, pero por razón diferente: el test set
de entrenamiento cubre solo los últimos 3 meses del año 1, mientras que producción
cubre los 12 meses del año 2. Esto es variación temporal esperada, no un bug.

**La historia:** el modelo no explotó. Siguió prediciendo números. Simplemente
eran números absurdos. Evidently fue el único que levantó la mano.

Abrí el reporte interactivo:
```bash
start reports/drift_report.html   # Windows
open  reports/drift_report.html   # macOS
```

---

## Estructura

```
bike-mlops/
├── data/
│   ├── raw/              # hour.csv del UCI (versionado con DVC)
│   └── processed/        # train / test / production (generados por dvc repro)
├── models/
│   └── best_model.pkl    # mejor modelo, output del stage train
├── reports/
│   └── drift_report.html # reporte Evidently (output del stage monitor)
├── src/
│   ├── prepare.py        # agrega hora→día, feature_set, convierte Fahrenheit
│   ├── train.py          # 3 modelos + MLflow tracking + acumulado mensual
│   ├── experiment.py     # grid search 27 runs de XGBoost
│   ├── evaluate.py       # métricas del modelo en Production
│   ├── register_model.py # promueve el mejor run al Model Registry
│   └── monitor.py        # drift report con Evidently
├── dvc.yaml              # pipeline: prepare → train | monitor
├── params.yaml           # feature_set, hiperparámetros de modelos
├── pyproject.toml
└── Makefile
```

---

## Licencia

MIT
