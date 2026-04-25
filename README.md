# Demo — FLISOL 2026

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **"Entrenamos un modelo para predecir demanda de bicicletas usando temperaturas en Celsius.  
> Un día el proveedor de datos cambió su API y empezó a mandar temperaturas en Fahrenheit.  
> El modelo no lanzó ningún error — simplemente empezó a predecir basura.  
> Evidently fue el único que levantó la mano."**

Demo en vivo de la charla:  
**"Problemas Reales en Data Science: y las herramientas open source que lo resuelven" — FLISOL 2026**

Pipeline MLOps completo con **DVC + MLflow + Evidently + Streamlit**, ejecutable 100% en local.

---

## 🧰 Stack

| Herramienta | Rol |
|---|---|
| `uv` | Gestión de dependencias |
| `DVC` | Pipeline reproducible + caché inteligente |
| `MLflow` | Tracking de experimentos + Model Registry |
| `Evidently` | Detección de data drift |
| `Streamlit` | App interactiva con gate visual de inferencia |
| `scikit-learn` + `xgboost` | Modelos de regresión |

**Dataset:** Bike Sharing Dataset (UCI)  
**Objetivo:** predecir demanda diaria de bicicletas

---

## ⚙️ Setup

```bash
git clone https://github.com/tu-usuario/bike-mlops
cd bike-mlops
uv sync
```

> ⚠️ Este repositorio ya incluye configuración de DVC.  
> No es necesario ejecutar `dvc init`.

---

## ▶️ Cómo correr

### 1. Pipeline completo

```bash
uv run dvc repro
```

Ejecuta en orden:

| Stage | Qué hace | Output |
|---|---|---|
| `prepare` | Feature engineering desde `hour.csv` | `data/processed/*.csv` |
| `train` | Entrena 3 modelos, loguea runs en MLflow | `models/best_model.pkl` |
| `monitor` | Reporte de drift con Evidently | `reports/drift_report.html` |
| `register` | Promueve el mejor run al Model Registry | `models/registered.txt` |

### 2. App interactiva

En una segunda terminal:

```bash
uv run streamlit run src/app.py   # → http://localhost:8501
```

La app carga el modelo desde el **MLflow Registry** (stage `Production`) y muestra en el sidebar versión, RMSE, MAE y R².

### O todo de una sola vez

```bash
make demo   # pipeline + evaluate + abre drift_report.html
make app    # abre la app en el navegador (segunda terminal)
```

---

## 🖥️ Demo en vivo — los dos escenarios

Con la app corriendo, subir:

| Archivo | Resultado |
|---|---|
| `data/processed/test.csv` | Gate en verde → predicciones con gráfico |
| `data/processed/production.csv` | Gate en rojo → bloqueado + alerta |

**Con datos normales:**

```
temp_celsius    p-valor: 0.412   OK
atemp_celsius   p-valor: 0.387   OK
...
Gate superado. Generando predicciones.
```

**Con datos con drift (Fahrenheit):**

```
temp_celsius    p-valor: 0.000000   CRITICO
atemp_celsius   p-valor: 0.000000   CRITICO

PREDICCIONES BLOQUEADAS
El modelo fue entrenado con Celsius.
Los datos entrantes parecen estar en Fahrenheit.

Alerta enviada a destinatario@gmail.com
```

---

## 📊 MLflow UI

```bash
uv run mlflow ui   # → http://localhost:5000
```

Desde la UI podés:

- Comparar los 3 modelos base (linear, RF, XGBoost)
- Ver las 27 combinaciones del grid search (`src/experiment.py`)
- Explorar artefactos (plots, CSVs de acumulado mensual)
- Ver qué versión está en `Production` en el Model Registry

---

## 📧 Email de alerta (opcional)

Crear `.env` en la raíz del proyecto (ver `.env.example`):

```env
ALERT_EMAIL_FROM=tu-cuenta@gmail.com
ALERT_EMAIL_PASSWORD=xxxx-xxxx-xxxx-xxxx
ALERT_EMAIL_TO=destinatario@gmail.com
```

> El password debe ser un **app-password** de Gmail  
> (generarlo en `myaccount.google.com/apppasswords`, requiere 2FA activo).

Sin `.env` la app funciona igual pero muestra el contenido del email como preview.

---

## 🏗️ Arquitectura del pipeline

```
data/raw/hour.csv
       │
    prepare                   ← params: prepare.feature_set
       ├── train.csv
       ├── test.csv
       └── production.csv
            ├── train          ← params: xgboost, random_forest
            │     └── models/best_model.pkl
            │              └── register → MLflow Registry (Production)
            └── monitor
                  └── reports/drift_report.html
```

`train` y `monitor` no se bloquean entre sí — DVC los corre en paralelo.

La app vive **fuera del pipeline DVC**: toma el modelo del Registry y corre el gate de forma interactiva cuando el usuario sube un CSV.

---

## 🧠 ¿Qué problema resuelve cada herramienta?

| Problema real | Herramienta |
|---|---|
| Reentrenar todo innecesariamente | DVC |
| No saber cuál modelo es mejor | MLflow |
| Modelo falla en producción sin avisar | Evidently |
| Demo sin impacto visual | Streamlit |

---

## 📦 Nota sobre datos

Para simplificar la demo los datos se incluyen localmente — no se usa remoto DVC ni se requiere `dvc pull`.

En producción los datos se almacenarían en un remoto (S3, GDrive):

```bash
dvc remote add -d myremote gdrive://root/dvc-bike-mlops
dvc push   # sube datos
dvc pull   # baja en otra máquina
```

---

## 📁 Estructura

```
bike-mlops/
├── data/
│   ├── raw/                  # dataset original (referenciado por DVC)
│   └── processed/            # CSVs generados por prepare.py
├── models/
│   ├── best_model.pkl        # modelo ganador (DVC)
│   └── registered.txt        # versión activa en MLflow Registry (DVC)
├── reports/
│   ├── drift_report.html     # reporte Evidently
│   └── plots/                # artefactos de entrenamiento
├── src/
│   ├── prepare.py            # feature engineering
│   ├── train.py              # entrena 3 modelos + MLflow tracking
│   ├── experiment.py         # grid search 27 combinaciones XGBoost
│   ├── evaluate.py           # evalúa best_model.pkl en test set
│   ├── register_model.py     # promueve mejor run al Model Registry
│   ├── monitor.py            # reporte de drift Evidently
│   └── app.py                # UI Streamlit: gate visual + predicciones
├── dvc.yaml                  # pipeline
├── params.yaml               # hiperparámetros y feature_set
├── pyproject.toml
├── Makefile
└── .env.example              # plantilla para alertas de email
```

---

## 🎤 Sobre esta demo

Este proyecto muestra cómo pasar de:

❌ notebooks aislados  
❌ experimentos desordenados  
❌ modelos que fallan en producción sin avisar

a:

✅ pipelines reproducibles  
✅ experimentación trazable  
✅ sistemas que se defienden solos  
✅ demos que se ven bien en vivo

---

## 📄 Licencia

MIT
