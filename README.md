# Demo — FLISOL 2026

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **"Entrenamos un modelo para predecir demanda de bicicletas usando temperaturas en Celsius.  
> Un día el proveedor de datos cambió su API y empezó a mandar temperaturas en Fahrenheit.  
> El modelo no lanzó ningún error — simplemente empezó a predecir basura.  
> Evidently fue el único que levantó la mano."**

Demo en vivo de la charla:  
**"Problemas Reales en Data Science: y las herramientas open source que lo resuelven" — FLISOL 2026**

Pipeline MLOps completo con **DVC + MLflow + Evidently**, ejecutable 100% en local.

---

## 🧰 Stack

| Herramienta | Rol |
|---|---|
| `uv` | Gestión de dependencias |
| `DVC` | Pipeline reproducible + caché inteligente |
| `MLflow` | Tracking de experimentos + Model Registry |
| `Evidently` | Detección de data drift |
| `scikit-learn` + `xgboost` | Modelos de regresión |

**Dataset:** Bike Sharing Dataset (UCI)  
**Objetivo:** predecir demanda diaria de bicicletas

---

## ⚙️ Setup

```bash
git clone https://github.com/tu-usuario/bike-mlops
cd bike-mlops
uv sync
````

> ⚠️ Este repositorio ya incluye configuración de DVC
> No es necesario ejecutar `dvc init`

---

## ▶️ Ejecutar el pipeline

```bash
uv run dvc repro
```

Esto ejecuta automáticamente:

* `prepare` → genera features
* `train` → entrena modelos y registra en MLflow
* `monitor` → detecta drift con Evidently
* `gate` → bloquea predicciones si detecta error crítico

---

## 📊 MLflow UI

```bash
uv run mlflow ui
```

Abrir en: [http://localhost:5000](http://localhost:5000)

Desde la UI puedes:

* comparar modelos
* ordenar por métricas
* ver artefactos (plots, CSVs)
* gestionar versiones en el Model Registry

---

## ⚠️ El momento clave: Data Drift

El pipeline está diseñado para fallar en este caso:

* entrenamiento con temperaturas en **Celsius**
* producción recibe **Fahrenheit**

Resultado:

```
ERROR: Drift critico detectado en features de temperatura
```

👉 El pipeline se detiene automáticamente
👉 No se generan predicciones incorrectas

---

## 🧠 ¿Qué problema resuelve cada herramienta?

| Problema real                         | Herramienta |
| ------------------------------------- | ----------- |
| Reentrenar todo innecesariamente      | DVC         |
| No saber cuál modelo es mejor         | MLflow      |
| Modelo falla en producción sin avisar | Evidently   |

---

## 📦 Nota sobre datos (DVC)

Para simplificar la demo:

* Los datos se incluyen localmente
* No se usa remoto DVC
* No se requiere `dvc pull`

### 🧪 En producción

Los datos se almacenarían en un remoto DVC (ej. Google Drive, S3):

```bash
pip install "dvc[gdrive]"

dvc remote add -d myremote gdrive://root/dvc-bike-mlops
dvc push
```

En otra máquina:

```bash
dvc pull
```

👉 Esto permite versionar datasets sin subirlos a Git

---

## 📁 Estructura

```
bike-mlops/
├── data/
│   └── raw/              # dataset (referenciado por DVC)
├── src/
│   ├── prepare.py
│   ├── train.py
│   ├── experiment.py
│   ├── evaluate.py
│   ├── monitor.py
│   └── gate.py
├── dvc.yaml              # pipeline
├── params.yaml           # configuración
├── pyproject.toml
├── README.md
```

---

## 🎤 Sobre esta demo

Este proyecto muestra cómo pasar de:

❌ notebooks aislados
❌ experimentos desordenados
❌ modelos que fallan en producción

a:

✅ pipelines reproducibles
✅ experimentación trazable
✅ sistemas que se defienden solos

---

## 📄 Licencia

MIT
