# Script de Demo — FLISOL 2026
# "De la Teoría al Mundo Real: MLOps con DVC + MLflow + Evidently"

Tiempo total estimado: 10–12 minutos de demo en vivo.
Tener una terminal abierta en `bike-mlops/` con el venv activado antes de subir al escenario.

```bash
source .venv/Scripts/activate
```

---

## ANTES de la charla (en casa/hotel, no en vivo)

```bash
# 1. Activar el entorno
source .venv/Scripts/activate

# 2. Correr el grid search para poblar MLflow con 27 runs
python src/experiment.py

# 3. Levantar MLflow UI en segundo plano
mlflow ui

# 4. Abrir el browser y dejarlo listo
#    Pestana 1: http://localhost:5000
#    Pestana 2: reports/drift_report.html (abrir con doble click)

# 5. Dejar el pipeline en estado limpio para el demo
#    Primero volver params.yaml a estado inicial:
#      prepare.feature_set: basic
#      xgboost.n_estimators: 100
#    Luego forzar repro para que todo este cacheado y el DAG este actualizado
dvc repro --force
```

**Al terminar tenes:**
- Terminal lista con venv activado
- Browser: pestana 1 = MLflow UI con 30+ runs, pestana 2 = drift_report.html
- Pipeline en estado limpio (todo cacheado, listo para el demo de cache)

---

## MOMENTO 1 — DVC: "El dominó inteligente" (~3 min)

### Paso 1.1 — Mostrar el grafo del pipeline

```bash
dvc dag
```

Output esperado:
```
  +-----------------------+
  | data\raw\hour.csv.dvc |
  +-----------------------+
              *
        +---------+
        | prepare |
        +---------+
         *         *
       **           **
      *               *
+-------+         +---------+
| train |         | monitor |
+-------+         +---------+
    *
+------+
| gate |
+------+
    *
+---------+
| predict |
+---------+
```

**Decis:** "Este es el mapa completo del pipeline. Cada caja es un paso.
Las flechas son dependencias. DVC sabe exactamente en que orden correr cada uno
y cuales puede saltear si nada cambio."

### Paso 1.2 — Correr el pipeline completo

```bash
dvc repro
```

Como ya esta cacheado de antes, todo muestra "skipping". Eso esta bien — es el punto.

```
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'monitor' didn't change, skipping
Stage 'gate' didn't change, skipping
Stage 'predict' didn't change, skipping
```

**Decis:** "Todo esta cacheado. DVC no repite trabajo innecesario. Ahora vamos a
provocar un cambio para ver como reacciona."

### Paso 1.3 — EL MOMENTO CLAVE: cache en accion

Abris `params.yaml` en el editor, cambiás solo los hiperparámetros del modelo:

```yaml
xgboost:
  n_estimators: 200    # era 100
```

Guardas. Volvés a la terminal:

```bash
dvc repro
```

Output esperado:
```
Stage 'prepare' didn't change, skipping    <- señalas esto
Running stage 'train'...                   <- solo lo que cambio
Running stage 'gate'...
Running stage 'predict'...
```

**Decis:** "Prepare no corrio. Monitor no corrio. Solo los stages que dependen
de los hiperparámetros. En un dataset real, el preprocesamiento puede tomar horas.
DVC no lo repite si los datos no cambiaron."

### Paso 1.4 — Cambiar el feature set (toda la cadena se actualiza)

Abris `params.yaml` y cambiás:

```yaml
prepare:
  feature_set: temporal    # era basic
```

```bash
dvc repro
```

Output esperado:
```
Running stage 'prepare'...    <- los features cambiaron, datos se regeneran
Running stage 'train'...
Running stage 'monitor'...
Running stage 'gate'...
Running stage 'predict'...
```

```bash
dvc params diff
```

Output esperado:
```
Path          Param                  HEAD    workspace
params.yaml   prepare.feature_set   basic   temporal
params.yaml   xgboost.n_estimators  100     200
```

**Decis:** "Aca ves exactamente que cambio entre la ultima version commiteada
y el estado actual. Esto es auditoria. Saber no solo que modelo esta en produccion,
sino con que datos y con que parametros fue entrenado."

---

## MOMENTO 2 — MLflow: "La caja negra del avión" (~3 min)

### Paso 2.1 — La UI con todos los runs

Cambias al browser, pestana MLflow en `http://localhost:5000`.

**Decis:** "Cada entrenamiento quedo grabado aca. Tenemos 30 experimentos.
Yo los corri antes — pero el proceso es identico cada vez que corre `dvc repro`."

Haces click en la columna `rmse` para ordenar de menor a mayor.

**Decis:** "Un click. El mejor modelo arriba. Sin notebooks perdidos, sin Excel,
sin acordarse que parametros usaste la semana pasada."

### Paso 2.2 — Los plots como artefactos

Entras al mejor run de XGBoost. Bajas a la seccion **Artifacts**.

Abrís `plots/xgboost_feature_importance.png`:

**Decis:** "Temperatura es el feature mas importante. Tiene sentido — nadie renta
una bici bajo la lluvia con frio. Esto quedo grabado por MLflow automaticamente."

Abrís `plots/xgboost_actual_vs_pred.png`:

**Decis:** "Cada punto es un dia. La linea roja es prediccion perfecta.
Los puntos que se alejan son dias atipicos — feriados, eventos, lluvia fuera de temporada."

Abrís `reports/monthly_xgboost.csv`:

**Decis:** "Y esto es lo que el negocio entiende: cuantas bicicletas predijimos
para octubre, noviembre, diciembre. Error de 4 a 6 por ciento."

### Paso 2.3 — Comparar dos modelos

Volvés a la lista. Seleccionás con checkbox el mejor run y el `baseline-linear`.
Clic en "Compare".

**Decis:** "Regresion lineal versus XGBoost. Mismo dataset, mismos features.
La diferencia es el modelo. MLflow guarda ambos para que puedas volver al mejor
en cualquier momento."

### Paso 2.4 — Promover al Registry

```bash
python src/register_model.py
```

```
Mejor run: e4e9b4bc... | RMSE: 834.23
Modelo v1 promovido a Staging
Modelo v1 promovido a Production
```

Volvés al browser, navegas a **Models** en la UI.

**Decis:** "Este badge dice Production. No es una variable de entorno, no es un
comentario en el codigo. Es un registro versionado. Si el modelo falla, sabes
exactamente cual version revertir."

---

## MOMENTO 3 — Evidently + Gate: "El que detuvo el sistema" (~3 min)

Este es el momento mas poderoso de la demo. El sistema se va a detener solo.

### Paso 3.1 — Mostrar el reporte HTML

Cambias al browser, pestana con `drift_report.html`.

Scrolleas hasta la seccion de `temp_celsius`.

**Decis:** "La curva azul es la distribucion de temperatura en entrenamiento.
La curva roja es lo que llego en produccion."

**[Pausa dramatica]**

**Decis:** "No es ruido. No es variacion estacional.
El rango de entrenamiento era 2 a 35 Celsius.
El rango de produccion era 40 a 96... Fahrenheit.
El proveedor cambio la unidad sin avisar. Mismo nombre de columna. Unidad diferente."

### Paso 3.2 — El gate en accion

Volvés a la terminal. Reseteás el pipeline al estado con datos de produccion (Fahrenheit):

```bash
dvc repro --force
```

Output esperado — el pipeline corre hasta `gate` y se detiene:

```
Running stage 'prepare'...
  Rango temp TRAIN : 2.4 - 34.8 C
  Rango temp PROD  : 39.9 - 95.6 F  <-- BUG

Running stage 'train'...
  xgboost: RMSE=834

Running stage 'monitor'...
  Drift detectado: True

Running stage 'gate'...
  === Gate de inferencia ===
  temp_celsius    0.0000    FALLO CRITICO
  atemp_celsius   0.0000    FALLO CRITICO

  ERROR: Drift critico detectado en features de temperatura.
         El modelo fue entrenado con Celsius.
         Los datos nuevos parecen estar en Fahrenheit.

  Accion: revisar el proveedor de datos antes de generar predicciones.

ERROR: failed to reproduce 'gate': exited with 1
```

**Decis:** "El pipeline se detuvo solo. `predict` nunca corrio.
El sistema no genero ni una sola prediccion con datos corruptos."

**Decis:** "El modelo no exploto. No lanzo ninguna excepcion de Python.
Simplemente hubiera predicho basura en silencio — para siempre — hasta que
alguien se diera cuenta mirando los numeros de negocio.
Evidently fue el unico que levanto la mano. El gate fue el que detuvo el sistema."

### Paso 3.3 — Mostrar que predict nunca existio

```bash
ls data/processed/predictions.csv 2>/dev/null || echo "predictions.csv no existe — el gate funciono"
```

**Decis:** "No hay archivo de predicciones. El pipeline no llego hasta ahi."

---

## Plan B — si algo falla en vivo

| Problema | Solucion |
|---|---|
| `dvc repro` falla por otro motivo | Mostras el output real que ya tenes arriba en terminal |
| MLflow UI no levanta | Tenes capturas de pantalla guardadas localmente |
| `experiment.py` no corrio antes | Mostras solo los 3 runs de `train.py`, alcanza |
| El gate no falla (bug) | Corres `python src/gate.py` directo y mostras el output |
| Browser no abre | Corres `python src/monitor.py` y mostras la tabla en consola |
| Sin internet | Todo corre 100% local |

---

## Checklist final antes de subir al escenario

- [ ] `source .venv/Scripts/activate` corrido en la terminal
- [ ] `mlflow ui` corriendo en background
- [ ] Browser pestana 1: `http://localhost:5000` con 30+ runs visibles
- [ ] Browser pestana 2: `reports/drift_report.html` abierto
- [ ] `params.yaml` en estado inicial: `feature_set: basic`, `n_estimators: 100`
- [ ] `dvc repro` ya corrido (todo cacheado, listo para el demo de cache)
- [ ] Pantalla en modo "no molestar" / notificaciones apagadas
- [ ] Fuente del editor en 18pt o mas (visible desde el fondo de la sala)
- [ ] `data/processed/predictions.csv` eliminado para que el gate tenga efecto en vivo
