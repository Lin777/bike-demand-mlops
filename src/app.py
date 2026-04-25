"""
Streamlit app: gate de inferencia con deteccion de drift + predicciones.
"""
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import streamlit as st
from evidently import Report
from evidently.presets import DataDriftPreset
from mlflow.tracking import MlflowClient
from scipy.stats import ks_2samp

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
CRITICAL_FEATURES  = ["temp_celsius", "atemp_celsius"]
DRIFT_THRESHOLD    = 0.05   # p-valor para marcar drift en la tabla
KS_CRITICAL_THRESHOLD = 0.80  # KS stat para bloquear: 1.0=Fahrenheit, ~0.57=variacion estacional
META_COLS          = ["dteday", "yr", "cnt"]
ALERT_RECIPIENT    = os.getenv("ALERT_EMAIL_TO", "cusi.evelyn@gmail.com")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_reference() -> pd.DataFrame:
    return pd.read_csv("data/processed/train.csv")


MODEL_NAME = "bike-demand-model"


@st.cache_resource(show_spinner=False)
def load_model() -> tuple:
    """
    Carga el modelo en stage Production del MLflow Registry.
    Devuelve (model, info_dict) donde info_dict tiene version, run_id y metricas.
    Fallback a best_model.pkl si el registry no tiene ninguna version en Production.
    """
    client = MlflowClient()
    try:
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
    except Exception:
        versions = []

    if versions:
        mv      = versions[0]
        model   = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/Production")
        run     = client.get_run(mv.run_id)
        metrics = run.data.metrics
        info = {
            "source":   "MLflow Registry",
            "name":     MODEL_NAME,
            "version":  mv.version,
            "stage":    mv.current_stage,
            "run_id":   mv.run_id,
            "rmse":     metrics.get("rmse"),
            "mae":      metrics.get("mae"),
            "r2":       metrics.get("r2"),
            "run_name": run.data.tags.get("mlflow.runName", ""),
        }
        return model, info

    # Fallback
    p = Path("models/best_model.pkl")
    if p.exists():
        model = joblib.load(p)
        info  = {"source": "best_model.pkl", "name": MODEL_NAME}
        return model, info

    return None, {}


@st.cache_data(show_spinner=False)
def run_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    feature_cols = [c for c in ref.columns if c not in META_COLS]
    common       = [c for c in feature_cols if c in cur.columns]

    report = Report([DataDriftPreset()])
    result = report.run(reference_data=ref[common], current_data=cur[common])
    raw    = result.dict()

    pval_by_col: dict[str, float] = {}
    for m in raw["metrics"][1:]:
        if "ValueDrift" in m["metric_name"]:
            pval_by_col[m["config"]["column"]] = float(m["value"])

    rows: list[dict] = []
    critical: list[tuple[str, float, float]] = []
    for col in common:
        pval    = pval_by_col.get(col, 1.0)
        drifted = pval < DRIFT_THRESHOLD

        # Para features criticas usar KS statistic como medida de efecto.
        # p-valor solo no alcanza: con n grande cualquier variacion estacional
        # da p~0. El KS stat distingue escala-diferente (1.0) de estacional (0.5).
        ks_stat = 0.0
        if col in CRITICAL_FEATURES:
            ks_stat, _ = ks_2samp(ref[col], cur[col])

        critical_hit = col in CRITICAL_FEATURES and ks_stat > KS_CRITICAL_THRESHOLD
        tag = "CRITICO" if critical_hit else ("drift" if drifted else "OK")

        row = {"Feature": col, "p-valor": pval, "Estado": tag}
        if col in CRITICAL_FEATURES:
            row["KS stat"] = ks_stat
        rows.append(row)

        if critical_hit:
            critical.append((col, pval, ks_stat))

    df = pd.DataFrame(rows)
    if "KS stat" in df.columns:
        df["KS stat"] = df["KS stat"].fillna("—")
    return df, critical


def send_alert(critical_failures: list[tuple[str, float, float]]) -> tuple[bool, str]:
    sender   = os.getenv("ALERT_EMAIL_FROM")
    password = os.getenv("ALERT_EMAIL_PASSWORD")
    if not sender or not password:
        return False, "sin configurar"

    lines = [
        "Se detecto drift critico en el modelo de demanda de bicicletas.",
        "",
        "Columnas afectadas:",
        *[f"  - {col}: KS stat = {ks:.3f}  p-valor = {pval:.6f}" for col, pval, ks in critical_failures],
        "",
        "El modelo fue entrenado con temperaturas en Celsius.",
        "Los datos entrantes parecen estar en Fahrenheit.",
        "",
        "Las predicciones han sido BLOQUEADAS.",
        "Accion recomendada: verificar el proveedor de datos.",
    ]

    msg              = MIMEMultipart()
    msg["Subject"]   = "[ALERTA MLOps] Drift critico - Bike Demand Model"
    msg["From"]      = sender
    msg["To"]        = ALERT_RECIPIENT
    msg.attach(MIMEText("\n".join(lines), "plain"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as srv:
            srv.login(sender, password)
            srv.sendmail(sender, ALERT_RECIPIENT, msg.as_string())
        return True, "OK"
    except Exception as exc:
        return False, str(exc)


def style_drift_table(df: pd.DataFrame):
    def row_color(row):
        if row["Estado"] == "CRITICO":
            return ["background-color:#c0392b; color:white"] * len(row)
        if row["Estado"] == "drift":
            return ["background-color:#e67e22; color:white"] * len(row)
        return ["background-color:#27ae60; color:white"] * len(row)

    fmt = {"p-valor": "{:.6f}"}
    if "KS stat" in df.columns:
        fmt["KS stat"] = lambda v: f"{v:.3f}" if isinstance(v, float) else v
    return df.style.apply(row_color, axis=1).format(fmt)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bike Demand MLOps",
    page_icon=":bike:",
    layout="wide",
)

# Sidebar
with st.sidebar:
    st.markdown("## Modelo activo")

    _model, _info = load_model()
    if _model is not None:
        if _info.get("source") == "MLflow Registry":
            st.success(
                f"**{_info['run_name'] or _info['name']}**\n\n"
                f"Version: `{_info['version']}` | Stage: `{_info['stage']}`"
            )
            if _info.get("rmse") is not None:
                st.markdown(
                    f"RMSE `{_info['rmse']:.0f}` &nbsp; MAE `{_info['mae']:.0f}`"
                    f" &nbsp; R² `{_info['r2']:.3f}`"
                )
            st.caption(f"run: `{_info['run_id'][:8]}...`")
        else:
            st.warning("Cargado desde `best_model.pkl` (fallback)\n\nEjecuta `register_model.py` para usar el Registry.")

        if st.button("Recargar modelo", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    else:
        st.error("Modelo no encontrado.")

    st.divider()
    st.markdown("## Email")
    email_ready = bool(os.getenv("ALERT_EMAIL_FROM") and os.getenv("ALERT_EMAIL_PASSWORD"))
    if email_ready:
        st.success(f"Email activo\n\n`{ALERT_RECIPIENT}`")
    else:
        st.info(
            f"Alertas simuladas hacia:\n`{ALERT_RECIPIENT}`\n\n"
            "Para email real crea `.env`:\n"
            "```\nALERT_EMAIL_FROM=tu@gmail.com\n"
            "ALERT_EMAIL_PASSWORD=app-password\n"
            f"ALERT_EMAIL_TO={ALERT_RECIPIENT}\n```"
        )

    st.divider()
    st.markdown("**Archivos de prueba:**")
    st.code("data/processed/test.csv\n# sin drift — predice normal")
    st.code("data/processed/production.csv\n# Fahrenheit — drift severo")

# Header
st.title("Bike Demand Predictor")
st.caption(
    "Los datos pasan por un gate de Evidently antes de llegar al modelo. "
    "Si hay drift critico, las predicciones se bloquean y se envia una alerta."
)
st.divider()

# Cargar artefactos
reference    = load_reference()
model, minfo = load_model()

if model is None:
    st.error(
        "Modelo no encontrado en el MLflow Registry ni en `models/best_model.pkl`.\n\n"
        "Ejecuta primero:\n```\nuv run python src/train.py\nuv run python src/register_model.py\n```"
    )
    st.stop()

# Upload
st.markdown("### Subir datos de produccion")
uploaded = st.file_uploader(
    "CSV con features del modelo (temp_celsius, hum, windspeed, ...)",
    type=["csv"],
    help="Sube test.csv para datos normales o production.csv para ver el drift en accion.",
)

if uploaded is None:
    st.info("Sube un CSV para iniciar el analisis de distribuciones.")
    st.stop()

current_df = pd.read_csv(uploaded)
st.markdown(f"`{uploaded.name}` — **{len(current_df)} filas cargadas**")
st.divider()

# Drift analysis
st.markdown("### Analisis de distribuciones")

missing = set(c for c in reference.columns if c not in META_COLS) - set(current_df.columns)
if missing:
    st.warning(f"Columnas faltantes en el archivo: {', '.join(sorted(missing))}")

with st.spinner("Corriendo Evidently..."):
    drift_df, critical_failures = run_drift(reference, current_df)

st.dataframe(style_drift_table(drift_df), use_container_width=True, hide_index=True)
st.divider()

# Gate decision
st.markdown("### Gate de inferencia")

if critical_failures:
    # --- BLOQUEADO ---
    col_list = "\n".join(
        f"- `{c}`: KS stat = {ks:.3f}  (umbral {KS_CRITICAL_THRESHOLD})"
        for c, p, ks in critical_failures
    )
    st.error(
        f"**PREDICCIONES BLOQUEADAS**\n\n"
        f"Drift critico en {len(critical_failures)} feature(s) de temperatura:\n\n"
        f"{col_list}\n\n"
        "El modelo fue entrenado con **Celsius**. "
        "Los datos entrantes parecen estar en **Fahrenheit**."
    )

    # Email (una sola vez por archivo)
    email_key = f"email_{uploaded.name}_{len(current_df)}"
    if email_key not in st.session_state:
        with st.spinner("Enviando alerta por email..."):
            sent, detail = send_alert(critical_failures)
        st.session_state[email_key] = (sent, detail)

    sent, detail = st.session_state[email_key]

    if sent:
        st.success(f"Alerta enviada a `{ALERT_RECIPIENT}`")
    else:
        with st.container(border=True):
            st.warning(f"Alerta simulada (email {detail}) — se habria enviado a `{ALERT_RECIPIENT}`")
            with st.expander("Ver contenido del email"):
                lines = [
                    f"**Para:** {ALERT_RECIPIENT}",
                    f"**Asunto:** [ALERTA MLOps] Drift critico - Bike Demand Model",
                    "",
                    "Se detecto drift critico en el modelo de demanda de bicicletas.",
                    "",
                    "**Columnas afectadas:**",
                    *[f"- {col}: KS stat = {ks:.3f}  p-valor = {pval:.6f}" for col, pval, ks in critical_failures],
                    "",
                    "El modelo fue entrenado con temperaturas en Celsius.",
                    "Los datos entrantes parecen estar en Fahrenheit.",
                    "",
                    "Las predicciones han sido **BLOQUEADAS**.",
                    "Accion recomendada: verificar el proveedor de datos.",
                ]
                st.markdown("\n\n".join(lines))

else:
    # --- PASS ---
    st.success("Gate superado. Datos validados — generando predicciones.")

    feature_cols = [c for c in current_df.columns if c not in META_COLS]
    preds        = model.predict(current_df[feature_cols])

    out = pd.DataFrame()
    if "dteday" in current_df.columns:
        out["Fecha"] = pd.to_datetime(current_df["dteday"])
    out["Rentals predichos"] = np.round(preds).astype(int)

    st.divider()
    st.markdown("### Predicciones")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total predicho",  f"{out['Rentals predichos'].sum():,}")
    m2.metric("Promedio diario", f"{out['Rentals predichos'].mean():.0f}")
    m3.metric("Maximo diario",   f"{out['Rentals predichos'].max():,}")

    chart_data = (
        out.set_index("Fecha")[["Rentals predichos"]]
        if "Fecha" in out.columns
        else out[["Rentals predichos"]]
    )
    st.line_chart(chart_data)

    with st.expander("Ver tabla completa"):
        st.dataframe(out, use_container_width=True, hide_index=True)
