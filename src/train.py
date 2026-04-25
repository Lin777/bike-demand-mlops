import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mlflow.set_experiment("bike-sharing-demand")

train = pd.read_csv("data/processed/train.csv")
test  = pd.read_csv("data/processed/test.csv")

META_COLS = ["dteday", "yr"]
TARGET    = "cnt"
FEATURES  = [c for c in train.columns if c not in META_COLS + [TARGET]]

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

params = yaml.safe_load(open("params.yaml"))

PLOTS_DIR = "reports/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("reports", exist_ok=True)


def plot_actual_vs_predicted(name, y_test, preds):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, preds, alpha=0.4, s=20, color="steelblue")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Prediccion perfecta")
    ax.set_xlabel("Rentals reales (dia)")
    ax.set_ylabel("Rentals predichos (dia)")
    ax.set_title(f"{name} — Actual vs Predicho")
    ax.legend()
    path = f"{PLOTS_DIR}/{name}_actual_vs_pred.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_importance(name, model):
    if not hasattr(model, "feature_importances_"):
        return None
    importance = (
        pd.Series(model.feature_importances_, index=FEATURES)
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"{name} — Importancia de features")
    ax.set_xlabel("Importancia relativa")
    path = f"{PLOTS_DIR}/{name}_feature_importance.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residuals(name, y_test, preds):
    residuals = np.array(y_test) - preds
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(residuals, bins=30, color="steelblue", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Error (actual - predicho)")
    ax.set_ylabel("Frecuencia")
    ax.set_title(f"{name} — Distribucion de residuos")
    path = f"{PLOTS_DIR}/{name}_residuals.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def monthly_summary(test_df, preds):
    df = test_df[["dteday", TARGET]].copy()
    df["month"] = pd.to_datetime(df["dteday"]).dt.month
    df["predicted"] = preds
    return (
        df.groupby("month")
        .agg(actual=("cnt", "sum"), predicted=("predicted", "sum"))
        .assign(error_pct=lambda d: (abs(d["actual"] - d["predicted"]) / d["actual"] * 100).round(1))
        .reset_index()
    )


def log_model(name, model, run_params=None):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_param("feature_set", params["prepare"]["feature_set"])
        mlflow.log_param("n_features",  len(FEATURES))
        if run_params:
            mlflow.log_params(run_params)

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae  = mean_absolute_error(y_test, preds)
        r2   = r2_score(y_test, preds)
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
        mlflow.sklearn.log_model(model, "model")

        # Artefactos: plots
        p1 = plot_actual_vs_predicted(name, y_test, preds)
        p2 = plot_feature_importance(name, model)
        p3 = plot_residuals(name, y_test, preds)
        for p in [p1, p2, p3]:
            if p:
                mlflow.log_artifact(p, "plots")

        # Artefacto: acumulado mensual
        monthly = monthly_summary(test, preds)
        monthly_path = f"reports/monthly_{name.replace(' ', '_')}.csv"
        monthly.to_csv(monthly_path, index=False)
        mlflow.log_artifact(monthly_path, "reports")

        print(f"\n{name}: RMSE={rmse:.0f} | MAE={mae:.0f} | R2={r2:.3f}")
        print(monthly.to_string(index=False))

        return run.info.run_id, rmse, model


results = []
results.append(log_model("baseline-linear", LinearRegression()))
results.append(log_model("random-forest",   RandomForestRegressor(**params["random_forest"]), params["random_forest"]))
results.append(log_model("xgboost",         XGBRegressor(**params["xgboost"]),                params["xgboost"]))

best_run_id, best_rmse, best_model = min(results, key=lambda x: x[1])
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")
print(f"\nMejor modelo guardado en models/best_model.pkl (RMSE={best_rmse:.0f})")
print(f"MLflow run ID: {best_run_id}")
