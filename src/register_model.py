import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()
mlflow.set_experiment("bike-sharing-demand")

# Buscar el mejor run por RMSE
runs = mlflow.search_runs(order_by=["metrics.rmse ASC"])
best_run_id = runs.iloc[0]["run_id"]
best_rmse   = runs.iloc[0]["metrics.rmse"]
print(f"Mejor run: {best_run_id} | RMSE: {best_rmse:.2f}")

# Registrar en el Model Registry
model_uri = f"runs:/{best_run_id}/model"
mv = mlflow.register_model(model_uri, "bike-demand-model")

# Promover a Staging
client.transition_model_version_stage(
    name="bike-demand-model",
    version=mv.version,
    stage="Staging"
)
print(f"Modelo v{mv.version} promovido a Staging")

# Promover a Production
client.transition_model_version_stage(
    name="bike-demand-model",
    version=mv.version,
    stage="Production"
)
print(f"Modelo v{mv.version} promovido a Production")

with open("models/registered.txt", "w") as f:
    f.write(f"name=bike-demand-model\nversion={mv.version}\nrun_id={best_run_id}\nrmse={best_rmse:.4f}\n")
