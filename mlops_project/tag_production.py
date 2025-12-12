from mlflow.tracking import MlflowClient

client = MlflowClient()

model_name = "BestRFModel"
version = 1   # thay bằng version tốt nhất của bạn

# Đánh dấu là model Production
client.set_model_version_tag(
    name=model_name,
    version=version,
    key="stage",
    value="Production"
)

client.set_model_version_tag(
    name=model_name,
    version=version,
    key="best_model",
    value="true"
)