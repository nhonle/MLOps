# MLOps Project Skeleton

This skeleton contains:
- `data_gen.py` to generate a toy dataset (sklearn.make_classification)
- `train.py` to train a RandomForest and log to MLflow
- `app.py` Flask app that loads a model from MLflow Model Registry (update MODEL_URI)
- `Dockerfile`, `requirements.txt`
- `.gitlab-ci.yml` template for CI/CD to build and push Docker images

Quick usage:
1. python3 -m venv venv && source venv/bin/activate
2. pip install -r requirements.txt
3. python data_gen.py
4. Start MLflow UI: mlflow ui --port 5001
5. python train.py
6. Register the best run's model in MLflow Model Registry and set stage to Production
7. Set environment variable `MLFLOW_MODEL_URI` to your model registry URI, e.g. models:/YourModel/Production
8. python app.py  # or docker build / run
