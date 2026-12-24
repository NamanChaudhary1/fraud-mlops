import os

import mlflow
import mlflow.xgboost
import numpy as np
import requests
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.data import load_split


def main():
    api = os.getenv("FRAUD_API_URL", "http://localhost:8000")
    health = requests.get(f"{api}/health", timeout=10)
    health.raise_for_status()
    version = health.json()["model_version"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    model = mlflow.xgboost.load_model(f"models:/fraud-model/{version}")

    _, _, features, labels = load_split()
    scores = model.predict_proba(features[model.feature_names_in_])[:, 1]
    threshold = float(os.getenv("THRESHOLD", "0.5"))
    predictions = scores >= threshold
    print(f"Model v{version}, holdout average precision {average_precision_score(labels, scores):.6f}")
    print(f"At {threshold}, precision {precision_score(labels, predictions):.4f}, "
          f"recall {recall_score(labels, predictions):.4f}")

    for label in (0, 1):
        index = np.flatnonzero(labels.to_numpy() == label)[0]
        response = requests.post(f"{api}/predict", json=features.iloc[index].to_dict(), timeout=10)
        response.raise_for_status()
        result = response.json()
        if result["model_version"] != version:
            raise RuntimeError("Serving version changed during verification")
        np.testing.assert_allclose(result["fraud_probability"], scores[index], rtol=1e-6)
        if result["is_fraud"] != predictions[index]:
            raise RuntimeError("API decision differs from offline prediction")
    print("Live API scores and decisions match offline inference for both samples.")


if __name__ == "__main__":
    main()
