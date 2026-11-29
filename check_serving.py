import json
import os

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd

from src.data import load_split

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
model = mlflow.xgboost.load_model("models:/fraud-model@production")

X_tr, y_tr, X_te, y_te = load_split()
p = model.predict_proba(X_te)[:, 1]
fraud_scores = p[y_te.values == 1]

print(f"test-period frauds: {len(fraud_scores)}")
print(f"share scored > 0.5: {(fraud_scores > 0.5).mean():.2f}")
print(f"median fraud score: {np.median(fraud_scores):.4f}")
print(f"lowest 5 fraud scores: {np.sort(fraud_scores)[:5]}")

row = pd.DataFrame([json.load(open("fraud.json"))], columns=X_te.columns)
print(f"offline score for fraud.json: {model.predict_proba(row)[:, 1][0]:.10f}")
print("API returned:                  0.0000208301")