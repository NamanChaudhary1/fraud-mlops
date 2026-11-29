import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.xgboost
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import create_model

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

NAME, ALIAS = "fraud-model", "production"
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
FIELDS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
Transaction = create_model("Transaction", **{f: (float, ...) for f in FIELDS})

state = {}


@asynccontextmanager
async def lifespan(app):
    version = MlflowClient().get_model_version_by_alias(NAME, ALIAS).version
    state["model"] = mlflow.xgboost.load_model(f"models:/{NAME}@{ALIAS}")
    state["version"] = version
    yield


app = FastAPI(title="fraud-scoring", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["version"]}


@app.post("/predict")
def predict(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()], columns=FIELDS)
    proba = float(state["model"].predict_proba(row)[:, 1][0])
    return {
        "fraud_probability": proba,
        "is_fraud": proba >= THRESHOLD,
        "model_version": state["version"],
    }