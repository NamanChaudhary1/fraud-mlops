import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import mlflow
import mlflow.xgboost
import pandas as pd
from fastapi import FastAPI, Request, Response
from mlflow import MlflowClient
from prometheus_client import (CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram,
                               generate_latest)
from pydantic import ConfigDict, create_model

from src import traffic
from src.performance import PerformanceCollector

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

NAME, ALIAS = "fraud-model", "production"
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
FIELDS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TRAFFIC_DB = os.getenv("TRAFFIC_DB")
Transaction = create_model(
    "Transaction", __config__=ConfigDict(allow_inf_nan=False),
    **{f: (float, ...) for f in FIELDS},
)

REQUESTS = Counter("fraud_http_requests_total", "HTTP requests", ["path", "status"])
LATENCY = Histogram(
    "fraud_http_request_seconds", "Request latency", ["path"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1],
)
PREDICTIONS = Counter("fraud_predictions_total", "Predictions by outcome", ["outcome"])
SCORES = Histogram(
    "fraud_score", "Predicted fraud probability",
    buckets=[1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0],
)
MODEL_INFO = Gauge("fraud_model_info", "Loaded model version", ["version"])

state = {}


@asynccontextmanager
async def lifespan(app):
    if TRAFFIC_DB:
        traffic.initialize(TRAFFIC_DB)
    version = MlflowClient().get_model_version_by_alias(NAME, ALIAS).version
    state["model"] = mlflow.xgboost.load_model(f"models:/{NAME}/{version}")
    state["version"] = version
    MODEL_INFO.labels(version).set(1)
    collector = PerformanceCollector(TRAFFIC_DB) if TRAFFIC_DB else None
    if collector:
        REGISTRY.register(collector)
    try:
        yield
    finally:
        if collector:
            REGISTRY.unregister(collector)


app = FastAPI(title="fraud-scoring", lifespan=lifespan)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = route.path if route else "unmatched"
    LATENCY.labels(path).observe(time.perf_counter() - start)
    REQUESTS.labels(path, str(response.status_code)).inc()
    return response


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["version"]}


@app.post("/predict")
def predict(tx: Transaction):
    features = tx.model_dump()
    row = pd.DataFrame([features], columns=state["model"].feature_names_in_)
    proba = float(state["model"].predict_proba(row)[:, 1][0])
    is_fraud = proba >= THRESHOLD
    transaction_id = str(uuid4())
    if TRAFFIC_DB:
        traffic.record(TRAFFIC_DB, transaction_id, state["version"], proba, is_fraud, features)
    PREDICTIONS.labels("fraud" if is_fraud else "legit").inc()
    SCORES.observe(proba)
    return {
        "transaction_id": transaction_id,
        "fraud_probability": proba,
        "is_fraud": is_fraud,
        "model_version": state["version"],
    }
