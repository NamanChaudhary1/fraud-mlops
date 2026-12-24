import argparse
import json
import os
from pathlib import Path

import mlflow
import mlflow.xgboost

from src.data import load_split
from src.model import MODEL_NAME, PARAMS, evaluate, fit_candidate, training_fingerprint


def train():
    X_tr, y_tr, X_te, y_te = load_split(validate=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run():
        mlflow.set_tag("training_fingerprint", training_fingerprint())
        model = fit_candidate(X_tr, y_tr)
        metrics = evaluate(model, X_te, y_te)
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        info = mlflow.xgboost.log_model(model, name="model", registered_model_name=MODEL_NAME)
        if info.registered_model_version is None:
            raise RuntimeError("MLflow did not return a registered version")

    Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    release = {"version": str(info.registered_model_version), "run_id": info.run_id}
    print(f"Run {info.run_id}, registered {MODEL_NAME} v{info.registered_model_version}")
    print(f"Average precision {metrics['pr_auc']:.6f}, recall@p80 {metrics['recall_at_precision_80']:.6f}")
    if output := os.getenv("GITHUB_OUTPUT"):
        with open(output, "a") as stream:
            for key, value in release.items():
                print(f"{key}={value}", file=stream)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true", help="Pin this run for verification in CI")
    args = parser.parse_args()
    release = train()
    if args.release:
        Path("model-release.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
