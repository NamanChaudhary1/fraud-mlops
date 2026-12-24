import json
import os
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data import load_split

X_tr, y_tr, X_te, y_te = load_split(validate=True)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("fraud-detection")

params = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.1,
    "scale_pos_weight": float((y_tr == 0).sum() / (y_tr == 1).sum()),
    "eval_metric": "aucpr",
    "random_state": 42,
}

with mlflow.start_run():
    model = XGBClassifier(**params).fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pr_auc = average_precision_score(y_te, proba)
    prec, rec, _ = precision_recall_curve(y_te, proba)
    recall_at_p80 = rec[prec >= 0.80].max() if (prec >= 0.80).any() else 0.0

    metrics = {
        "pr_auc": float(pr_auc),
        "recall_at_precision_80": float(recall_at_p80),
    }

    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    info = mlflow.xgboost.log_model(model, name="model", registered_model_name="fraud-model")
    if info.registered_model_version is None:
        raise RuntimeError("MLflow did not return a registered version")
    print(f"Run {info.run_id}, registered fraud-model v{info.registered_model_version}")
    if output := os.getenv("GITHUB_OUTPUT"):
        with open(output, "a") as stream:
            print(f"version={info.registered_model_version}", file=stream)
            print(f"run_id={info.run_id}", file=stream)

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"PR-AUC: {pr_auc:.4f}  recall@p80: {recall_at_p80:.4f}")
