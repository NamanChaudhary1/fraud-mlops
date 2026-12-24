import hashlib
from pathlib import Path

from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

MODEL_NAME = "fraud-model"
PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.1,
    "scale_pos_weight": 30.0,
    "min_child_weight": 3,
    "max_bin": 512,
    "colsample_bytree": 0.5,
    "eval_metric": "aucpr",
    "random_state": 42,
    "n_jobs": 4,
}


def training_fingerprint():
    """Hash the training inputs, normalizing line endings across Git checkouts."""
    digest = hashlib.sha256()
    for path in ("src/data.py", "src/validate.py", "src/model.py", "src/train.py", "requirements.txt"):
        digest.update(path.encode())
        digest.update(Path(path).read_text(encoding="utf-8").encode())
    with open("data/creditcard.csv", "rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_candidate(features, labels):
    # Time defines the evaluation split. The elapsed time of a transaction is dataset-specific.
    return XGBClassifier(**PARAMS).fit(features.drop(columns="Time"), labels)


def evaluate(model, features, labels):
    scores = model.predict_proba(features[model.feature_names_in_])[:, 1]
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "recall_at_precision_80": float(recall[precision >= 0.80].max()),
    }
