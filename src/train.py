import pandas as pd, mlflow, mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraud-detection")

df = pd.read_csv("data/creditcard.csv").sort_values("Time")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_tr, y_tr = train.drop(columns=["Class"]), train["Class"]
X_te, y_te = test.drop(columns=["Class"]), test["Class"]

params = {
    "n_estimators": 300, "max_depth": 5, "learning_rate": 0.1,
    "scale_pos_weight": float((y_tr == 0).sum() / (y_tr == 1).sum()),
    "eval_metric": "aucpr", "random_state": 42,
}

with mlflow.start_run():
    model = XGBClassifier(**params).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pr_auc = average_precision_score(y_te, proba)
    prec, rec, _ = precision_recall_curve(y_te, proba)
    recall_at_p80 = rec[prec >= 0.80].max() if (prec >= 0.80).any() else 0.0

    mlflow.log_params(params)
    mlflow.log_metrics({"pr_auc": pr_auc, "recall_at_precision_80": recall_at_p80})
    mlflow.xgboost.log_model(model, "model", registered_model_name="fraud-model")
    print(f"PR-AUC: {pr_auc:.4f}  recall@p80: {recall_at_p80:.4f}")