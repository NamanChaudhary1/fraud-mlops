import os
import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

NAME, ALIAS, METRIC = "fraud-model", "production", "pr_auc"
MIN_DELTA = 0.005      # improvement needed to replace the champion
REGRESSION_TOL = 0.01  # drop allowed before we call it a regression
DRY_RUN = "--dry-run" in sys.argv

client = MlflowClient()
versions = client.search_model_versions(f"name='{NAME}'")
candidate = max(versions, key=lambda v: int(v.version))
cand_score = client.get_run(candidate.run_id).data.metrics[METRIC]


def promote(reason):
    if DRY_RUN:
        print(f"[dry-run] Would promote v{candidate.version}: {reason}")
    else:
        client.set_registered_model_alias(NAME, ALIAS, candidate.version)
        print(f"Promoted v{candidate.version}: {reason}")


try:
    champion = client.get_model_version_by_alias(NAME, ALIAS)
except Exception:
    champion = None

if champion is None:
    promote(f"no champion yet ({cand_score:.4f})")
    sys.exit(0)

if champion.version == candidate.version:
    print(f"v{candidate.version} is already production. Nothing to do.")
    sys.exit(0)

champ_score = client.get_run(champion.run_id).data.metrics[METRIC]
msg = f"candidate {cand_score:.4f} vs champion {champ_score:.4f}"

if cand_score >= champ_score + MIN_DELTA:
    promote(msg)
elif cand_score >= champ_score - REGRESSION_TOL:
    print(f"No meaningful change, champion stays. {msg}")
else:
    print(f"REGRESSION, blocking. {msg}")
    sys.exit(1)