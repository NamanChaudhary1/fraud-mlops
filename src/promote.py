import sys
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
NAME, ALIAS, METRIC, MIN_DELTA = "fraud-model", "production", "pr_auc", 0.005

client = MlflowClient()
versions = client.search_model_versions(f"name='{NAME}'")
candidate = max(versions, key=lambda v: int(v.version))
cand_score = client.get_run(candidate.run_id).data.metrics[METRIC]

try:
    champion = client.get_model_version_by_alias(NAME, ALIAS)
except Exception:
    champion = None

if champion is None:
    client.set_registered_model_alias(NAME, ALIAS, candidate.version)
    print(f"No champion yet. Promoted v{candidate.version} ({cand_score:.4f})")
    sys.exit(0)

if champion.version == candidate.version:
    print(f"v{candidate.version} is already production. Nothing to do.")
    sys.exit(0)

champ_score = client.get_run(champion.run_id).data.metrics[METRIC]
if cand_score >= champ_score + MIN_DELTA:
    client.set_registered_model_alias(NAME, ALIAS, candidate.version)
    print(f"Promoted v{candidate.version}: {cand_score:.4f} vs {champ_score:.4f}")
else:
    print(f"Rejected v{candidate.version}: {cand_score:.4f} vs {champ_score:.4f}")
    sys.exit(1)