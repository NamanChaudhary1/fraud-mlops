import argparse
import math
import os

import mlflow
from mlflow import MlflowClient

NAME, ALIAS, METRIC = "fraud-model", "production", "pr_auc"
MIN_DELTA = 0.005
REGRESSION_TOL = 0.01


def score(client, version):
    value = client.get_run(version.run_id).data.metrics[METRIC]
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {METRIC} for v{version.version}")
    return value


def gate(client, version, run_id, dry_run=False):
    candidate = client.get_model_version(NAME, version)
    if candidate.run_id != run_id:
        raise ValueError("Candidate version does not belong to the requested run")
    candidate_score = score(client, candidate)
    champion_version = client.get_registered_model(NAME).aliases.get(ALIAS)
    champion_score = None
    if champion_version is not None:
        champion = client.get_model_version(NAME, champion_version)
        champion_score = score(client, champion)

    if champion_score is None or candidate_score >= champion_score + MIN_DELTA:
        decision = "Would promote" if dry_run else "Promoted"
        if not dry_run:
            client.set_registered_model_alias(NAME, ALIAS, candidate.version)
    elif candidate_score < champion_score - REGRESSION_TOL:
        decision = "Blocked regression"
    else:
        decision = "Kept champion"

    previous = f"v{champion_version} ({champion_score:.6f})" if champion_score is not None else "None"
    production = client.get_registered_model(NAME).aliases.get(ALIAS)
    summary = (
        f"## Model gate{' (dry run)' if dry_run else ''}\n\n"
        f"- Candidate v{candidate.version} ({candidate_score:.6f}), run `{run_id}`\n"
        f"- Previous production {previous}\n"
        f"- Decision **{decision}**\n"
        f"- Production after check {f'v{production}' if production is not None else 'None'}\n"
    )
    print(summary)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as stream:
            stream.write(summary)
    return int(decision == "Blocked regression")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return gate(MlflowClient(), args.version, args.run_id, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
