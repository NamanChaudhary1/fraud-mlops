import argparse
import json
import math
import os
from pathlib import Path

import mlflow
import mlflow.xgboost
from mlflow import MlflowClient

from src.data import load_split
from src.model import MODEL_NAME, evaluate, training_fingerprint

NAME, ALIAS, METRIC = MODEL_NAME, "production", "pr_auc"
MIN_DELTA = 0.005
REGRESSION_TOL = 0.01


def score(client, version):
    value = client.get_run(version.run_id).data.metrics[METRIC]
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {METRIC} for v{version.version}")
    return value


def verify_release(client, candidate):
    run = client.get_run(candidate.run_id)
    if run.info.status != "FINISHED":
        raise ValueError("Release training run has not finished")
    if run.data.tags.get("training_fingerprint") != training_fingerprint():
        raise ValueError("Release was trained on different code or data")
    _, _, features, labels = load_split(validate=True)
    model = mlflow.xgboost.load_model(f"models:/{NAME}/{candidate.version}")
    metrics = evaluate(model, features, labels)
    for key, value in metrics.items():
        if not math.isclose(value, run.data.metrics[key], rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Recomputed {key} differs from the registered run")
    print(f"Verified v{candidate.version} on {len(labels)} holdout rows: {metrics}")


def gate(client, version, run_id, dry_run=False, verify=False):
    candidate = client.get_model_version(NAME, version)
    if candidate.run_id != run_id:
        raise ValueError("Candidate version does not belong to the requested run")
    if verify:
        verify_release(client, candidate)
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--version", type=int)
    source.add_argument("--release", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.release:
        if args.run_id:
            parser.error("--release already specifies a run ID")
        release = json.loads(args.release.read_text(encoding="utf-8"))
        args.version = int(release["version"])
        args.run_id = release["run_id"]
    elif not args.run_id:
        parser.error("--version requires --run-id")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return gate(MlflowClient(), args.version, args.run_id, args.dry_run, verify=bool(args.release))


if __name__ == "__main__":
    raise SystemExit(main())
