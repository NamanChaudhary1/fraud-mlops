# Fraud Detection MLOps

An end-to-end MLOps project built entirely on free tooling. It trains a fraud classifier on the public Kaggle credit-card dataset, and wraps it in the operational machinery a production model needs: data versioning, experiment tracking, a model registry, an automated promotion gate in CI, a containerised scoring API, a metrics dashboard, drift detection, and a gated retraining trigger.

The goal is the **operational loop**, not model accuracy. The model is deliberately a small XGBoost classifier so every stage stays free and reproducible.

> **Read this first:** the drift scenarios in this repo are *simulated* and the dataset is *static*, so the retraining loop is wired and tested but does not learn anything new. See [Known limitations](#known-limitations).

## Architecture
<img width="1422" height="1153" alt="Untitled Diagram drawio" src="https://github.com/user-attachments/assets/35a62b4a-bcb0-47e4-a764-a056a82938e2" />


## MLOps coverage

**18 of 29 planned components are built (62%).** 13 work as intended and 5 work with a known limitation. This is a component count, not a measure of quality, so treat the percentage as a rough guide.

| Stage | Status | What exists |
|---|---|---|
| Data versioning | Done | DVC pointers in Git, data stored on a DagsHub remote |
| Experiment tracking | Done | MLflow on DagsHub, every run logs params and metrics |
| Model registry | Done | Versioned models with a `production` alias |
| CI for ML | Done | Tests, then train, then an automated promotion gate |
| Reproducible pipeline | Partial | One DVC stage (`train`); no ingest or validate stages yet |
| Containerised serving | Done | FastAPI in Docker, loads `models:/fraud-model@production` |
| System monitoring | Done | Prometheus metrics and a provisioned Grafana dashboard |
| Model monitoring | Partial | PSI drift check plus Evidently reports, run on demand, not on live traffic |
| Retraining trigger | Partial | Drift dispatches a retrain workflow; the gate decides promotion |
| Data validation | Planned | Schema and range checks before training |
| Feature store | Planned | Redis for online features |
| Live traffic logging | Planned | The API does not yet log requests for the monitor |
| Performance monitoring with delayed labels | Planned | Needs chargeback-style labels that arrive late |
| Load testing | Planned | Locust against a latency target |
| Kubernetes deployment | Planned | kind and Helm |
| Alerting | Planned | Alertmanager or Slack |

## Results

| Metric | Value | Notes |
|---|---|---|
| PR-AUC (CI-trained model) | 0.8171 | Time-based split, latest 20% as test |
| PR-AUC (local laptop run) | 0.8058 | Same code, data and seed; cause not identified |
| Recall at 80% precision | 0.7867 | |
| Test-period frauds | 75 | Small, so differences under about 0.01 are noise |
| Test frauds scored above 0.5 | 77% | Median fraud score 0.9999; the misses score near zero |
| Serving fidelity | Verified | Offline and API scores for the same row match to 10 digits |
| p95 latency | About 50 to 70 ms | From a sequential replay at about 20 req/s; not a load test |

### Drift experiments

The replay script sends transactions to the live API in three scenarios. "Drift" means `Amount` multiplied by 3 and `V14` shifted by +2.

| Scenario | KS test (share of features flagged) | PSI (worst feature) |
|---|---|---|
| Clean (same period as reference) | 0.03 (1 of 29) | 0.01 |
| Injected drift | 0.10 (`V14`, `V16`, `Amount`) | `V14` 4.15, `Amount` 0.47 |
| Natural (later test period) | 0.97 (28 of 29) | 4 features above 0.25 |

The KS test flagged almost everything in the natural scenario, which made it a poor alarm for this data: at thousands of rows it detects differences too small to matter. PSI measures the *size* of a shift instead, separated the scenarios cleanly, and is what the retrain trigger uses.

## Design decisions

- **Time-based split, not random.** The data is sorted by time and the last 20% is the test set. A random split leaks future patterns into training and inflates scores.
- **PR-AUC and recall at fixed precision, not accuracy.** Fraud is about 0.17% of rows, so an always-"legit" model is 99.8% accurate. `scale_pos_weight` handles the imbalance.
- **Registry aliases, not stages.** MLflow deprecated stages. The API loads `@production`, so promotion or rollback is moving an alias with no redeploy.
- **A gate with three outcomes.** A candidate that beats the champion by at least 0.005 PR-AUC is promoted. One within 0.01 of it leaves the champion in place. One worse by more than 0.01 fails CI. A gate that failed on every non-improvement would be ignored. Both numbers are tied to the noisy 75-fraud test set.
- **CI is the trainer of record.** Champion and candidate are always trained in the same environment, because local and CI scores differ.
- **DagsHub for DVC remote and hosted MLflow.** One free account covers both, and CI can compare against the real production alias.
- **Separate dependency files.** `requirements.txt` (train, CI), `requirements-serve.txt` (image) and `requirements-monitor.txt` (Evidently) keep the serving image small and isolate heavy dependencies.
- **Log-spaced score histogram buckets.** The model's scores span 1e-5 to 1. Linear buckets made the dashboard's score panel show interpolation artifacts instead of data.

## Quick start

Prerequisites: Python 3.10+, Docker Desktop, Git, and free accounts on GitHub and DagsHub.

```bash
git clone https://github.com/<your-username>/fraud-mlops.git
cd fraud-mlops
python -m venv .venv && source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt

# DVC remote credentials (stored locally, never committed)
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>
dvc pull

# Point MLflow at DagsHub (omit these to use a local SQLite registry instead)
export MLFLOW_TRACKING_URI=https://dagshub.com/<dagshub-username>/fraud-mlops.mlflow
export MLFLOW_TRACKING_USERNAME=<dagshub-username>
export MLFLOW_TRACKING_PASSWORD=<dagshub-token>

python -m src.train        # trains and registers a new model version
python -m src.promote      # applies the gate; sets the production alias if it wins
pytest
```

### Run the serving and monitoring stack

Create a `.env` file (it is gitignored) with the three `MLFLOW_*` variables above, then:

```bash
docker compose up --build -d
```

| Service | URL |
|---|---|
| API docs and tester | http://localhost:8000/docs |
| Raw metrics | http://localhost:8000/metrics |
| Prometheus targets | http://localhost:9090/targets |
| Grafana (`admin` / `admin`, local only) | http://localhost:3000 |

### Generate traffic and check for drift

```bash
pip install -r requirements-monitor.txt
python -m monitoring.replay --out monitoring/current_clean.csv
python -m monitoring.replay --drift --out monitoring/current_drift.csv
python -m monitoring.replay --source test --out monitoring/current_natural.csv

python -m monitoring.psi_check                  # prints OK / WARN / CRITICAL per scenario
python -m monitoring.drift_report clean         # writes monitoring/drift_clean.html
python -m monitoring.psi_check drift --trigger  # dispatches the retrain workflow on CRITICAL
```

The `--trigger` flag needs `GITHUB_REPO` (`user/fraud-mlops`) and `GH_DISPATCH_TOKEN` set. Use a fine-grained token limited to this repository with only *Actions: read and write*.

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | Pull request | Tests, `dvc pull`, trains a candidate, runs the gate in dry-run mode |
| `ci.yml` | Push to `main` | Same, then runs the gate for real and may move the `production` alias |
| `retrain.yml` | Manual or API dispatch | Trains and runs the gate; started by the drift check on CRITICAL |

Required GitHub secrets: `DAGSHUB_USER`, `DAGSHUB_TOKEN`. Drift can start a retrain but can never promote a model by itself; promotion always goes through the gate.

## Repository layout

```
src/            data.py (shared split), train.py, promote.py (gate), app.py (API)
monitoring/     replay.py, psi_check.py, drift_report.py, prometheus.yml, grafana/
tests/          unit tests
.github/workflows/   ci.yml, retrain.yml
dvc.yaml        pipeline definition
Dockerfile, docker-compose.yml
docs/           architecture.drawio, architecture.png
```

## Known limitations

These are real, and they matter more than the green boxes.

- **The retraining loop does not learn.** The dataset never changes, so a drift-triggered retrain reproduces the same model and the gate correctly keeps the champion. Closing this needs a data source that grows and delayed labels.
- **Drift is simulated.** The "drift" scenarios are injected by the replay script. The "natural" scenario compares two real periods of the same file, which is a historical shift, not production drift.
- **The test set is tiny.** 75 frauds means the gate catches large regressions only.
- **The PSI CRITICAL cutoff of 1.0 is arbitrary.** It was chosen between two observed cases and has not been validated against model performance. The WARN cutoff of 0.25 is a common rule of thumb.
- **The 0.5 decision threshold is a placeholder.** It should be chosen to hit a target precision on held-out data and logged with the model.
- **Local and CI scores differ** (0.8058 vs 0.8171) and the cause was not identified.
- **The latency numbers are not a load test.** The replay is sequential and caps out near 20 req/s.
- **The Grafana score panel is a proxy.** It shows the score distribution, not feature drift. PSI is not on the dashboard and reads replay files, not live traffic.
- **No data validation step.** A malformed CSV would flow straight into training.
- **Local-only security shortcuts.** Grafana uses `admin`/`admin`, and the Compose file uses `latest` image tags. Pin versions and change credentials before deploying anywhere.
- **The registry accumulates unpromoted candidates** from every PR run.

## Roadmap

1. Log real API requests and predictions, and run the drift check on a schedule against that log.
2. Add unit tests for the promotion gate and the API (the gate currently runs at import time and needs a small refactor to be testable).
3. Split the DVC pipeline into ingest, validate, train and evaluate stages.
4. Choose the decision threshold on held-out data and store it with the model.
5. Add Locust load tests and Prometheus alert rules.
6. Deploy to a local Kubernetes cluster with Helm.
7. Feed in time-windowed data with delayed labels so retraining has something to learn from.

## Tech stack

Python, XGBoost, scikit-learn, MLflow, DVC, DagsHub, FastAPI, Docker and Docker Compose, GitHub Actions, Prometheus, Grafana, Evidently, pytest.
