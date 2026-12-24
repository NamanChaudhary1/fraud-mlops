# Fraud Detection MLOps

[![CI](https://github.com/NamanChaudhary1/fraud-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NamanChaudhary1/fraud-mlops/actions/workflows/ci.yml)

A credit card fraud classifier with versioned data, an automated model promotion gate, and a local scoring and monitoring stack. The project follows a transaction from a FastAPI request to a stored prediction, then checks recent traffic for changes in its feature distributions.

**Production model v3 caught 58 of 75 frauds** in the final 56,962 transactions at the default threshold of 0.5. It flagged 65 transactions, including 7 false positives. The [serving check](scripts/check_serving.py) also confirmed that two live predictions matched offline inference using the exact version reported by the API.

[Architecture](#architecture) · [Run locally](#run-locally) · [Live drift demo](#live-drift-demo) · [Delayed labels](#delayed-labels) · [Training and release](#training-and-release) · [Experiments](#experiments)

## Architecture

```mermaid
flowchart TD
    subgraph Cloud["GitHub Actions and DagsHub"]
        CI["Pull request or push to main"] --> Tests["pytest"]
        Tests --> Pull["DVC pull"]
        Retrain["Manual or API retraining dispatch"] --> Pull
        Data[("DagsHub DVC remote")] --> Pull
        Pull --> Validate["Validate schema, values and class counts"]
        Validate --> Train["XGBoost training and chronological evaluation"]
        Train --> Registry[("MLflow runs and registered versions")]
        Train --> Gate["Gate for this run ID and model version"]
        Registry --> Gate
        Gate --> Summary["GitHub Actions job summary"]
        Gate -->|"Eligible main or retrain candidate"| Alias["production alias"]
    end

    subgraph Local["Local Docker Compose and host tools"]
        Alias -->|"Resolve once at startup"| API["FastAPI loads exact model version"]
        Client["Client or replay script"] -->|"POST /predict"| API
        API -->|"Score, decision, transaction ID and version"| Client
        API --> Store[("SQLite prediction log")]
        Client -->|"Replay only"| Pending["Delayed ground truth CSV"]
        Pending --> Reveal["Label importer"]
        Reveal -->|"Join by transaction ID"| Store
        Store -->|"Labeled outcomes by version"| API
        API -->|"/metrics every 5 seconds"| Prom["Prometheus"]
        Prom --> Grafana["Grafana Fraud Scoring dashboard"]
        Client --> Ref["Replay reference sample"]
        Ref --> PSI["Host PSI check"]
        Store --> PSI
        PSI -->|"Critical and explicit trigger"| Retrain
    end
```

The API resolves the alias and loads that specific version at startup. After an alias change, restart the API to serve the new model. Grafana shows request rate, p95 latency, flagged share, score percentiles and model version. The separate PSI process reads the prediction log from the host.

## Run locally

Use Python 3.10, Docker Compose, and a DagsHub account with access to the dataset and MLflow registry. Run commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt -r requirements-monitor.txt
pytest
```

Create a gitignored `.env` file for Compose. Replace the placeholders with your DagsHub credentials.

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/NamanChaudhary1/fraud-mlops.mlflow
MLFLOW_TRACKING_USERNAME=your_username
MLFLOW_TRACKING_PASSWORD=your_token
```

```bash
docker compose up --build -d
curl http://localhost:8000/health
```

| Service | Address |
| --- | --- |
| FastAPI | [Interactive API docs](http://localhost:8000/docs) · [Metrics](http://localhost:8000/metrics) |
| Prometheus | [Scrape targets](http://localhost:9090/targets) |
| Grafana | [Fraud Scoring](http://localhost:3000/d/fraud-scoring) · Local login `admin` / `admin` |

For replay and offline evaluation, configure the DVC remote locally and pull the CSV. The commands below use Bash. Export the three MLflow variables in the host shell as well when running the serving check.

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user "$MLFLOW_TRACKING_USERNAME"
dvc remote modify origin --local password "$MLFLOW_TRACKING_PASSWORD"
dvc pull
python -m scripts.check_serving
```

The check reads the serving version from `/health`, evaluates that model on the holdout, and compares live and offline predictions for one legitimate and one fraudulent transaction. Set the same `THRESHOLD` in the shell and Compose if you override the default.

## Live drift demo

Compose enables prediction logging in `monitoring/traffic/predictions.sqlite3`. Each successful request records its generated ID, timestamp, model version, score, decision and input features. The log retains the latest 10,000 predictions across restarts. Use synthetic or public data for this demo.

The replay script creates a fixed reference of 5,000 training rows. Run these commands in order to compare two windows of 500 actual API requests.

```bash
python -m monitoring.replay --n 500 --out monitoring/current_clean.csv
python -m monitoring.psi_check --live --window 500
python -m monitoring.replay --n 500 --drift --out monitoring/current_drift.csv
python -m monitoring.psi_check --live --window 500
```

| Observed window | Largest PSI | Result |
| --- | ---: | --- |
| Clean training-period replay | V20 · 0.04 | OK |
| Amount tripled and V14 increased by 2 | V14 · 4.38 | CRITICAL |

The live check selects the latest model version and uses up to 2,000 of its newest predictions by default. It requires at least 500. PSI compares V1–V28 and Amount against reference quantiles. A score over 0.25 raises a warning and a score over 1.0 is critical. These are demo thresholds. Exit codes are 0 for OK or WARN, 1 for insufficient data and 2 for critical drift.

Run `python -m monitoring.psi_check --live --watch 60` to check once per minute. The watcher reports to the terminal. For a one-time dispatch, set `GITHUB_REPO` to `NamanChaudhary1/fraud-mlops` and `GH_DISPATCH_TOKEN` to a repository token with Actions read/write access, then run `python -m monitoring.psi_check --live --trigger`. Only a critical result triggers retraining.

For historical replay, use `python -m monitoring.replay --source test --out monitoring/current_natural.csv`. Run `python -m monitoring.psi_check` for all three saved scenarios or `python -m monitoring.drift_report natural` for an Evidently HTML report.

## Delayed labels

Replay a chronological holdout window and simulate a 60-second delay before the true fraud labels become available. The API receives only the features. The replay writes each returned transaction ID, the original `Class`, and the earliest arrival time to a separate local CSV. Use a new label filename for each replay.

```bash
python -m monitoring.replay --source test --offset 24000 --n 1000 --out monitoring/current_labeled.csv --labels monitoring/traffic/demo.csv --delay-seconds 60
python -m monitoring.labels monitoring/traffic/demo.csv
```

The importer attaches only labels that are due when it starts. Run it again after the delay to pick up pending rows. Repeated labels are safe to import, conflicting labels roll back the batch, and missing or expired IDs are reported. The simulation uses the original transaction features and excludes injected drift.

Open the [Fraud Scoring dashboard](http://localhost:3000/d/fraud-scoring). Prometheus scrapes every five seconds. The four panels at the bottom show labeled transactions, confirmed frauds, precision and recall by the version that made each prediction. Metrics cover the labeled subset of the latest 10,000 retained predictions. Unlabeled predictions are excluded.

- **Precision** divides confirmed frauds caught by the number of labeled transactions flagged as fraud.
- **Recall** divides confirmed frauds caught by the number of confirmed frauds.

A missing denominator leaves the corresponding rate blank. In a local replay of this 1,000-row window, v3 flagged four transactions and all four were frauds. It missed two of the six confirmed frauds, giving 100% precision and 66.7% recall. This short replay demonstrates the reporting pipeline. Use the full holdout for model comparisons.

## Training and release

The [DVC pipeline](dvc.yaml) runs validation before training. The [data loader](src/data.py) sorts by transaction time and reserves the latest 20% for evaluation. The training period contains 417 frauds in 227,845 transactions. XGBoost weights positive examples using the training class ratio.

To run an isolated experiment, use a shell without remote MLflow credentials. Training defaults to a local SQLite registry. Each training run prints its run ID and registered version.

```bash
dvc repro
python -m src.promote --version "$VERSION" --run-id "$RUN_ID" --dry-run
```

Set `VERSION` and `RUN_ID` from the training output. Remove `--dry-run` to apply the decision to the configured registry. A first release initializes the alias.

| Trigger | Behavior |
| --- | --- |
| Pull request | Tests, data pull, validation, training and dry-run gate |
| Push to main | Same checks with a production gate |
| Retraining dispatch | Data pull, validation, training and production gate |

Both workflows require `DAGSHUB_USER` and `DAGSHUB_TOKEN` in GitHub Actions. Production jobs share a concurrency group. The gate checks that the candidate belongs to the supplied run, then compares average precision against the current champion.

- Promote an improvement of at least 0.005.
- Keep the champion for smaller improvements or a drop of at most 0.01.
- Fail the job on a larger regression.

The job summary records both scores, the decision and the resulting production version. [CI run #9](https://github.com/NamanChaudhary1/fraud-mlops/actions/runs/51638139249) demonstrates validation and training. [Retraining run #1](https://github.com/NamanChaudhary1/fraud-mlops/actions/runs/46294212142) shows a dispatch after injected drift. Both runs predate the job summary.

## Experiments

The registry metric `pr_auc` is scikit-learn average precision. Recall at 80% precision is the best recall across thresholds that achieve at least 80% precision. The API uses a fixed threshold of 0.5 by default.

| Model | Average precision | Recall at ≥80% precision | Precision at 0.5 | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| DagsHub production v3 | 0.8171 | 78.7% | 89.2% | 77.3% |
| Local Windows baseline | 0.8058 | 78.7% | 87.5% | 74.7% |

The same training settings produced different scores across environments. The cause is unresolved. Version 4 matched v3's registered average precision. A new candidate needs at least 0.822126 to clear the current gate. A shallower candidate with reduced class weighting and feature sampling reached 0.8234 on Windows and 0.8132 in the Linux container. Production stays on v3.

## Limits and next steps

- **Static data.** Retraining uses the same DVC snapshot. The delayed-label demo simulates feedback using historical labels.
- **Small holdout.** One additional fraud changes recall by 1.33 percentage points. Use fresh labeled periods for future model comparisons and select the threshold on a separate validation window.
- **Local monitoring.** PSI measures input shifts. Delayed labels are needed to measure changes in fraud detection performance. The SQLite log is bounded and the watcher runs on demand.
- **Deployment.** Add Locust load tests, alert rules and a Helm deployment on kind. A transaction-history feature store would require customer identifiers, which the [credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) lacks.
