# Fraud Detection MLOps

[![CI](https://github.com/NamanChaudhary1/fraud-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NamanChaudhary1/fraud-mlops/actions/workflows/ci.yml)

A credit card fraud classifier with versioned data, an automated model promotion gate, and a local scoring and monitoring stack. The project follows a transaction from a FastAPI request to a stored prediction, then checks recent traffic for changes in its feature distributions.

**Model v10 reached 0.8239 average precision** on the final 56,962 transactions, up from 0.8171 for v3. At the default threshold of 0.5, v10 caught 57 of 75 frauds and flagged 11 legitimate transactions. The [serving check](scripts/check_serving.py) compares the active API version with offline inference.

[Architecture](#architecture) · [Run locally](#run-locally) · [Live drift demo](#live-drift-demo) · [Delayed labels](#delayed-labels) · [Training and release](#training-and-release) · [Experiments](#experiments)

## Architecture

```mermaid
flowchart TD
    subgraph Cloud["GitHub Actions and DagsHub"]
        CI["Pull request or push to main"] --> Tests["pytest"]
        Tests -->|"Model inputs or release changed"| Pull["DVC pull"]
        Retrain["Manual or API retraining dispatch"] --> Pull
        Data[("DagsHub DVC remote")] --> Pull
        Pull --> Validate["Validate schema, values and class counts"]
        Validate -->|"Training inputs changed"| Train["XGBoost training and chronological evaluation"]
        Validate -->|"Pinned release"| Verify["Verify run, inputs and holdout metrics"]
        Registry --> Verify
        Verify --> Gate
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
        Prom -->|"Firing alerts"| Alertmanager["Local Alertmanager"]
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
| Alertmanager | [Active alerts](http://localhost:9093/#/alerts) · [Prometheus rule states](http://localhost:9090/alerts) |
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

## Local alerts

Prometheus evaluates the [alert rules](monitoring/alerts.yml) every five seconds and sends firing alerts to [Alertmanager](http://localhost:9093/#/alerts). The [local receiver](monitoring/alertmanager.yml) displays alerts in the UI. External notifications require a configured destination.

| Alert | Condition | Duration |
| --- | --- | --- |
| API unavailable | Failed metrics scrapes | 30 seconds |
| High prediction latency | One-minute p95 above 250 ms with at least 20 requests | 1 minute |
| Low recall | Below 75% with at least 20 confirmed frauds for the version | 1 minute |
| Low precision | Below 80% with at least 20 labeled fraud predictions for the version | 1 minute |

The thresholds are demo settings. The two model alerts use the same retained, labeled predictions as Grafana. The 1,000-row example has six confirmed frauds and four flags, so both model alerts stay inactive.

To verify firing and recovery with synthetic samples, run the [rule tests](monitoring/alerts.test.yml) from the repository root.

```bash
docker run --rm -v "${PWD}/monitoring/alerts.yml:/rules/alerts.yml:ro" -v "${PWD}/monitoring/alerts.test.yml:/rules/alerts.test.yml:ro" --entrypoint /bin/promtool prom/prometheus:latest test rules /rules/alerts.test.yml
```

## Training and release

The [DVC pipeline](dvc.yaml) runs validation before training. The [data loader](src/data.py) uses a stable time sort, preserving source order for tied timestamps, and reserves the latest 20% for evaluation. The training period contains 417 frauds in 227,845 transactions. The [model](src/model.py) uses 28 anonymized features and Amount. Time determines the split. The API selects the columns expected by the loaded version, including Time for older models.

To run an isolated experiment, use a shell without remote MLflow credentials. Training defaults to a local SQLite registry. Each training run prints its run ID and registered version.

```bash
dvc repro
python -m src.promote --version "$VERSION" --run-id "$RUN_ID" --dry-run
```

Set `VERSION` and `RUN_ID` from the training output. Use `dvc repro --force train` for a fresh run when DVC reports that the pipeline is current. Remove `--dry-run` to apply the decision to the configured registry. A first release initializes the alias.

To propose an exact artifact, configure the shared MLflow registry and run the following commands. On Windows, set `PYTHONIOENCODING=utf-8` before running MLflow so its console links print correctly.

```bash
python -m src.train --release
python -m src.promote --release model-release.json --dry-run
```

Commit the [release manifest](model-release.json) with the corresponding training inputs. CI downloads that exact version, checks its run ID and the SHA-256 fingerprint of the data, training code and requirements, then recomputes both holdout metrics. Any mismatch blocks the release.

| Trigger | Behavior |
| --- | --- |
| Every pull request or push to main | Python tests and Prometheus rule tests |
| Model inputs changed | Pull data, validate and train a candidate |
| Release manifest changed | Pull data, validate and verify the pinned artifact |
| Model check on a pull request | Dry-run gate |
| Model check on main | Production gate |
| Retraining dispatch | Data pull, validation, training and production gate |

Both workflows require `DAGSHUB_USER` and `DAGSHUB_TOKEN` in GitHub Actions. Production jobs share a concurrency group. The gate checks that the candidate belongs to the supplied run, then compares average precision against the current champion.

- Promote an improvement of at least 0.005.
- Keep the champion for smaller improvements or a drop of at most 0.01.
- Fail the job on a larger regression.

The job summary records both scores, the decision and the resulting production version. [CI run #11](https://github.com/NamanChaudhary1/fraud-mlops/actions/runs/51643784328) shows a blocked regression. [Retraining run #1](https://github.com/NamanChaudhary1/fraud-mlops/actions/runs/46294212142) shows a dispatch after injected drift.

## Experiments

The registry metric `pr_auc` is scikit-learn average precision. Recall at 80% precision is the best recall across thresholds that achieve at least 80% precision. The API uses a fixed threshold of 0.5 by default.

| Model | Average precision | Recall at ≥80% precision | Precision at 0.5 | Recall at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| v3 | 0.8171 | 78.7% | 89.2% | 77.3% |
| v8 and v9 | 0.8058 | 78.7% | 87.5% | 74.7% |
| v10 | 0.8239 | 80.0% | 83.8% | 76.0% |

**Why the score repeated.** The earlier workflow retrained on every push. Versions 8 and 9 used the same data, model settings and seed. Their 0.0113 drop from v3 exceeded the regression tolerance. With 160,215 repeated timestamp entries, changing the ordering of tied rows also changed the fitted model. Stable sorting removes that source of variation.

**Candidate selection.** Three expanding training windows used the next 20% of the training period for validation, starting with the earliest 40%. Mean validation average precision rose from 0.7643 for the baseline to 0.7920 for v10. The selected model uses depth 4, positive weight 30, half the features per tree, minimum child weight 3 and 512 histogram bins.

**Artifact verification.** Training that configuration independently on Linux gave 0.8058. Scoring the Windows-trained artifact on Linux reproduced 0.823897 exactly. The remaining training variation is unresolved. The pinned version clears the 0.822126 target against v3. At 0.5 it catches one fewer fraud and produces four additional false positives. A fresh labeled period is needed to assess whether the ranking improvement generalizes.

## Limits and next steps

- **Static data.** Retraining uses the same DVC snapshot. The delayed-label demo simulates feedback using historical labels.
- **Small holdout.** One additional fraud changes recall by 1.33 percentage points. Use fresh labeled periods for future model comparisons and select the threshold on a separate validation window.
- **Local monitoring.** PSI measures input shifts. Delayed labels are needed to measure changes in fraud detection performance. The SQLite log is bounded and the watcher runs on demand.
- **Deployment.** Add Locust load tests and a Helm deployment on kind. A transaction-history feature store would require customer identifiers, which the [credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) lacks.
