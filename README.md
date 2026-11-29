# Fraud Detection MLOps

An end-to-end MLOps project built entirely on free tooling. It trains a fraud classifier on the public Kaggle credit-card dataset, and wraps it in the operational machinery a production model needs: data versioning, experiment tracking, a model registry, an automated promotion gate in CI, a containerised scoring API, a metrics dashboard, drift detection, and a gated retraining trigger.

The goal is the **operational loop**, not model accuracy. The model is deliberately a small XGBoost classifier so every stage stays free and reproducible.

> **Read this first:** the drift scenarios in this repo are *simulated* and the dataset is *static*, so the retraining loop is wired and tested but does not learn anything new. See [Known limitations](#known-limitations).

## Architecture
<mxfile host="app.diagrams.net"><diagram id="arch" name="Architecture"><mxGraphModel dx="1400" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1600" pageHeight="1250" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/><mxCell id="title" value="Fraud Detection MLOps: target architecture (built vs planned)" style="text;html=1;fontSize=24;fontStyle=1;align=left;" vertex="1" parent="1"><mxGeometry x="40" y="14" width="1100" height="36" as="geometry"/></mxCell><mxCell id="subtitle" value="Built: 18 of 29 components (62%). 13 working, 5 working with known limitations (amber). Planned: 11 (dashed grey). Drift in the demo is simulated; the dataset is static." style="text;html=1;fontSize=13;align=left;whiteSpace=wrap;" vertex="1" parent="1"><mxGeometry x="40" y="52" width="1420" height="30" as="geometry"/></mxCell><mxCell id="lane0" value="1 · Data &amp; versioning" style="rounded=0;whiteSpace=wrap;html=1;verticalAlign=top;fontStyle=1;fontSize=14;fillColor=#fafafa;strokeColor=#bbbbbb;" vertex="1" parent="1"><mxGeometry x="40" y="100" width="300" height="1000" as="geometry"/></mxCell><mxCell id="lane1" value="2 · Training, CI/CD &amp; registry" style="rounded=0;whiteSpace=wrap;html=1;verticalAlign=top;fontStyle=1;fontSize=14;fillColor=#fafafa;strokeColor=#bbbbbb;" vertex="1" parent="1"><mxGeometry x="380" y="100" width="340" height="1000" as="geometry"/></mxCell><mxCell id="lane2" value="3 · Serving" style="rounded=0;whiteSpace=wrap;html=1;verticalAlign=top;fontStyle=1;fontSize=14;fillColor=#fafafa;strokeColor=#bbbbbb;" vertex="1" parent="1"><mxGeometry x="760" y="100" width="300" height="1000" as="geometry"/></mxCell><mxCell id="lane3" value="4 · Monitoring &amp; feedback loop" style="rounded=0;whiteSpace=wrap;html=1;verticalAlign=top;fontStyle=1;fontSize=14;fillColor=#fafafa;strokeColor=#bbbbbb;" vertex="1" parent="1"><mxGeometry x="1100" y="100" width="360" height="1000" as="geometry"/></mxCell><mxCell id="a1" value="Kaggle credit-card fraud data&#10;(284k txns, 0.17% fraud)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="150" width="240" height="64" as="geometry"/></mxCell><mxCell id="a2" value="DVC&#10;dvc.yaml · .dvc pointers · dvc.lock" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="250" width="240" height="64" as="geometry"/></mxCell><mxCell id="a3" value="DagsHub storage&#10;(DVC remote)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="350" width="240" height="64" as="geometry"/></mxCell><mxCell id="a4" value="Data validation&#10;schema / range checks" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="470" width="240" height="64" as="geometry"/></mxCell><mxCell id="a5" value="Online feature store&#10;(Redis)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="570" width="240" height="64" as="geometry"/></mxCell><mxCell id="a6" value="Fresh labelled data ingestion&#10;(delayed chargeback labels)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="70" y="670" width="240" height="64" as="geometry"/></mxCell><mxCell id="b1" value="GitHub repo&#10;code · dvc.lock · workflows" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="150" width="280" height="64" as="geometry"/></mxCell><mxCell id="b2" value="GitHub Actions CI&#10;pytest · pinned deps · dvc pull" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="250" width="280" height="64" as="geometry"/></mxCell><mxCell id="b3" value="Train XGBoost (src/train.py)&#10;time-based split · scale_pos_weight" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="350" width="280" height="64" as="geometry"/></mxCell><mxCell id="b4" value="MLflow tracking + model registry&#10;(hosted on DagsHub)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="450" width="280" height="64" as="geometry"/></mxCell><mxCell id="b5" value="Promotion gate (src/promote.py)&#10;PR-AUC · +0.005 promote · -0.01 block" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="550" width="280" height="64" as="geometry"/></mxCell><mxCell id="b6" value="Alias: fraud-model@production" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="650" width="280" height="64" as="geometry"/></mxCell><mxCell id="b7" value="Retrain workflow&#10;workflow_dispatch → train + gate" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="410" y="750" width="280" height="64" as="geometry"/></mxCell><mxCell id="c1" value="FastAPI scoring service&#10;/predict · /health · /metrics&#10;(threshold 0.5 = placeholder)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="150" width="240" height="64" as="geometry"/></mxCell><mxCell id="c2" value="Docker image&#10;python:3.10-slim" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="250" width="240" height="64" as="geometry"/></mxCell><mxCell id="c3" value="Docker Compose stack&#10;api + prometheus + grafana" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="350" width="240" height="64" as="geometry"/></mxCell><mxCell id="c4" value="Shadow / canary rollout" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="470" width="240" height="64" as="geometry"/></mxCell><mxCell id="c5" value="Load test (Locust)&#10;p95 latency target" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="570" width="240" height="64" as="geometry"/></mxCell><mxCell id="c6" value="Kubernetes (kind) + Helm" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="670" width="240" height="64" as="geometry"/></mxCell><mxCell id="c7" value="Public demo deploy&#10;(Render / Fly.io)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="790" y="770" width="240" height="64" as="geometry"/></mxCell><mxCell id="d1" value="Replay script (monitoring/replay.py)&#10;simulated traffic + injected drift" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="150" width="300" height="64" as="geometry"/></mxCell><mxCell id="d2" value="Prometheus&#10;scrapes /metrics every 5s" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="250" width="300" height="64" as="geometry"/></mxCell><mxCell id="d3" value="Grafana dashboard&#10;rate · p95 · fraud share · score · version" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="350" width="300" height="64" as="geometry"/></mxCell><mxCell id="d4" value="PSI drift check (psi_check.py)&#10;OK / WARN / CRITICAL → dispatch" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="450" width="300" height="64" as="geometry"/></mxCell><mxCell id="d5" value="Evidently drift reports (HTML)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="550" width="300" height="64" as="geometry"/></mxCell><mxCell id="d6" value="Request + prediction log store" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="650" width="300" height="64" as="geometry"/></mxCell><mxCell id="d7" value="Scheduled drift job&#10;(cron / Actions schedule)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="750" width="300" height="64" as="geometry"/></mxCell><mxCell id="d8" value="Delayed-label performance monitoring" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="850" width="300" height="64" as="geometry"/></mxCell><mxCell id="d9" value="Alerting (Alertmanager / Slack)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="1130" y="950" width="300" height="64" as="geometry"/></mxCell><mxCell id="e1" value="dvc add" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="a1" target="a2"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e2" value="dvc push" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="a2" target="a3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e3" value="push / PR" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b1" target="b2"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e4" value="dvc pull" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="a3" target="b2"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e5" value="run" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b2" target="b3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e6" value="log run + model" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b3" target="b4"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e7" value="candidate vs champion" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b4" target="b5"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e8" value="promote if better" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b5" target="b6"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e9" value="load @production at startup" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b6" target="c1"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e10" value="containerised" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="c1" target="c2"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e11" value="composed" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="c2" target="c3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e12" value="POST /predict" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d1" target="c1"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e13" value="scrape /metrics" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d2" target="c1"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e14" value="datasource" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d2" target="d3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e15" value="replayed CSVs" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d1" target="d4"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e16" value="replayed CSVs" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d1" target="d5"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e17" value="CRITICAL → dispatch" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="d4" target="b7"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="e18" value="retrain" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;" edge="1" parent="1" source="b7" target="b3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p1" value="validate before train" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="a4" target="b3"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p2" value="new data versions" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="a6" target="a2"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p3" value="online features" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="a5" target="c1"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p4" value="log requests + scores" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="c1" target="d6"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p5" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="d6" target="d7"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p6" value="scheduled run" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="d7" target="d4"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p7" value="join with labels" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="d6" target="d8"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p8" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="d8" target="d9"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p9" value="deploy" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="c2" target="c6"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p10" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="c6" target="c4"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p11" value="load" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="c5" target="c1"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="p12" value="deploy" style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;html=1;endArrow=block;endFill=1;fontSize=10;strokeColor=#555555;dashed=1;strokeColor=#999999;fontColor=#888888;" edge="1" parent="1" source="c2" target="c7"><mxGeometry relative="1" as="geometry"/></mxCell><mxCell id="lg1" value="Built and working" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;" vertex="1" parent="1"><mxGeometry x="40" y="1130" width="200" height="36" as="geometry"/></mxCell><mxCell id="lg2" value="Built, known limitation (see README)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;" vertex="1" parent="1"><mxGeometry x="270" y="1130" width="260" height="36" as="geometry"/></mxCell><mxCell id="lg3" value="Planned (phase 2/3)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;dashed=1;fontColor=#666666;fontSize=12;" vertex="1" parent="1"><mxGeometry x="560" y="1130" width="200" height="36" as="geometry"/></mxCell><mxCell id="lgn" value="Solid arrows: implemented flow. Dashed arrows: planned flow." style="text;html=1;fontSize=12;align=left;" vertex="1" parent="1"><mxGeometry x="790" y="1136" width="500" height="24" as="geometry"/></mxCell></root></mxGraphModel></diagram></mxfile>
[architecture.drawio](https://github.com/user-attachments/files/35580756/architecture.drawio)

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
