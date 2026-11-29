import sys

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SHARE_THRESHOLD = 0.3

name = sys.argv[1] if len(sys.argv) > 1 else "clean"   # clean | drift
ref_df = pd.read_csv("monitoring/reference.csv")[FEATURES]
cur_df = pd.read_csv(f"monitoring/current_{name}.csv")[FEATURES]

definition = DataDefinition(numerical_columns=FEATURES)
reference = Dataset.from_pandas(ref_df, data_definition=definition)
current = Dataset.from_pandas(cur_df, data_definition=definition)

report = Report([DataDriftPreset(num_method="ks")])
snapshot = report.run(reference_data=reference, current_data=current)
snapshot.save_html(f"monitoring/drift_{name}.html")

metrics = snapshot.dict()["metrics"]
count = next(m for m in metrics if m["metric_name"].startswith("DriftedColumnsCount"))
share = count["value"]["share"]
drifted = [
    m["metric_name"].split("column=")[1].split(",")[0].rstrip(")")
    for m in metrics
    if m["metric_name"].startswith("ValueDrift") and m["value"] < 0.05
]
print(f"[{name}] drifted share: {share:.2f}  columns: {drifted or 'none'}")
sys.exit(1 if share > SHARE_THRESHOLD else 0)