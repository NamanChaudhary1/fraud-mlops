import argparse
import csv
import os
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import requests

from src.data import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--drift", action="store_true")
ap.add_argument("--out", default="monitoring/current.csv")
ap.add_argument("--source", choices=["train", "test"], default="train")
ap.add_argument("--offset", type=int, help="Start a contiguous time window at this row in the source")
ap.add_argument("--labels", type=Path, help="Write delayed ground truth to a new CSV")
ap.add_argument("--delay-seconds", type=int, default=60)
args = ap.parse_args()
if args.n < 1 or args.delay_seconds < 0 or (args.offset is not None and args.offset < 0):
    ap.error("Use a positive sample size and non-negative offset and delay")
if args.labels and args.drift:
    ap.error("Synthetic feature changes cannot be paired with original labels")
if args.labels and args.labels.resolve() == Path(args.out).resolve():
    ap.error("Use different files for predictions and labels")

os.makedirs("monitoring", exist_ok=True)
X_tr, y_tr, X_te, y_te = load_split()

# Reference data: a sample of what the model was trained on
ref = X_tr.sample(5000, random_state=0)
ref.to_csv("monitoring/reference.csv", index=False)

# Traffic to replay. "train" draws from the same period as the reference
# (rows not in the reference) so a clean run is a true null control.
# "test" draws from the later test period to measure natural temporal shift.
pool = X_tr.drop(ref.index) if args.source == "train" else X_te
if args.offset is None:
    sample = pool.sample(args.n, random_state=1).copy()
else:
    sample = pool.iloc[args.offset:args.offset + args.n].copy()
    if len(sample) != args.n:
        ap.error("The requested time window extends beyond the source split")

if args.drift:
    sample["Amount"] *= 3   # simulated: transaction amounts jump
    sample["V14"] += 2      # simulated: an upstream feature shifts

scores = []
ids = []
truth = y_tr if args.source == "train" else y_te
label_file = args.labels.open("x", newline="") if args.labels else nullcontext()
with requests.Session() as session, label_file as stream:
    if stream:
        writer = csv.writer(stream)
        writer.writerow(["transaction_id", "Class", "available_at"])
    for index, rec in zip(sample.index, sample.to_dict("records")):
        r = session.post("http://localhost:8000/predict", json=rec, timeout=10)
        r.raise_for_status()
        result = r.json()
        scores.append(result["fraud_probability"])
        ids.append(result["transaction_id"])
        if stream:
            writer.writerow([ids[-1], int(truth.loc[index]), time.time() + args.delay_seconds])

sample["prediction"] = scores
sample["transaction_id"] = ids
sample.to_csv(args.out, index=False)
print(f"sent {len(sample)} requests, saved {args.out}")
if args.labels:
    print(f"Delayed labels saved to {args.labels}")
