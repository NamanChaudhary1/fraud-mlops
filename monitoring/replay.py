import argparse
import os

import pandas as pd
import requests

from src.data import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--drift", action="store_true")
ap.add_argument("--out", default="monitoring/current.csv")
ap.add_argument("--source", choices=["train", "test"], default="train")
args = ap.parse_args()

os.makedirs("monitoring", exist_ok=True)
X_tr, y_tr, X_te, y_te = load_split()

# Reference data: a sample of what the model was trained on
ref = X_tr.sample(5000, random_state=0)
ref.to_csv("monitoring/reference.csv", index=False)

# Traffic to replay. "train" draws from the same period as the reference
# (rows not in the reference) so a clean run is a true null control.
# "test" draws from the later test period to measure natural temporal shift.
pool = X_tr.drop(ref.index) if args.source == "train" else X_te
sample = pool.sample(args.n, random_state=1).copy()

if args.drift:
    sample["Amount"] *= 3   # simulated: transaction amounts jump
    sample["V14"] += 2      # simulated: an upstream feature shifts

session = requests.Session()
scores = []
ids = []
for rec in sample.to_dict("records"):
    r = session.post("http://localhost:8000/predict", json=rec, timeout=10)
    r.raise_for_status()
    result = r.json()
    scores.append(result["fraud_probability"])
    ids.append(result["transaction_id"])

sample["prediction"] = scores
sample["transaction_id"] = ids
sample.to_csv(args.out, index=False)
print(f"sent {len(sample)} requests, saved {args.out}")
