import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

from src.traffic import recent

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
WARN, CRITICAL = 0.25, 1.0


def psi(r, c, bins=10):
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        rp = np.array([0.0, 1.0, 0.0])
        cp = np.array([(c < edges[0]).mean(), (c == edges[0]).mean(), (c > edges[0]).mean()])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        rp = np.histogram(r, edges)[0] / len(r)
        cp = np.histogram(c, edges)[0] / len(c)
    rp, cp = np.clip(rp, 1e-4, None), np.clip(cp, 1e-4, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def trigger_retrain(reason):
    repo = os.environ["GITHUB_REPO"]            # e.g. your-user/fraud-mlops
    token = os.environ["GH_DISPATCH_TOKEN"]
    r = requests.post(
        f"https://api.github.com/repos/{repo}/actions/workflows/retrain.yml/dispatches",
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json"},
        json={"ref": "main", "inputs": {"reason": reason}},
        timeout=15,
    )
    r.raise_for_status()
    print("  -> retrain workflow dispatched")


def check(ref, cur, name, trigger=False):
    scores = {f: psi(ref[f], cur[f]) for f in FEATURES}
    top_name, top_val = max(scores.items(), key=lambda kv: kv[1])
    level = 2 if top_val > CRITICAL else 1 if top_val > WARN else 0
    n_warn = sum(v > WARN for v in scores.values())
    print(f"[{name}] {['OK', 'WARN', 'CRITICAL'][level]}: worst={top_name} "
          f"({top_val:.2f}), {n_warn} feature(s) over {WARN}", flush=True)
    if level == 2 and trigger:
        trigger_retrain(f"PSI critical on {top_name}={top_val:.2f}")
    return level


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--trigger", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    parser.add_argument("--window", type=int, default=2000)
    args = parser.parse_args()
    if args.watch is not None and (not args.live or args.watch < 1 or args.trigger):
        parser.error("--watch requires --live, a positive interval and manual dispatch")
    if args.live and (args.names or not 500 <= args.window <= 10000):
        parser.error("--live requires a window of 500 to 10000 and no replay names")

    ref = pd.read_csv("monitoring/reference.csv")
    if not args.live:
        names = args.names or ["clean", "drift", "natural"]
        worst = 0
        for name in names:
            cur = pd.read_csv(f"monitoring/current_{name}.csv")
            worst = max(worst, check(ref, cur, name, args.trigger))
        return 2 if worst == 2 else 0

    while True:
        version, cur = recent("monitoring/traffic/predictions.sqlite3", args.window)
        if len(cur) < 500:
            print(f"Waiting for 500 predictions. Found {len(cur)}.", flush=True)
            status = 1
        else:
            level = check(ref, cur, f"live v{version}, n={len(cur)}", args.trigger)
            status = 2 if level == 2 else 0
        if args.watch is None:
            return status
        time.sleep(args.watch)


if __name__ == "__main__":
    sys.exit(main())
