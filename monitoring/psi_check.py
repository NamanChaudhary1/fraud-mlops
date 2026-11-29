import os
import sys

import numpy as np
import pandas as pd
import requests

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
WARN, CRITICAL = 0.25, 1.0


def psi(r, c, bins=10):
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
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


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["clean", "drift", "natural"]
    do_trigger = "--trigger" in sys.argv
    ref = pd.read_csv("monitoring/reference.csv")
    worst_level = 0

    for name in names:
        cur = pd.read_csv(f"monitoring/current_{name}.csv")
        scores = {f: psi(ref[f], cur[f]) for f in FEATURES}
        top_name, top_val = max(scores.items(), key=lambda kv: kv[1])
        level = 2 if top_val > CRITICAL else 1 if top_val > WARN else 0
        worst_level = max(worst_level, level)
        n_warn = sum(v > WARN for v in scores.values())
        print(f"[{name}] {['OK', 'WARN', 'CRITICAL'][level]}: worst={top_name} "
              f"({top_val:.2f}), {n_warn} feature(s) over {WARN}")
        if level == 2 and do_trigger:
            trigger_retrain(f"PSI critical on {top_name}={top_val:.2f}")

    sys.exit(2 if worst_level == 2 else 0)