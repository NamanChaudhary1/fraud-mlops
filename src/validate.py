import json

import numpy as np
import pandas as pd


def validate_transactions(df):
    columns = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
    if list(df.columns) != columns:
        raise ValueError("Expected columns in order: " + ", ".join(columns))
    if df.empty:
        raise ValueError("Transaction dataset is empty")

    for name in columns:
        values = df[name]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            raise ValueError(f"{name} must be numeric")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains missing or non-finite values")

    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Class must be 0 or 1")
    for name in ("Time", "Amount"):
        if (df[name] < 0).any():
            raise ValueError(f"{name} must be non-negative")


if __name__ == "__main__":
    from src.data import load_split

    _, train, _, test = load_split(validate=True)
    report = {
        "train_rows": len(train),
        "train_frauds": int(train.sum()),
        "test_rows": len(test),
        "test_frauds": int(test.sum()),
    }
    with open("validation.json", "w") as output:
        json.dump(report, output, indent=2)
    print(f"Validated {len(train)} training and {len(test)} test transactions")
