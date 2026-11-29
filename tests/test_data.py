import pandas as pd
from src.data import load_split

def make_csv(tmp_path):
    df = pd.DataFrame({
        "Time": range(100),
        "V1": range(100),
        "Class": [0] * 90 + [1] * 10,
    })
    path = tmp_path / "toy.csv"
    df.to_csv(path, index=False)
    return str(path)

def test_split_is_chronological(tmp_path):
    X_tr, y_tr, X_te, y_te = load_split(make_csv(tmp_path))
    assert X_tr["Time"].max() < X_te["Time"].min()

def test_split_sizes_and_no_label_leak(tmp_path):
    X_tr, y_tr, X_te, y_te = load_split(make_csv(tmp_path))
    assert len(X_tr) == 80 and len(X_te) == 20
    assert "Class" not in X_tr.columns and "Class" not in X_te.columns