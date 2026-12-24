import pandas as pd
import pytest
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


def test_equal_timestamps_preserve_source_order(tmp_path):
    path = tmp_path / "ties.csv"
    pd.DataFrame({
        "Time": [1] * 50 + [0] * 50,
        "V1": range(100),
        "Class": [0, 1] * 50,
    }).to_csv(path, index=False)
    train, _, test, _ = load_split(path)
    assert list(train.V1) + list(test.V1) == list(range(50, 100)) + list(range(50))


@pytest.fixture
def transactions():
    features = {f"V{i}": [0.0] * 10 for i in range(1, 29)}
    return pd.DataFrame({
        "Time": range(10),
        **features,
        "Amount": [1.0] * 10,
        "Class": [0, 1] * 5,
    })


@pytest.mark.parametrize("column, value, message", [
    ("Amount", -1, "Amount must be non-negative"),
    ("Time", -1, "Time must be non-negative"),
    ("V1", float("nan"), "V1 contains missing"),
    ("V2", float("inf"), "V2 contains missing"),
    ("Class", 2, "Class must be 0 or 1"),
    ("V3", "bad", "V3 must be numeric"),
])
def test_invalid_values_stop_training_split(tmp_path, transactions, column, value, message):
    path = tmp_path / "transactions.csv"
    transactions[column] = value
    transactions.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_split(path, validate=True)


def test_missing_feature_stops_training_split(tmp_path, transactions):
    path = tmp_path / "transactions.csv"
    transactions.drop(columns="V28").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Expected columns"):
        load_split(path, validate=True)


def test_single_class_holdout_stops_training_split(tmp_path, transactions):
    path = tmp_path / "transactions.csv"
    transactions.loc[8:, "Class"] = 0
    transactions.to_csv(path, index=False)
    with pytest.raises(ValueError, match="test split must contain both classes"):
        load_split(path, validate=True)
