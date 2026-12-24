import sqlite3
from contextlib import closing

import pytest

from monitoring.labels import reveal
from src import traffic
from src.performance import PerformanceCollector


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "predictions.sqlite3"
    traffic.initialize(path)
    for key, version, decision in [
        ("a", "3", True), ("b", "3", False), ("c", "3", True),
        ("d", "4", False), ("e", "5", True),
    ]:
        traffic.record(path, key, version, 0.9 if decision else 0.1, decision, {})
    return path


def test_delayed_labels_and_retries(tmp_path, database):
    labels = tmp_path / "labels.csv"
    labels.write_text("transaction_id,Class,available_at\na,1,10\nb,0,20\nunknown,1,10\n")
    assert reveal(labels, database, now=9) == (0, 0, 0, 3)
    assert traffic.performance(database) == []
    assert reveal(labels, database, now=10) == (1, 0, 1, 1)
    assert reveal(labels, database, now=20) == (1, 1, 1, 0)
    assert reveal(labels, database, now=20) == (0, 2, 1, 0)


def test_conflicting_batch_rolls_back(database):
    traffic.attach_labels(database, [("a", 1)])
    with pytest.raises(ValueError, match="Conflicting label"):
        traffic.attach_labels(database, [("b", 1), ("a", 0)])
    assert traffic.performance(database) == [("3", 1, 1, 1, 1)]


def test_metrics_are_grouped_by_serving_version(database):
    traffic.attach_labels(database, [("a", 1), ("b", 1), ("c", 0), ("d", 1), ("e", 0)])
    metrics = {
        family.name: {sample.labels["version"]: sample.value for sample in family.samples}
        for family in PerformanceCollector(database).collect()
    }
    assert metrics["fraud_model_precision"] == {"3": 0.5, "5": 0}
    assert metrics["fraud_model_recall"] == {"3": 0.5, "4": 0}
    assert metrics["fraud_labeled_transactions"] == {"3": 3, "4": 1, "5": 1}
    assert metrics["fraud_confirmed_frauds"] == {"3": 2, "4": 1, "5": 0}
    assert metrics["fraud_labeled_flags"] == {"3": 2, "4": 0, "5": 1}


def test_expired_predictions_lose_labels(database):
    traffic.attach_labels(database, [("a", 1)])
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE predictions SET sequence = 10000 WHERE transaction_id = 'e'")
    traffic.record(database, "new", "5", 0.1, False, {})
    assert traffic.performance(database) == []
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 0
