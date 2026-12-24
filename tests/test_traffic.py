from src import traffic


def test_recent_predictions_use_latest_model_and_window(tmp_path):
    path = tmp_path / "traffic.sqlite3"
    traffic.initialize(path)
    traffic.record(path, "a", "3", 0.1, False, {"Amount": 1})
    traffic.record(path, "b", "4", 0.8, True, {"Amount": 2})
    traffic.record(path, "c", "4", 0.2, False, {"Amount": 3})
    version, rows = traffic.recent(path, 10)
    assert version == "4"
    assert rows["Amount"].tolist() == [3, 2]
    assert traffic.recent(path, 1)[1]["Amount"].tolist() == [3]
