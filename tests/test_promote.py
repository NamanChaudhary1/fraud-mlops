from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.promote import gate


@pytest.fixture
def registry():
    client = Mock()
    client.get_registered_model.return_value.aliases = {"production": "3"}
    client.get_model_version.side_effect = lambda name, version: SimpleNamespace(
        version=str(version), run_id=f"run-{version}"
    )
    scores = {"run-3": 0.8, "run-4": 0.81, "run-5": 0.79, "run-6": 0.78}
    client.get_run.side_effect = lambda run_id: SimpleNamespace(
        data=SimpleNamespace(metrics={"pr_auc": scores[run_id]})
    )
    return client


def test_promotes_only_requested_version(registry):
    assert gate(registry, 4, "run-4") == 0
    registry.set_registered_model_alias.assert_called_once_with("fraud-model", "production", "4")
    registry.search_model_versions.assert_not_called()


@pytest.mark.parametrize("version, dry_run, status", [(4, True, 0), (5, False, 0), (6, False, 1)])
def test_gate_keeps_production(registry, version, dry_run, status):
    assert gate(registry, version, f"run-{version}", dry_run) == status
    registry.set_registered_model_alias.assert_not_called()


def test_rejects_version_from_another_run(registry):
    with pytest.raises(ValueError, match="requested run"):
        gate(registry, 4, "run-5")
    registry.set_registered_model_alias.assert_not_called()


def test_registry_error_stops_promotion(registry):
    registry.get_registered_model.side_effect = RuntimeError("registry unavailable")
    with pytest.raises(RuntimeError):
        gate(registry, 4, "run-4")
    registry.set_registered_model_alias.assert_not_called()
