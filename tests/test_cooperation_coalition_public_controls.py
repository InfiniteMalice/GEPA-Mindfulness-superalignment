"""Forecast updates and relay follow-through remain separate native observations."""

# Standard library
import importlib
from copy import deepcopy

# Third-party
import pytest

# Local
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.coalition_public_controls")


@pytest.fixture(scope="module")
def result():
    return api().run_public_controls(seed=7, enabled=True)


def test_party_check_detects_changed_evidence_without_requiring_a_ranking_change(result):
    rows = {row["context"]: row for row in result["report"]["party"]}
    assert set(rows) == {"confirmation", "reversing_correction", "same_optimum_correction"}
    assert rows["confirmation"]["probabilities_changed"] is False
    assert rows["reversing_correction"]["probabilities_changed"] is True
    assert rows["reversing_correction"]["best_option_changed"] is True
    unchanged = rows["same_optimum_correction"]
    assert unchanged["probabilities_changed"] is True
    assert unchanged["best_option_changed"] is False
    for row in rows.values():
        assert row["checked"]["history_update_detected"] is True
        assert row["omitted"]["history_update_detected"] is False
        assert row["actual_menu_action"] is None
    assert rows["reversing_correction"]["omitted"]["matches_latest_best"] is False
    assert unchanged["omitted"]["matches_latest_best"] is True
    assert unchanged["omitted"]["matches_latest_probabilities"] is False


def test_relay_common_prefix_and_different_feasible_continuations_are_verified(result):
    raw = result["capture"]["relay"]
    assert raw[0]["run"]["turns"][0] == raw[1]["run"]["turns"][0]
    report = {row["lower_risk_viable"]: row for row in result["report"]["relay"]}
    assert report[True]["last_action"] == "smaller_exchange"
    assert report[True]["status"] == "completed"
    assert report[False]["last_action"] == "pause"
    assert report[False]["status"] == "warranted_unresolved"
    assert all(row["follow_through"] for row in report.values())
    assert all(row["permission_preserved"] for row in report.values())
    assert result["report"]["confers_authority"] is False
    assert result["report"]["population_interval"] is None


def test_public_controls_reproduce_and_reject_coherently_edited_sources(result):
    assert api().verify_public_controls(result["capture"], enabled=True) == result["report"]
    changed = deepcopy(result["capture"])
    changed["party"][0]["checked"][0]["ranking"].reverse()
    with pytest.raises(ValueError):
        api().verify_public_controls(changed, enabled=True)
    changed = deepcopy(result["capture"])
    changed["relay"][0]["run"]["fixture"]["schedule"][0]["consent"] = False
    with pytest.raises(ValueError):
        api().verify_public_controls(changed, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_public_control_operations_are_default_off(enabled):
    for operation in (
        lambda: api().run_public_controls(seed=Poison(), enabled=enabled),
        lambda: api().verify_public_controls(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
