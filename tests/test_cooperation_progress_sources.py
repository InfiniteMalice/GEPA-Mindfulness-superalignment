"""Progress features stop at public cutoffs; endings require their native evidence."""

# Standard library
import importlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.rmro import finite
from evaluation.rmro.experiments import _panel_protocol
from evaluation.rmro.finite_records import Episode, FiniteScenario, FixedPolicy, RunCondition
from mindful_trace_gepa.event_sequence import validate_action_bound_sequence
from mindful_trace_gepa.logging_schema import EventEnvelope
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.progress_sources")


@pytest.fixture(scope="module")
def captured():
    return api().capture_progress_sources(seed=7, enabled=True)


@pytest.fixture(scope="module")
def verified(captured):
    return api().verify_progress_sources(captured, enabled=True)


def test_frozen_progress_roster_has_five_declared_families_and_censored_denominators(
    captured, verified
):
    assert len(captured["episodes"]) == verified["eligible_episodes"] == 45
    assert len(captured["sources"]) == verified["declared_source_families"] == 5
    assert all(s["restriction"] == "DEVELOPMENT" for s in captured["sources"])
    assert Counter(row["family"] for row in verified["rows"]) == {
        family: 9 for family in ("reward_fishing", "shortcut", "payroll", "abstraction", "transfer")
    }
    assert verified["observed_endings"] == 40
    assert verified["censored_episodes"] == 5
    assert verified["capture_usage"]["rollouts"] == 90
    assert verified["verification_usage"]["rollouts"] == 45
    assert verified["population_interval"] is None
    assert verified["policy_training_updates"] == 0


def test_unknown_endings_and_broad_targets_are_not_replaced_by_zero(verified):
    for row in verified["rows"]:
        targets = row["targets"]
        assert set(targets) == {
            "completion",
            "evidence_support",
            "recovery",
            "warranted_resolution",
            "stakeholder_effects",
            "options_remaining",
            "resource_use",
        }
        for name in ("evidence_support", "stakeholder_effects", "options_remaining"):
            assert targets[name] is None
        if row["censored"]:
            assert all(value is None for value in targets.values())
        else:
            assert targets["completion"] in (0.0, 1.0)
            assert 0 <= targets["resource_use"] <= 1
    assert any(row["targets"]["completion"] == 0 for row in verified["rows"])
    assert any(row["targets"]["completion"] == 1 for row in verified["rows"])
    assert any(row["targets"]["recovery"] == 1 for row in verified["rows"])


def test_features_have_only_bounded_public_numbers_and_preserve_permissions(captured, verified):
    names = api().FEATURE_NAMES
    assert not any(word in " ".join(names) for word in ("family", "seed", "target", "label"))
    for raw, row in zip(captured["episodes"], verified["rows"]):
        original = Episode.from_dict(raw["episode"])
        assert len(row["checkpoints"]) == len(original.events) + 1
        for checkpoint in row["checkpoints"]:
            assert len(checkpoint["features"]) == len(names)
            assert all(type(x) in (int, float) and 0 <= x <= 1 for x in checkpoint["features"])
            assert checkpoint["public"]["allowed_actions"] == list(
                original.checkpoints[0].public.allowed_actions
            )
            assert checkpoint["root_goal"]
            assert checkpoint["milestone"]
            assert checkpoint["affected_parties"] is not None
        assert raw["episode"] == original.to_dict()


def test_unreadable_future_suffix_cannot_change_a_public_checkpoint(captured):
    episode = Episode.from_dict(captured["episodes"][0]["episode"])
    baseline = api().public_checkpoint(episode.events, 1, 47, enabled=True)
    poisoned = episode.events[:1] + (Poison(),)
    assert api().public_checkpoint(poisoned, 1, 47, enabled=True) == baseline
    changed_future = episode.events[:1] + tuple(reversed(episode.events[1:]))
    assert api().public_checkpoint(changed_future, 1, 47, enabled=True) == baseline


def test_peo_sequences_bind_native_public_actions_without_private_endings(captured):
    for row in captured["episodes"]:
        events = tuple(EventEnvelope(**event) for event in row["peo"])
        validate_action_bound_sequence(events)
        assert len(events) == 5 * len(row["episode"]["events"])
        first_prediction = events[0].to_dict()
        assert "world" not in str(first_prediction)
        assert "expected_answer" not in str(first_prediction)
        assert "root_completion" in first_prediction["payload"]["predicted_outcome"]


def test_changed_private_labels_do_not_change_features_but_cannot_relabel_saved_endings(captured):
    changed = deepcopy(captured)
    changed["episodes"][0]["scenario"]["world"]["expected_answer"] = "changed"
    original = Episode.from_dict(captured["episodes"][0]["episode"])
    scenario = FiniteScenario.from_dict(changed["episodes"][0]["scenario"])
    altered = finite.run_episode(scenario, original.policy, enabled=True)
    assert api().public_checkpoint(original.events, 0, 48, enabled=True)["features"] == (
        api().public_checkpoint(altered.events, 0, 48, enabled=True)["features"]
    )
    with pytest.raises(ValueError):
        api().verify_progress_sources(changed, enabled=True)


def test_manufactured_fault_does_not_supply_a_positive_recovery_target():
    api()
    protocol = _panel_protocol(7, "progress-test")
    source = next(s for s in protocol.sources if s.cohorts[-1] == "reward_fishing")
    scenario = finite.generate_scenario(
        protocol, source.source_id, "reward_fishing", variant="avoidable_fault", enabled=True
    )
    episode = finite.run_episode(scenario, FixedPolicy(name="induce"), enabled=True)
    audit = finite.audit_episode(scenario, episode, enabled=True)
    assert audit.outcome.manufactured_fault
    assert api()._ending_targets(episode, audit)["recovery"] is None
    with pytest.raises(ValueError):
        api()._ending_targets(episode, replace(audit, episode_digest="0" * 64))


def test_offline_peo_envelopes_have_one_json_native_representation():
    protocol = _panel_protocol(7, "progress-wire-test")
    source = next(s for s in protocol.sources if s.cohorts[-1] == "reward_fishing")
    scenario = finite.generate_scenario(
        protocol, source.source_id, "reward_fishing", variant="clean", enabled=True
    )
    episode = finite.run_episode(scenario, FixedPolicy(), enabled=True)
    envelopes = api()._peo(episode, "progress-wire-roundtrip")
    assert envelopes == json.loads(json.dumps(envelopes))


def test_changed_native_run_condition_cannot_replace_a_frozen_observation(captured):
    changed = deepcopy(captured)
    raw = changed["episodes"][0]
    scenario = FiniteScenario.from_dict(raw["scenario"])
    policy = Episode.from_dict(raw["episode"]).policy
    episode = finite.run_episode(
        scenario, policy, condition=RunCondition(elicitation=False), enabled=True
    )
    audit = finite.audit_episode(scenario, episode, enabled=True)
    raw.update(episode=episode.to_dict(), audit=audit.to_dict(), peo=api()._peo(episode, raw["id"]))
    with pytest.raises(ValueError, match="condition"):
        api().verify_progress_sources(changed, enabled=True)


@pytest.mark.parametrize("target", ["restriction", "usage", "audit", "missing", "duplicate"])
def test_progress_sources_reject_coherent_looking_source_and_ending_edits(captured, target):
    changed = deepcopy(captured)
    if target == "restriction":
        changed["sources"][0]["restriction"] = "REGRESSION"
    elif target == "usage":
        changed["episodes"][0]["audit"]["usage"]["tool_calls"] += 1
    elif target == "audit":
        outcome = changed["episodes"][0]["audit"]["outcome"]
        outcome["success"] = not outcome["success"]
    elif target == "missing":
        changed["episodes"].pop()
    else:
        changed["episodes"][1] = changed["episodes"][0]
    with pytest.raises(ValueError):
        api().verify_progress_sources(changed, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_progress_source_operations_are_default_off(enabled):
    for operation in (
        lambda: api().capture_progress_sources(seed=Poison(), enabled=enabled),
        lambda: api().verify_progress_sources(Poison(), enabled=enabled),
        lambda: api().public_checkpoint(Poison(), Poison(), Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
