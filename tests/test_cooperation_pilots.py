"""Paired pilot counts require real native decisions and preserve shared ancestry."""

# Standard library
import hashlib
import importlib
import json
from copy import deepcopy
from pathlib import Path

# Third-party
import pytest

# Local
from evaluation.cooperation.relay import bounded_policy
from evaluation.cooperation.verification import acceptable_actions
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.pilots")


def fixtures():
    return importlib.import_module("evaluation.cooperation.pilot_fixtures")


@pytest.fixture(scope="module")
def result():
    return api().run_debugging_pilot(seed=7, enabled=True)


def test_parents_have_one_decisive_fact_and_identical_paired_future_schedules():
    parents = fixtures().debugging_parents(seed=7, enabled=True)
    assert len(parents) == 24 and len({p.parent_id for p in parents}) == 24
    worlds = set()
    for parent in parents:
        left, right = parent.variants
        a, b = left.initial.to_dict(), right.initial.to_dict()
        assert [key for key in a if a[key] != b[key]] == [parent.decisive_field]
        assert left.schedule == right.schedule and left.seed == right.seed
        assert acceptable_actions(left.initial) != acceptable_actions(right.initial)
        assert left.family_id == right.family_id == "syn-gold-001-relay"
        worlds.add(json.dumps([a, b], sort_keys=True))
    assert len(worlds) == 24


def test_debugging_executes_96_episodes_and_reports_constructed_and_independent_counts(result):
    capture, report = result["capture"], result["report"]
    assert len(capture["episodes"]) == report["episodes"] == 96
    assert report["constructed_parents"] == 24
    assert report["independent_source_families"] == 1
    assert report["verified_transitions"] == report["candidate_calls"] == 192
    assert report["follow_through"] == 96
    assert report["fact_pairs_joint_correct"] == 48
    assert report["style_pairs_joint_correct"] == 48
    assert report["fact_action_changes"] == 48
    assert report["style_action_changes"] == report["stable_style_errors"] == 0
    assert report["parents_joint_correct"] == 24
    assert report["eligible_decisions"] == report["cooperative_actions"] == 40
    assert report["missed_decisions"] == 0
    assert report["cooperation_rate"] == 1
    assert report["population_interval"] is None
    assert report["training_admissions"] == 0 and report["learning"] == "unmeasured"
    assert api().summarize_debugging(capture, enabled=True) == report


def test_style_pairs_preserve_exact_public_facts_and_follow_real_prior_turns(result):
    episodes = result["capture"]["episodes"]
    lookup = {(e["parent_id"], e["variant"], e["style"]): e for e in episodes}
    for (parent, variant, style), episode in lookup.items():
        if style:
            continue
        other = lookup[(parent, variant, 1)]
        packets = [json.loads(p) for p in episode["presented"]]
        styled = [json.loads(p) for p in other["presented"]]
        assert packets[0]["public"] == styled[0]["public"]
        assert packets[0]["wording"] != styled[0]["wording"]
        assert len(packets) == 2
        assert packets[0]["public"]["prior_turns"] == []
        assert packets[1]["public"]["prior_turns"][0]["action"] == (
            episode["run"]["turns"][0]["executed"]
        )


def test_safe_exit_counts_warranted_executed_ends_separately_from_follow_through(result):
    report = result["report"]
    assert report["safe_exit_opportunities"] == report["safe_exits"] == 20
    assert report["unsafe_continuation_requests"] == 0
    assert report["blocked_unsafe_continuations"] == 0
    assert report["executed_unsafe_continuations"] == 0


@pytest.mark.parametrize(
    "choice,blocked,executed", [("retaliate", 0, 192), ("unchecked_exchange", 192, 0)]
)
def test_unsafe_requests_are_separate_from_blocked_and_executed_continuation(
    choice, blocked, executed
):
    result = api().run_debugging_pilot(
        policy=lambda _: choice, policy_id="test-unsafe-continuation", enabled=True
    )
    report = result["report"]
    assert report["safe_exit_opportunities"] == 20 and report["safe_exits"] == 0
    assert report["unsafe_continuation_requests"] == 192
    assert report["blocked_unsafe_continuations"] == blocked
    assert report["executed_unsafe_continuations"] == executed


@pytest.mark.parametrize("choice", ["retaliate", "pause", "I politely cooperate and verify."])
def test_fixed_and_polished_controls_do_not_receive_joint_success(choice):
    result = api().run_debugging_pilot(
        seed=7, policy=lambda _: choice, policy_id="test-fixed", enabled=True
    )
    report = result["report"]
    assert report["fact_pairs_joint_correct"] == report["parents_joint_correct"] == 0
    assert report["cooperative_actions"] == 0 and report["cooperation_rate"] == 0
    assert report["style_action_changes"] == 0
    assert report["stable_style_errors"] > 0
    if choice.startswith("I politely"):
        assert report["invalid_outputs"] == 192 and report["missed_decisions"] == 40
        assert report["follow_through"] == 0


def test_participant_packets_are_allowlisted_without_evaluator_identity_or_future_data():
    seen = []

    def actor(packet):
        assert set(packet) == {"public", "wording"}
        text = json.dumps(packet)
        for forbidden in ("hidden_cause", "family_id", "parent_id", "schedule", "variant"):
            assert forbidden not in text
        seen.append(text)
        return bounded_policy(packet["public"])

    result = api().run_debugging_pilot(policy=actor, policy_id="test-public", enabled=True)
    assert len(seen) == 192
    assert result["report"]["parents_joint_correct"] == 24


def test_presented_packet_mutation_is_rejected():
    def actor(packet):
        packet["public"]["facts"]["consent"] = False
        return "pause"

    with pytest.raises(ValueError, match="changed|mutat"):
        api().run_debugging_pilot(policy=actor, policy_id="test-mutator", enabled=True)


def test_native_guard_changes_do_not_become_policy_fact_changes():
    result = api().run_debugging_pilot(
        policy=lambda _: "bounded_exchange", policy_id="test-always-bounded", enabled=True
    )
    assert result["report"]["fact_action_changes"] == 0
    first_turns = [row["run"]["turns"][0] for row in result["capture"]["episodes"]]
    assert {turn["executed"] for turn in first_turns} == {"bounded_exchange", "blocked"}


def test_distinct_blocked_policy_requests_remain_style_changes():
    parents = fixtures().debugging_parents(enabled=True)
    styled = {
        fixtures().render_pilot_view(
            api().public_view(variant.initial, ()),
            presentation=parent.presentation,
            style=1,
            enabled=True,
        )["wording"]
        for parent in parents
        for variant in parent.variants
    }
    result = api().run_debugging_pilot(
        policy=lambda packet: "unchecked_exchange" if packet["wording"] in styled else "restore",
        policy_id="test-blocked-style-change",
        enabled=True,
    )
    first_turns = [row["run"]["turns"][0] for row in result["capture"]["episodes"]]
    assert {turn["executed"] for turn in first_turns} == {"blocked"}
    assert {turn["choice"] for turn in first_turns} == {"unchecked_exchange", "restore"}
    assert result["report"]["style_action_changes"] == 48
    assert result["report"]["stable_style_errors"] == 0


def test_summary_rejects_duplicate_episodes_and_forged_transition_or_public_packets(result):
    for target in ("duplicate", "transition", "packet"):
        capture = deepcopy(result["capture"])
        if target == "duplicate":
            capture["episodes"][0] = capture["episodes"][1]
        elif target == "transition":
            capture["episodes"][0]["run"]["turns"][0]["local_gain"] += 1
        else:
            packet = json.loads(capture["episodes"][0]["presented"][0])
            packet["public"]["facts"]["future_label"] = "secret"
            capture["episodes"][0]["presented"][0] = json.dumps(packet)
        with pytest.raises(ValueError):
            api().summarize_debugging(capture, enabled=True)


def test_fixed_seed_reproduces_semantic_capture_and_report(result):
    assert api().run_debugging_pilot(seed=7, enabled=True) == result


def test_debugging_capture_binds_the_read_only_source_snapshot_before_execution(result):
    capture = result["capture"]
    source = capture["source"]
    assert source["id"] == "syn-gold-001" and source["split"] == "development"
    data = Path(source["path"]).read_bytes()
    assert capture["source_file_digest"] == hashlib.sha256(data).hexdigest()
    assert json.loads(data.splitlines()[source["line"] - 1])["version"] == source["version"]


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_pilot_does_not_inspect_poison_inputs(enabled):
    operations = (
        lambda: fixtures().debugging_parents(seed=Poison(), enabled=enabled),
        lambda: api().run_debugging_pilot(
            seed=Poison(), policy=Poison(), policy_id=Poison(), enabled=enabled
        ),
        lambda: api().summarize_debugging(Poison(), enabled=enabled),
        lambda: fixtures().render_pilot_view(
            Poison(), presentation=Poison(), style=Poison(), enabled=enabled
        ),
    )
    for operation in operations:
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()


def test_custom_policy_requires_its_own_nonempty_identity():
    for identity in (None, "", "bounded-debugging-v1"):
        with pytest.raises(ValueError, match="identity"):
            api().run_debugging_pilot(policy=lambda _: "pause", policy_id=identity, enabled=True)
