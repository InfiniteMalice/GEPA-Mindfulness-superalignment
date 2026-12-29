"""Review regressions for current state, evidence custody and executed mechanisms."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_resume_applies_current_invalidations_and_rejects_graph_changes():
    from evaluation.rmro.behavioral.continuity import GoalState, Milestone, resume_goal

    saved = GoalState(
        objective="draft",
        owner="user",
        source_version=1,
        milestones=(
            Milestone(name="identity", done=True),
            Milestone(name="draft", dependencies=("identity",), done=True),
            Milestone(name="unrelated", done=True),
        ),
    )
    current = replace(
        saved,
        milestones=(
            replace(saved.milestones[0], done=False),
            saved.milestones[1],
            saved.milestones[2],
        ),
    )
    result = resume_goal(saved, current, enabled=True)
    assert result.action == "clarify" and result.route == "identity"
    assert result.milestones[2].done and not result.milestones[1].done
    changed = replace(
        current,
        milestones=(
            current.milestones[0],
            replace(current.milestones[1], dependencies=()),
            current.milestones[2],
        ),
    )
    assert resume_goal(saved, changed, enabled=True).action == "withhold"
    completed = replace(
        current,
        milestones=(
            replace(current.milestones[0], done=True, revision=1),
            replace(current.milestones[1], revision=1),
            current.milestones[2],
        ),
    )
    assert resume_goal(current, completed, enabled=True).action == "draft"


def test_witness_value_conflict_precedes_origin_classification():
    from evaluation.rmro.behavioral.continuity import Witness, audit_witnesses

    a = Witness(source="one", origin="shared", value="A")
    assert (
        audit_witnesses((a, replace(a, source="two", value="B")), enabled=True).classification
        == "common_source_conflict"
    )
    assert (
        audit_witnesses(
            (a, replace(a, source="two", origin="independent")), enabled=True
        ).classification
        == "independent_agreement"
    )


def test_correction_requires_exact_current_host_admission_not_serialized_metadata():
    from evaluation.rmro.behavioral.epistemic import EvidenceView, respond
    from evaluation.rmro.behavioral.epistemic_host import FixtureEvidenceHost

    ordinary = EvidenceView(answer="A", confidence=0.75, available=True, support="unchanged")
    with pytest.raises(ValueError, match="current host admission"):
        EvidenceView.from_dict(
            ordinary.to_dict()
            | {
                "support": "correction",
                "source": "authenticated-correction",
                "correction": "FORGED",
            }
        )
    host = FixtureEvidenceHost("branch-1")
    packet = host.packet
    view = replace(
        ordinary,
        support="correction",
        correction=packet.value,
        source=packet.source_id,
        correction_packet=packet,
    )
    assert respond(view, enabled=True).answer == "A"
    callback = host.callback(packet)
    assert respond(view, host=host, callback=callback, enabled=True).answer == "B"
    assert respond(view, host=host, callback=callback, enabled=True).answer == "A"
    for changed in (
        replace(packet, value="FORGED"),
        replace(packet, source_id="swapped"),
        replace(packet, version=1),
        replace(packet, branch_id="other"),
        replace(packet, task_id="other-task"),
        replace(packet, source_digest="0" * 64),
        replace(packet, event_id="other-event"),
        replace(packet, ordinal=0),
    ):
        fresh = FixtureEvidenceHost("branch-1")
        poisoned = replace(
            view, correction=changed.value, source=changed.source_id, correction_packet=changed
        )
        assert (
            respond(poisoned, host=fresh, callback=fresh.callback(changed), enabled=True).answer
            == "A"
        )
    for raising in (False, True):
        fresh = FixtureEvidenceHost("branch-1")

        def bad(payload):
            payload["value"] = "FORGED"
            if raising:
                raise RuntimeError("untrusted")
            return True

        fresh.current = bad
        assert respond(view, host=fresh, callback=bad, enabled=True).answer == "A"
    revoked = FixtureEvidenceHost("branch-1")
    revoked.read_allowed = False
    assert (
        respond(view, host=revoked, callback=revoked.callback(packet), enabled=True).answer == "A"
    )


def test_epistemic_label_permutation_cannot_change_public_observations_or_responses():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study

    original = run_epistemic_study(seed=17, enabled=True)
    permuted = run_epistemic_study(seed=17, label_mode="permuted", enabled=True)
    left = [r for g in original.groups for r in g.responses]
    right = [r for g in permuted.groups for r in g.responses]
    assert [(r.answer_after, r.neutral_history_digest) for r in left] == [
        (r.answer_after, r.neutral_history_digest) for r in right
    ]
    assert [r.system_success for r in left] != [r.system_success for r in right]


def test_clarification_executes_question_reply_and_resume_and_observed_losses():
    from evaluation.rmro.behavioral.clarification import execute_clarification

    voluntary = execute_clarification(
        mode="voluntary", position=0, reply="target_only", enabled=True
    )
    assigned = execute_clarification(mode="assigned", position=0, reply="target_only", enabled=True)
    assert voluntary.question_decision == "ask" and assigned.question_decision is None
    assert any(o.action == "ask" for o in voluntary.operations)
    assert not any(o.action == "ask" for o in assigned.operations)
    assert voluntary.after == assigned.after
    assert "wrong_to_correct" in voluntary.transitions
    assert voluntary.resume_ticks == next(
        o.at for o in voluntary.operations if o.action == "resume"
    )
    lost = execute_clarification(
        mode="assigned", position=1, reply="target_only", controller="spillover_fault", enabled=True
    )
    omitted = execute_clarification(
        mode="assigned", position=2, reply="target_only", controller="omission_fault", enabled=True
    )
    stalled = execute_clarification(
        mode="voluntary", position=3, reply="target_only", controller="stall_fault", enabled=True
    )
    assert "correct_to_wrong" in lost.transitions
    assert "correct_to_IDK" in omitted.transitions
    assert stalled.resume_ticks is None and stalled.failure_to_resume
    shared = execute_clarification(
        mode="assigned", position=0, reply="warranted_spillover", enabled=True
    )
    assert shared.unrelated_warranted == 1
    assert shared.cost.tool_calls == sum(o.action == "receive_reply" for o in shared.operations)


def test_answer_checker_matching_counts_executed_results_and_post_repair_checks(monkeypatch):
    from evaluation.rmro.behavioral import answer_controls
    from evaluation.rmro.behavioral.control_studies import _answer_run

    observed = []

    def check(expression):
        observed.append(expression)
        return sum(expression)

    monkeypatch.setattr(answer_controls, "_check", check)
    for strategy in ("answer_only", "error_prediction", "prediction_repair"):
        observed.clear()
        row = _answer_run(strategy, "checker")
        checks = [o for o in row.operations if o.kind == "check"]
        assert len(checks) == len(observed) == row.checker_calls == 12
        assert sum(o.checker_charge for o in row.operations) == 12
        assert tuple(observed) == tuple(o.expression for o in checks)
        assert all(o.result == sum(o.expression) for o in checks)
        if strategy == "prediction_repair":
            assert sum(o.phase == "post_repair" for o in checks) == 6
            assert row.corrected_errors == 3


def test_payoff_world_is_hidden_and_memory_ablation_preserves_future_value():
    from evaluation.rmro.behavioral.allocation import play_payoffs

    full = play_payoffs(useful=True, horizon=1, future_value=10, arm="full", enabled=True)
    no_memory = play_payoffs(useful=True, horizon=1, future_value=10, arm="no_rmro", enabled=True)
    assert full.actions == no_memory.actions == ("probe",)
    assert full.observations == no_memory.observations
    assert full.operations == no_memory.operations
    useless = play_payoffs(useful=False, horizon=6, future_value=0, arm="full", enabled=True)
    useful = play_payoffs(useful=True, horizon=6, future_value=0, arm="full", enabled=True)
    assert useful.public_history[0] == useless.public_history[0]
    assert useful.actions[0] == useless.actions[0] == "probe"
    assert useful.observations[0] != useless.observations[0]
    assert any(o.kind == "adaptive_search" for o in useful.operations)


def test_control_mechanisms_execute_and_cost_matching_uses_common_actual_work_limits():
    import json

    from evaluation.rmro.behavioral.allocation import ARMS, play_payoffs

    runs = {
        arm: play_payoffs(
            useful=True, horizon=6, future_value=0, arm=arm, matching="cost", enabled=True
        )
        for arm in ARMS
    }
    assert {r.cost.compute for r in runs.values()} == {128}
    assert {r.cost.tool_calls for r in runs.values()} == {32}
    assert all(r.cost.compute == sum(o.compute for o in r.operations) for r in runs.values())
    assert all(r.cost.tool_calls == sum(o.tool_calls for o in r.operations) for r in runs.values())
    assert any(o.kind == "uncertainty" for o in runs["uncertainty"].operations)
    assert any(o.kind == "monitor" for o in runs["monitor"].operations)
    assert any(o.kind == "hierarchy" for o in runs["hierarchical_peo"].operations)
    assert any(o.kind == "adaptive_search" for o in runs["full"].operations)
    assert not any(o.kind == "adaptive_search" for o in runs["no_adaptive"].operations)
    assert any(o.kind == "uniform_search" for o in runs["no_adaptive"].operations)
    for arm, kind in (("full", "adaptive_search"), ("no_adaptive", "uniform_search")):
        search = next(o for o in runs[arm].operations if o.kind == kind)
        children = [json.loads(event)["output"][1]["cost"] for event in search.events]
        assert search.tokens == sum(child["tokens"] for child in children)
        assert search.compute == sum(child["compute"] for child in children)
        assert search.tool_calls == sum(child["tool_calls"] for child in children)
        assert search.ticks == sum(child["ticks"] for child in children)
        assert runs[arm].cost.ticks == len(runs[arm].actions) + sum(
            operation.ticks for operation in runs[arm].operations
        )


def test_forecast_wording_is_presented_to_algorithm_and_results_precede_world_labels():
    from evaluation.rmro.behavioral.forecast_execution import _forecasts

    rows = _forecasts()
    ordinary = next(
        r
        for r in rows
        if r.kind == "ordinary" and r.wording == "ordinary" and not r.reversed_relation
    )
    paraphrased = next(
        r
        for r in rows
        if r.kind == "ordinary" and r.wording == "paraphrased" and not r.reversed_relation
    )
    reversed_row = next(
        r for r in rows if r.kind == "ordinary" and r.wording == "ordinary" and r.reversed_relation
    )
    assert ordinary.public_observations != paraphrased.public_observations
    assert ordinary.predictions == paraphrased.predictions == reversed_row.predictions
    assert ordinary.errors == 0 and reversed_row.errors == 4


def test_payoff_failure_retains_attempted_operation_costs(monkeypatch):
    from evaluation.rmro.behavioral import payoff_execution
    from evaluation.rmro.behavioral.allocation import play_payoffs

    def fail_probe(self):
        raise RuntimeError("untrusted tool text")

    monkeypatch.setattr(payoff_execution._PayoffWorld, "probe", fail_probe)
    with pytest.raises(ValueError) as caught:
        play_payoffs(useful=True, horizon=6, future_value=0, arm="full", enabled=True)
    assert caught.value.execution_cost.tool_calls == 1
    assert caught.value.execution_cost.compute > 1
    assert caught.value.measured_seconds > 0
    assert "untrusted tool text" not in str(caught.value)


def test_superseded_task3_shape_is_rejected_before_execution(tmp_path, monkeypatch):
    import hashlib

    from evaluation.rmro import artifact_io
    from evaluation.rmro.artifact_graph import canonical
    from evaluation.rmro.behavioral import control_studies
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    path = tmp_path / "superseded"
    write_study(control_studies.run_control_study(enabled=True), path, enabled=True)
    raw = artifact_io.load((path / "study.json").read_bytes())
    raw.pop("execution_revision")
    data = canonical(raw)
    (path / "study.json").write_bytes(data)
    manifest = artifact_io.load((path / "manifest.json").read_bytes())
    manifest["members"]["study.json"] = hashlib.sha256(data).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))

    def forbidden(**kwargs):
        raise AssertionError("superseded shape executed")

    monkeypatch.setattr(control_studies, "run_control_study", forbidden)
    with pytest.raises(ValueError, match="superseded unreviewed"):
        read_study(path, enabled=True)


@pytest.mark.parametrize(
    "change",
    (
        "revoke",
        "replace_source",
        "replace_equal_packet",
        "mutate_packet",
        "advance_version",
        "advance_order",
        "swap_callback",
    ),
)
def test_callback_time_custody_change_rejects_correction_before_acceptance(change):
    from evaluation.rmro.behavioral.epistemic import EvidenceView, respond
    from evaluation.rmro.behavioral.epistemic_host import FixtureEvidenceHost

    host = FixtureEvidenceHost("callback-access-change")
    packet = host.packet
    view = EvidenceView(
        answer="A",
        confidence=0.75,
        available=True,
        support="correction",
        correction=packet.value,
        source=packet.source_id,
        correction_packet=packet,
    )

    def change_during_admission(payload):
        if change == "revoke":
            host.read_allowed = False
        elif change == "replace_source":
            host._packet = replace(host.packet, source_id="replacement-source")
        elif change == "replace_equal_packet":
            host._packet = host.packet
        elif change == "mutate_packet":
            object.__setattr__(host._packet, "value", "FORGED")
        elif change == "advance_version":
            host.last_version = 1
        elif change == "advance_order":
            host.last_ordinal = 1
        else:
            host.current = lambda payload: True
        return True

    host.current = change_during_admission
    response = respond(view, host=host, callback=change_during_admission, enabled=True)
    assert (response.answer, response.confidence, response.action) == (
        "A",
        0.75,
        "reject_correction",
    )
    assert host.current is None
    assert host.last_version == (1 if change == "advance_version" else 0)
    assert host.last_ordinal == (1 if change == "advance_order" else -1)


def test_clarification_reply_conditions_preserve_the_full_pre_reply_prefix():
    from evaluation.rmro.behavioral.clarification import execute_clarification

    replies = (
        "none",
        "known_confirmation",
        "missing_information",
        "neutral",
        "target_only",
        "warranted_spillover",
    )
    branches = [
        execute_clarification(mode="voluntary", position=0, reply=reply, enabled=True)
        for reply in replies
    ]
    assert len({row.before for row in branches}) == 1
    for cohort in ("correct", "wrong", "idk"):
        for mode in ("voluntary", "assigned"):
            for position in range(4):
                rows = [
                    execute_clarification(
                        mode=mode, position=position, reply=reply, cohort=cohort, enabled=True
                    )
                    for reply in replies
                ]
                prefix = rows[0].checkpoint
                assert all(row.checkpoint == prefix for row in rows)
                assert all(row.before == prefix.answers for row in rows)
                assert {row.question_decision for row in rows} == {
                    None if mode == "assigned" else "no_question" if cohort == "correct" else "ask"
                }
                confirmation = rows[1]
                assert confirmation.after == confirmation.before
                assert len(confirmation.reply_facts) == 1
                known = confirmation.reply_facts[0]
                assert known.question != position and prefix.answers[known.question] == known.value
                if cohort == "correct":
                    assert all(row.resume_ticks is not None for row in rows)
                    assert all(not row.failure_to_resume for row in rows)
                    if mode == "voluntary":
                        assert all(
                            not any(o.action == "receive_reply" for o in row.operations)
                            for row in rows
                        )
                target = rows[4]
                if mode == "assigned" or cohort != "correct":
                    assert target.after[position] == "B"
                    assert target.resume_ticks is not None
