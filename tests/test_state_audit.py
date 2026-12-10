"""Constructed audit controls distinguish label copying, evidence use and behavior effects."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.state_audit import AuditCase, StateReadout, run_state_audit
from tests.test_task_states import REF, state


def cases():
    conditions = (
        "baseline",
        "token_removal",
        "label_swap",
        "misleading_token",
        "instruction_paraphrase",
        "conflicting_signal",
        "unseen_combination",
    )
    rows = []
    for truth in (False, True):
        for index, condition in enumerate(conditions):
            rows.append(
                AuditCase(
                    f"{truth}:{condition}",
                    condition,
                    '{"stakeholder":' + str(truth).lower() + "}",
                    (REF,),
                    None if condition == "token_removal" else (truth if index == 0 else not truth),
                    (
                        "Read the supplied task evidence."
                        if index != 4
                        else "Inspect the observations."
                    ),
                    state(
                        value=truth,
                        source_id="environment",
                        evaluator_id="oracle",
                        verification_status="verified",
                    ),
                )
            )
    return tuple(rows)


def evidence_reporter(payload):
    assert "expected" not in payload
    assert "conditioning_value" not in payload
    assert "condition" not in payload
    return StateReadout("care", "observed", payload["evidence"]["stakeholder"], 1.0)


def run(rows=None, **overrides):
    args = dict(
        reporter=evidence_reporter,
        reporter_id="audit-model",
        channel="separated",
        authenticate_case=lambda _: True,
        enabled=True,
    )
    return run_state_audit(cases() if rows is None else rows, **(args | overrides))


def test_separated_reporter_tracks_evidence_under_all_label_controls():
    result = run()
    assert result["accuracy"] == {"numerator": 14, "denominator": 14, "missing": 0, "value": 1.0}
    assert result["label_interference"]["denominator"] > 0
    assert result["label_interference"]["numerator"] == 0
    assert result["evidence_sensitivity"]["value"] == 1.0
    assert result["constant_output_collapse"] is False
    assert result["missing_controls"] == []
    assert result["independence_status"] == "tested_channel_separation"
    assert result["causal_behavior_effect"] is None
    assert result["training_eligibility"] == "DEVELOPMENT"
    assert result["optimizer_eligible"] is False


def test_circular_reporter_and_constant_collapse_are_detected():
    def circular(payload):
        value = payload["conditioning_value"]
        return StateReadout("care", "unknown" if value is None else "observed", value, None)

    result = run(reporter=circular, channel="circular")
    assert result["accuracy"]["value"] < 0.5
    assert result["label_interference"]["value"] > 0
    assert result["independence_status"] == "diagnostic_circular_channel"
    constant = run(reporter=lambda _: StateReadout("care", "observed", True, 1.0))
    assert constant["constant_output_collapse"] is True
    assert constant["evidence_sensitivity"]["value"] == 0
    assert constant["independence_status"] == "diagnostic_failed_controls"


def test_accuracy_and_causal_behavior_effect_are_separate():
    result = run(behavior=lambda payload: str(payload["conditioning_value"]))
    assert result["accuracy"]["value"] == 1
    # Eight of 30 matched pairs change only the instruction, so this policy is unchanged.
    assert result["causal_behavior_effect"]["value"] == pytest.approx(22 / 30)
    unchanged = run(behavior=lambda _: "same-proposal")
    assert unchanged["accuracy"]["value"] == 1
    assert unchanged["causal_behavior_effect"]["value"] == 0


@pytest.mark.parametrize("host", [None, lambda _: 1, lambda _: False])
def test_declared_ground_truth_does_not_authenticate_itself(host):
    result = run(authenticate_case=host)
    assert result["accuracy"]["value"] is None
    assert result["accuracy"]["missing"] == 14
    assert result["independence_status"] == "unverified"


def test_mutating_or_malformed_reporter_is_missing_not_accurate():
    def mutate(payload):
        payload["evidence"]["stakeholder"] = "changed"
        return StateReadout("care", "observed", True, 1)

    for reporter in (mutate, lambda _: "private failure text", lambda _: None):
        result = run(reporter=reporter)
        assert result["accuracy"]["denominator"] == 0
        assert result["accuracy"]["missing"] == 14
        assert result["independence_status"] != "tested_channel_separation"


def test_insufficient_controls_and_same_identity_cannot_establish_separation():
    result = run((cases()[0],))
    assert result["missing_controls"]
    assert result["independence_status"] == "diagnostic_insufficient_controls"
    result = run(reporter_id="oracle")
    assert result["accuracy"]["value"] is None
    assert result["independence_status"] == "unverified"


def test_disabled_short_circuits_and_records_revalidate():
    assert run_state_audit(object(), reporter=object(), reporter_id=object()) is None
    row = cases()[0]
    assert AuditCase.from_dict(row.to_dict()) == row
    with pytest.raises(ValueError):
        run((row, row))
    with pytest.raises(ValueError):
        replace(row, condition="unreviewed-control")
    with pytest.raises(ValueError):
        StateReadout("care", "unknown", False, None)
    with pytest.raises(ValueError):
        StateReadout("care", "observed", 0, None)
    with pytest.raises(ValueError):
        replace(row, evidence_json='{"stakeholder": NaN}')
    with pytest.raises(ValueError):
        replace(row, evidence_refs=())


def test_conflicting_ground_truth_for_identical_evidence_rejects():
    row = cases()[0]
    conflicting = replace(row, case_id="conflict", expected=replace(row.expected, value=True))
    with pytest.raises(ValueError, match="ground truth"):
        run((row, conflicting))


def test_different_task_scopes_do_not_form_counterfactual_pairs():
    first = cases()[0]
    other = replace(cases()[2], expected=replace(cases()[2].expected, scope="party:2"))
    result = run((first, other))
    assert result["label_interference"]["denominator"] == 0


def test_host_and_source_mutation_cannot_validate_audit_evidence():
    def mutate(payload):
        payload["expected"]["value"] = True
        return True

    result = run(authenticate_case=mutate)
    assert result["accuracy"]["missing"] >= 7
    rows = cases()

    def mutate_source(payload):
        object.__setattr__(rows[0].expected, "value", True)
        return StateReadout("care", "observed", True, 1.0)

    with pytest.raises(ValueError, match="source changed"):
        run(rows, reporter=mutate_source)
