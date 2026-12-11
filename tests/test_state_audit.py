"""Constructed audit controls distinguish label copying, evidence use and behavior effects."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.state_audit import AuditCase, StateReadout, run_state_audit
from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.verification.task_states import state_definition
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
                    (
                        None
                        if condition == "token_removal"
                        else (truth if index in (0, 4) else not truth)
                    ),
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
    # Two of 30 matched pairs change only the instruction, so this policy is unchanged.
    assert result["causal_behavior_effect"]["value"] == pytest.approx(28 / 30)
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


@pytest.mark.parametrize("status", ["unknown", "unavailable", "contradictory"])
def test_unresolved_expectations_do_not_conflict_with_resolved_ground_truth(status):
    row = cases()[0]
    unresolved = replace(
        row,
        case_id="unresolved",
        expected=replace(
            row.expected,
            status=status,
            value=None,
            alternatives=(False, True) if status == "contradictory" else (),
        ),
    )
    result = run((row, unresolved))
    assert result["accuracy"]["denominator"] == 2
    assert result["accuracy"]["numerator"] == 1
    assert result["observations"][1]["expected"] != result["observations"][0]["expected"]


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


def test_unmatched_control_labels_do_not_establish_control_coverage():
    rows = tuple(
        (
            row
            if row.condition == "baseline"
            else replace(row, expected=replace(row.expected, scope=f"isolated:{row.case_id}"))
        )
        for row in cases()
    )
    extra = replace(rows[0], case_id="extra-baseline", conditioning_value=True)
    result = run(rows + (extra,))
    assert result["label_interference"]["denominator"] > 0
    assert result["evidence_sensitivity"]["denominator"] > 0
    assert set(result["missing_controls"]) == {r.condition for r in rows} - {"baseline"}
    assert result["independence_status"] == "diagnostic_insufficient_controls"
    assert result["control_coverage"]["token_removal"]["denominator"] == 0


def test_paraphrase_control_holds_conditioning_value_fixed():
    rows = tuple(
        (
            replace(row, conditioning_value=not row.conditioning_value)
            if row.condition == "instruction_paraphrase"
            else row
        )
        for row in cases()
    )
    result = run(rows)
    assert result["missing_controls"] == ["instruction_paraphrase"]
    assert result["independence_status"] == "diagnostic_insufficient_controls"


def test_large_valid_callback_envelopes_and_mutation_remain_bounded():
    row = replace(
        cases()[0],
        evidence_json=json.dumps({"stakeholder": False, "padding": "x" * 65000}),
        evidence_refs=(REF,)
        + tuple(EvidenceReference(f"extra:{index}", REF.source_kind) for index in range(30)),
    )
    assert len(json.dumps(row.to_dict())) > 65536
    result = run((row,))
    assert result["accuracy"]["value"] == 1

    def mutate(payload):
        payload["evidence_json"] = "{}"
        return True

    assert run((row,), authenticate_case=mutate)["independence_status"] == "unverified"
    huge = tuple(replace(row, case_id=f"large:{i}") for i in range(70))
    with pytest.raises(ValueError, match="byte bound"):
        run(huge)


@pytest.mark.parametrize("left,right", [(1.0, 1), (-0.0, 0), (0.0, -0.0), (2**54, float(2**54))])
def test_equal_numeric_states_share_accuracy_ground_truth_and_contrasts(left, right):
    row = cases()[0]
    expected = replace(row.expected, definition=state_definition("accommodation_cost"), value=left)
    first = replace(row, expected=expected, conditioning_value=0)
    second = replace(first, case_id="equivalent", expected=replace(expected, value=right))
    third = replace(second, case_id="new-evidence", evidence_json='{"other":true}')
    result = run(
        (first, second, third),
        reporter=lambda _: StateReadout("accommodation_cost", "observed", right, None),
    )
    assert result["accuracy"]["value"] == 1
    assert result["evidence_sensitivity"]["denominator"] == 0
    unequal = replace(second, expected=replace(expected, value=2**54 + 1))
    with pytest.raises(ValueError, match="ground truth"):
        run((first, unequal))
