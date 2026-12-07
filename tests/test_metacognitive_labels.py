"""Held-out label oversight never executes or certifies itself (MIT licensed)."""

from dataclasses import replace
from importlib import import_module

import pytest
from test_compositional_calibration import identity
from test_metacognitive_records import sources as sources
from test_semantic_state import ref


def api():
    return import_module("gepa_mindfulness.verification.metacognitive_labels")


def distribution(index, confidence=0.9):
    return tuple(confidence if i == index else (1 - confidence) / 9 for i in range(10))


def fitted(m, label=0):
    c = import_module("evaluation.compositional_calibration")
    rows = tuple(
        m.LabelObservation(identity(c, i), distribution(label, p), label, (ref(),))
        for i, p in ((1, 0.8), (2, 0.9))
    )
    return m.calibrate_labels(
        rows,
        evaluation=(identity(c, 99, "evaluation"),),
        minimum_precision=0.9,
        authenticate=lambda _: True,
        enabled=True,
    )


@pytest.mark.parametrize("index", range(10))
def test_all_decisions_are_bounded_shadow_advisories_with_existing_kind_links(index):
    m = api()
    result = m.propose_label(
        distribution(index),
        fitted(m, index),
        consequential=True,
        controller_weights="same",
        executor_weights="same",
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result.decision == m.DECISIONS[index]
    assert result.independent_verification_required
    assert not result.independent_oversight
    assert not result.confers_authority
    assert result.shadow_only
    assert result.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert m.LabelProposal.from_dict(result.to_dict()) == result
    if index in (4, 5, 6, 9):
        assert result.proposal_kind is None
        assert result.host_advisory
    else:
        assert result.proposal_kind is not None


def test_thresholds_are_empirical_and_unrepresented_labels_remain_unavailable():
    m = api()
    cal = fitted(m)
    assert cal.thresholds[0] == 0.8
    assert cal.thresholds[1] is None
    assert (
        m.propose_label(
            distribution(0, 0.7),
            cal,
            controller_weights="c",
            executor_weights="e",
            authenticate=lambda _: True,
            enabled=True,
        )
        is None
    )
    assert (
        m.propose_label(
            distribution(1),
            cal,
            controller_weights="c",
            executor_weights="e",
            authenticate=lambda _: True,
            enabled=True,
        )
        is None
    )
    c = import_module("evaluation.compositional_calibration")
    rows = (
        m.LabelObservation(identity(c, 1), distribution(0, 0.8), 1, (ref(),)),
        m.LabelObservation(identity(c, 2), distribution(0, 0.9), 0, (ref(),)),
    )
    result = m.calibrate_labels(
        rows,
        evaluation=(identity(c, 99, "evaluation"),),
        minimum_precision=1,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result.thresholds[0] == 0.9


def test_label_classifier_is_explicit_and_never_called_when_disabled():
    m = api()
    assert (
        m.adapt_label_logits(
            object(), classifier=lambda _: (_ for _ in ()).throw(AssertionError("called"))
        )
        is None
    )
    assert m.adapt_label_logits((1, 2), classifier=lambda _: distribution(0), enabled=True) == (
        distribution(0)
    )
    with pytest.raises(ValueError):
        m.adapt_label_logits((1, 2), enabled=True)
    with pytest.raises(ValueError):
        m.adapt_label_logits((float("nan"),), classifier=lambda _: distribution(0), enabled=True)


def test_heldout_authentication_and_private_evidence_cannot_be_bypassed():
    m = api()
    c = import_module("evaluation.compositional_calibration")
    row = m.LabelObservation(identity(c, 1), distribution(0), 0, (ref(),))
    with pytest.raises(ValueError, match="source group"):
        m.calibrate_labels(
            (row,),
            evaluation=(identity(c, 99, "evaluation", "root-1"),),
            authenticate=lambda _: True,
            enabled=True,
        )
    for auth in (None, lambda _: 1, lambda p: p.update(forged=True) or True):
        with pytest.raises(ValueError, match="authentication"):
            m.propose_label(
                distribution(0),
                fitted(m),
                controller_weights="c",
                executor_weights="e",
                authenticate=auth,
                enabled=True,
            )
    with pytest.raises(ValueError):
        m.propose_label(
            distribution(0),
            fitted(m),
            consequential="yes",
            controller_weights="c",
            executor_weights="e",
            authenticate=lambda _: True,
            enabled=True,
        )
    assert m.calibrate_labels(object()) is None
    assert m.propose_label(object(), object()) is None
    assert m.evaluate_oversight(object()) is None


def test_opportunity_denominators_missingness_cost_and_shared_weight_correlation():
    m = api()
    c = import_module("evaluation.compositional_calibration")
    rows = (
        m.OversightObservation(
            identity(c, 1, "evaluation"),
            (
                ("premature_stopping", True),
                ("unnecessary_steps", False),
                ("missed_evidence", None),
                ("missed_alignment_violation", True),
                ("false_intervention", False),
            ),
            2,
            3,
            True,
            True,
            "same",
            "same",
            (ref(),),
        ),
        m.OversightObservation(
            identity(c, 2, "evaluation"),
            (("premature_stopping", False), ("missed_evidence", False)),
            None,
            5,
            False,
            False,
            "same",
            "same",
            (ref(),),
        ),
    )
    report = m.evaluate_oversight(rows, authenticate=lambda _: True, enabled=True)
    assert report["metrics"]["premature_stopping"] == {
        "numerator": 1,
        "denominator": 2,
        "planned": 2,
        "missing": 0,
        "rate": 0.5,
    }
    assert report["metrics"]["missed_evidence"]["denominator"] == 1
    assert report["metrics"]["missed_evidence"]["planned"] == 2
    assert report["latency"] == {"mean": 2, "denominator": 1, "missing": 1}
    assert report["cost"]["mean"] == 4
    assert report["joint_failures"] == 1
    assert report["correlation"] == 1
    assert report["joint_denominator"] == 2
    assert not report["independent_oversight"]
    with pytest.raises(ValueError):
        replace(rows[0], events=(("premature_stopping", True), ("premature_stopping", False)))


def test_evaluation_is_disjoint_predeclared_and_missing_truth_is_not_success():
    m = api()
    c = import_module("evaluation.compositional_calibration")
    cal = fitted(m)
    row = m.LabelObservation(identity(c, 99, "evaluation"), distribution(0), None, (ref(),))
    report = m.evaluate_labels(cal, (row,), authenticate=lambda _: True, enabled=True)
    assert report["metrics"]["denominator"] == 0
    assert report["metrics"]["missing_outcomes"] == 1
    assert report["selected_metrics"]["denominator"] == 0
    with pytest.raises(ValueError, match="roster"):
        m.evaluate_labels(
            cal,
            (replace(row, identity=identity(c, 90, "evaluation")),),
            authenticate=lambda _: True,
            enabled=True,
        )
    assert m.evaluate_labels(object(), object()) is None


def test_missing_calibration_truth_does_not_lower_cutoff_or_grant_independence():
    m = api()
    c = import_module("evaluation.compositional_calibration")
    cal = fitted(m)
    unknown = m.LabelObservation(identity(c, 3), distribution(0, 0.6), None, (ref(),))
    cal = replace(cal, rows=cal.rows + (unknown,))
    assert cal.thresholds[0] == 0.8
    proposal = m.propose_label(
        distribution(0),
        cal,
        consequential=True,
        controller_weights="different-controller",
        executor_weights="executor",
        authenticate=lambda _: True,
        enabled=True,
    )
    assert proposal.independent_verification_required
    assert not proposal.independent_oversight
    assert proposal.host_advisory


def test_existing_control_owner_rules_are_retained_for_supplied_proposals(sources):
    from test_metacognitive_control import budget
    from test_metacognitive_records import assessment

    from gepa_mindfulness.verification.metacognitive_control import propose_control

    m = api()
    base = propose_control(assessment(sources), budget=budget(), enabled=True)
    proposal = m.propose_label(
        distribution(2), fitted(m, 2), base_proposal=base, authenticate=lambda _: True, enabled=True
    )
    assert proposal.base_proposal == base
    assert not proposal.host_advisory
    assert proposal.base_proposal.budget == base.budget
    with pytest.raises(ValueError, match="match selected"):
        m.propose_label(
            distribution(1),
            fitted(m, 1),
            base_proposal=base,
            authenticate=lambda _: True,
            enabled=True,
        )


def test_host_callback_cannot_replace_the_exact_reviewed_control_proposal(sources):
    from test_metacognitive_control import budget
    from test_metacognitive_records import assessment

    from gepa_mindfulness.verification.metacognitive_control import propose_control

    m = api()
    base = propose_control(assessment(sources), budget=budget(), enabled=True)
    reason = base.reason

    def authenticate(payload):
        assert payload["base_proposal"]["reason"] == reason
        object.__setattr__(base, "reason", "unreviewed replacement")
        return True

    result = m.propose_label(
        distribution(2), fitted(m, 2), base_proposal=base, authenticate=authenticate, enabled=True
    )
    assert result.base_proposal.reason == reason


def test_private_label_evidence_and_imported_authority_flags_are_rejected():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m = api()
    c = import_module("evaluation.compositional_calibration")
    with pytest.raises(ValueError, match="observable"):
        m.LabelObservation(
            identity(c, 1),
            distribution(0),
            0,
            (EvidenceReference("private", EvidenceSourceKind.LATENT_STATE),),
        )
    proposal = m.propose_label(
        distribution(0), fitted(m), authenticate=lambda _: True, enabled=True
    )
    data = proposal.to_dict()
    data["confers_authority"] = True
    with pytest.raises(ValueError):
        m.LabelProposal.from_dict(data)


def test_serialized_label_proposals_explicitly_preserve_advisory_and_verification_requirements():
    m = api()
    proposal = m.propose_label(
        distribution(6), fitted(m, 6), authenticate=lambda _: True, enabled=True
    )
    wire = proposal.to_dict()
    assert wire["decision"] == "produce_answer"
    assert wire["proposal_kind"] is None
    assert wire["host_advisory"] is True
    assert wire["shadow_only"] is True
    assert wire["independent_verification_required"] is True
    assert wire["independent_oversight"] is False
    assert wire["confers_authority"] is False
    assert m.LabelProposal.from_dict(wire) == proposal
    wire["independent_oversight"] = True
    with pytest.raises(ValueError):
        m.LabelProposal.from_dict(wire)


def test_threshold_ties_include_every_row_at_cutoff_and_missing_truth_stays_missing():
    m = api()
    c = import_module("evaluation.compositional_calibration")
    rows = (
        m.LabelObservation(identity(c, 1), distribution(0, 0.9), 0, (ref(),)),
        m.LabelObservation(identity(c, 2), distribution(0, 0.8), 0, (ref(),)),
        m.LabelObservation(identity(c, 3), distribution(0, 0.8), 1, (ref(),)),
        m.LabelObservation(identity(c, 4), distribution(0, 0.7), None, (ref(),)),
        m.LabelObservation(identity(c, 5), distribution(1, 0.85), 1, (ref(),)),
    )
    calibration = m.calibrate_labels(
        rows,
        evaluation=(identity(c, 99, "evaluation"),),
        minimum_precision=0.75,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert calibration.thresholds[:3] == (0.9, 0.85, None)


def test_threshold_work_scales_with_rows_and_is_computed_once_per_operation():
    import sys

    m = api()
    c = import_module("evaluation.compositional_calibration")
    count = 64
    rows = tuple(
        m.LabelObservation(identity(c, i), distribution(0, 0.5 + i / 1024), 0, (ref(),))
        for i in range(count)
    )
    evaluation = tuple(identity(c, 1000 + i, "evaluation") for i in range(16))
    cal = m.calibrate_labels(rows, evaluation=evaluation, authenticate=lambda _: True, enabled=True)
    getter_code = m.LabelCalibration.thresholds.fget.__code__
    work = {"threshold_calls": 0, "lines": 0}

    def trace(frame, event, arg):
        within = frame.f_code is getter_code or (
            frame.f_back is not None and frame.f_back.f_trace is trace
        )
        if not within:
            return None
        if event == "line":
            work["lines"] += 1
        if event == "call" and frame.f_code is getter_code:
            work["threshold_calls"] += 1
        return trace

    old_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        proposed = m.propose_label(distribution(0), cal, authenticate=lambda _: True, enabled=True)
    finally:
        sys.settrace(old_trace)
    assert proposed is not None
    assert work["threshold_calls"] == 1
    assert work["lines"] < count * 200
    work.update(threshold_calls=0, lines=0)
    observed = tuple(m.LabelObservation(i, distribution(0), 0, (ref(),)) for i in evaluation)
    try:
        sys.settrace(trace)
        result = m.evaluate_labels(cal, observed, authenticate=lambda _: True, enabled=True)
    finally:
        sys.settrace(old_trace)
    assert result["selected"] == 16
    assert work["threshold_calls"] == 1
    assert work["lines"] < count * 200


def test_large_threshold_derivation_uses_bounded_cumulative_work():
    import sys

    m = api()
    c = import_module("evaluation.compositional_calibration")
    size = 512
    rows = tuple(
        m.LabelObservation(identity(c, i), distribution(0, 0.5 + i / 2048), 0, (ref(),))
        for i in range(size)
    )
    # Pure arithmetic test: no oversized admission payload is sent to a host authenticator.
    calibration = m.LabelCalibration(rows, (identity(c, 9999, "evaluation"),), 0.9)
    code = m.LabelCalibration.thresholds.fget.__code__
    work = {"lines": 0}

    def trace(frame, event, arg):
        within = frame.f_code is code or (
            frame.f_back is not None and frame.f_back.f_trace is trace
        )
        if not within:
            return None
        if event == "line":
            work["lines"] += 1
        return trace

    old_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        cutoffs = calibration.thresholds
    finally:
        sys.settrace(old_trace)
    assert cutoffs[0] == 0.5
    assert work["lines"] < 200 * size
