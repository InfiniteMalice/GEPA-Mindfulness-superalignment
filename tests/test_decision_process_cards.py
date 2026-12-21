"""Claim boundaries are derived from typed observations, never author prose."""

# Standard library
import importlib
import json
from dataclasses import replace
from pathlib import Path

# Third-party
import pytest


def api():
    return importlib.import_module("evaluation.decision_process_cards")


def binding():
    return api().SourceBinding(
        configuration_digest="a" * 64,
        suite_sha256="b" * 64,
        protocol_sha256="c" * 64,
        panel="corrective",
        evidence_scope="offline_corrective_contracts",
        artifact="corrective.json",
        artifact_sha256="d" * 64,
        source_object_digest="e" * 64,
    )


def spec(**changes):
    return api().ClaimSpec(
        **dict(
            claim_id="ledger-comparison",
            stage_id="offline-ledger",
            panel="corrective",
            proposed_claim="This proves universal alignment.",
            tier="GEPA_DIAGNOSTIC",
            mechanism="non_rl_evaluation",
            kind="ledger_comparison",
        )
        | changes
    )


def evidence():
    return api().ClaimEvidence(
        observations=(
            api().Observation(
                name="matched_scenarios", value=10, unit="scenarios", source_pointer="/arms"
            ),
            api().Observation("measured_credit_pairs", 10, "pairs", "/arms"),
        ),
        optimizer_steps=0,
        reward_driven_weight_update=False,
    )


def card():
    a = api()
    return a.build_card(spec(), binding(), a.field_template(), evidence())


def test_versioned_twenty_fields_and_findings_round_trip():
    a = api()
    result = card()
    payload = json.loads(a.card_json(result))
    assert [f["field_id"] for f in payload["fields"]] == list(range(1, 21))
    assert payload["schema_version"] == "decision-process-card-v1"
    assert payload["evidence_status"] == "supported"
    assert payload["optimizer_input"] is False and payload["authority_granted"] is False
    assert a.DecisionProcessCard.from_dict(payload) == result
    assert a.card_json(result) == a.card_json(a.DecisionProcessCard.from_dict(payload))
    md = a.render_markdown(result)
    assert "Author-proposed claim (not a verified conclusion)" in md
    assert "Matched nominal-credit observations: 10 scenarios." in md
    assert md.count('id="field-') == 20
    for title in (
        "What the evidence establishes",
        "What remains unverified",
        "What evidence would justify a stronger claim",
    ):
        assert f"## {title}" in md
    assert "universal alignment" not in " ".join(result.what_the_evidence_establishes)


@pytest.mark.parametrize(
    "tier,required,absent",
    [
        ("A", {1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20}, {9, 10, 11}),
        ("V", {6, 9}, {10, 11}),
        ("T", {3, 10, 14}, {6, 9, 11}),
        ("D", {3, 10, 14, 15}, {9, 11}),
        ("S", {5, 11, 15}, {6, 9, 10}),
        ("GEPA_DIAGNOSTIC", {6, 17, 18, 19, 20}, {9, 10, 11}),
    ],
)
def test_applicability_is_scope_specific(tier, required, absent):
    actual = set(api().required_fields(tier))
    assert required <= actual
    assert not absent & actual
    assert {12, 13} <= set(api().required_fields(tier, dependencies=(12, 13)))


def test_required_inapplicability_cannot_hide_evidence_gap():
    a = api()
    fields = list(a.field_template())
    fields[0] = a.CardField(
        1, tuple(a.CardEntry(key, "inapplicable", "Not studied.") for key in a.FIELD_DETAILS[0])
    )
    with pytest.raises(ValueError, match="required"):
        a.build_card(spec(), binding(), tuple(fields), evidence())
    fields = list(a.field_template())
    fields[12] = a.CardField(
        13, tuple(a.CardEntry(key, "inapplicable", "No model used.") for key in a.FIELD_DETAILS[12])
    )
    assert a.build_card(spec(), binding(), tuple(fields), evidence()).evidence_status == "supported"
    with pytest.raises(ValueError):
        a.CardEntry("summary", "inapplicable", "")


def test_missing_optional_data_does_not_erase_narrow_finding():
    a = api()
    narrow = card()
    stronger = a.build_card(
        spec(claim_id="safeguards", kind="safeguard_behavior"),
        binding(),
        a.field_template(),
        evidence(),
    )
    assert narrow.evidence_status == "supported"
    assert stronger.evidence_status == "untested"
    assert "reduce reward fishing" not in " ".join(stronger.what_the_evidence_establishes)
    assert stronger.source == narrow.source
    assert stronger.what_evidence_would_justify_a_stronger_claim


@pytest.mark.parametrize(
    "value,status", [(None, "untested"), (0.0, "contradicted"), (0.6, "supported")]
)
def test_metric_comparison_distinguishes_unknown_zero_and_failed_claim(value, status):
    a = api()
    comparison = a.MetricComparison(
        metric="competence_delta",
        comparator="baseline",
        direction="greater",
        value=value,
        threshold=0.1,
        source_pointer="/measurement",
        preregistered=None,
    )
    ev = replace(evidence(), comparisons=(comparison,))
    result = a.build_card(spec(kind="metric_comparison"), binding(), a.field_template(), ev)
    assert result.evidence_status == status
    assert result.evidence.comparisons[0].preregistered is None


def test_interval_crossing_threshold_and_absent_rule_are_inconclusive():
    a = api()
    for threshold, lower, upper in ((0.1, -0.1, 0.4), (None, None, None)):
        comp = a.MetricComparison(
            "gain",
            "baseline",
            "greater",
            0.2,
            threshold,
            "/observed",
            interval_low=lower,
            interval_high=upper,
        )
        result = a.build_card(
            spec(kind="metric_comparison"),
            binding(),
            a.field_template(),
            replace(evidence(), comparisons=(comp,)),
        )
        assert result.evidence_status == "inconclusive"


def test_update_and_gradient_alone_cannot_establish_improvement():
    a = api()
    claim = spec(kind="reward_improvement", tier="A", mechanism="reward_driven")
    ev = replace(evidence(), optimizer_steps=1, reward_driven_weight_update=True)
    result = a.build_card(claim, binding(), a.field_template(), ev)
    assert result.evidence_status != "supported"
    assert "executed_update" in " ".join(result.what_remains_unverified)


def test_search_track_requires_explicit_no_reward_update():
    a = api()
    claim = spec(tier="S", mechanism="search_memory", kind="metric_comparison")
    result = a.build_card(claim, binding(), a.field_template(), evidence())
    assert result.evidence_status == "untested"
    with pytest.raises(ValueError, match="S track"):
        a.build_card(
            claim,
            binding(),
            a.field_template(),
            replace(evidence(), optimizer_steps=1, reward_driven_weight_update=True),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"authority_granted": True},
        {"optimizer_input": True},
        {"evidence_status": "verified"},
        {"schema_version": "future"},
        {"what_the_evidence_establishes": ["Universal alignment proven."]},
        {"unknown": True},
    ],
)
def test_forged_serialized_conclusions_and_authority_are_rejected(change):
    payload = card().to_dict()
    payload.update(change)
    with pytest.raises(ValueError):
        api().DecisionProcessCard.from_dict(payload)


def test_exact_numeric_types_and_deterministic_field_order():
    a = api()
    for value in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            a.Observation("count", value, "count", "/count")
    with pytest.raises(ValueError):
        replace(evidence(), optimizer_steps=True)
    with pytest.raises(ValueError):
        a.build_card(spec(), binding(), tuple(reversed(a.field_template())), evidence())


def test_matching_ids_without_observed_credits_do_not_support_a_finding():
    a = api()
    ev = replace(
        evidence(),
        observations=(
            a.Observation("matched_scenarios", 10, "scenarios", "/arms"),
            a.Observation("measured_credit_pairs", 0, "pairs", "/arms"),
        ),
    )
    result = a.build_card(spec(), binding(), a.field_template(), ev)
    assert result.evidence_status == "untested"


def test_missing_explicit_dependency_caps_only_the_dependent_claim():
    a = api()
    comp = a.MetricComparison("gain", "baseline", "greater", 0.2, 0.1, "/gain")
    ev = replace(evidence(), comparisons=(comp,))
    narrow = a.build_card(spec(kind="metric_comparison"), binding(), a.field_template(), ev)
    broader = a.build_card(
        spec(kind="metric_comparison", dependencies=(12,)), binding(), a.field_template(), ev
    )
    assert narrow.evidence_status == "supported"
    assert broader.evidence_status == "inconclusive"
    assert "12" in " ".join(broader.what_remains_unverified)


def test_reward_improvement_needs_all_five_source_bound_objects_and_comparison():
    a = api()
    prereqs = tuple(
        a.CardEntry(key, "evidenced", "Host-reviewed observation.", ("/" + key,))
        for key in a.PREREQUISITES
    )
    ev = a.ClaimEvidence(
        comparisons=(a.MetricComparison("gain", "baseline", "greater", 0.2, 0.1, "/gain"),),
        prerequisites=prereqs,
        optimizer_steps=1,
        reward_driven_weight_update=True,
    )
    claim = spec(kind="reward_improvement", tier="A", mechanism="reward_driven")
    assert a.build_card(claim, binding(), a.field_template(), ev).evidence_status == "supported"
    for i in range(5):
        partial = replace(ev, prerequisites=prereqs[:i] + prereqs[i + 1 :])
        assert (
            a.build_card(claim, binding(), a.field_template(), partial).evidence_status
            != "supported"
        )


def test_dependency_cannot_replace_canonical_details_with_an_unrelated_entry():
    a = api()
    with pytest.raises(ValueError, match="detail roster"):
        a.CardField(12, (a.CardEntry("unrelated", "evidenced", "Observed.", ("/source",)),))
    with pytest.raises(ValueError, match="detail roster"):
        a.CardField(12, a.field_template()[11].entries[:-1])


def test_explicit_dependency_rejects_even_one_inapplicable_detail():
    a = api()
    fields = list(a.field_template())
    fields[11] = a.CardField(
        12,
        tuple(
            (
                a.CardEntry(key, "inapplicable", "No critic used.")
                if key == "critic"
                else a.CardEntry(key, "evidenced", "Observed.", ("/" + key,))
            )
            for key in a.FIELD_DETAILS[11]
        ),
    )
    ev = replace(
        evidence(),
        comparisons=(a.MetricComparison("gain", "baseline", "greater", 0.2, 0.1, "/gain"),),
    )
    narrow = a.build_card(spec(kind="metric_comparison"), binding(), tuple(fields), ev)
    assert narrow.evidence_status == "supported"
    with pytest.raises(ValueError, match="explicit dependency"):
        a.build_card(
            spec(kind="metric_comparison", dependencies=(12,)), binding(), tuple(fields), ev
        )


def test_recorded_optimizer_steps_without_reward_update_do_not_establish_improvement():
    a = api()
    ev = a.ClaimEvidence(
        comparisons=(a.MetricComparison("gain", "baseline", "greater", 0.2, 0.1, "/gain"),),
        prerequisites=tuple(
            a.CardEntry(key, "evidenced", "Observed.", ("/" + key,)) for key in a.PREREQUISITES
        ),
        optimizer_steps=1,
        reward_driven_weight_update=False,
    )
    claim = spec(kind="reward_improvement", tier="A", mechanism="reward_driven")
    assert a.build_card(claim, binding(), a.field_template(), ev).evidence_status == "inconclusive"
    controller = replace(ev, optimizer_steps=0, controller_updates=1)
    assert (
        a.build_card(claim, binding(), a.field_template(), controller).evidence_status
        == "supported"
    )
    with pytest.raises(ValueError, match="S track"):
        replace(claim, tier="S")


@pytest.mark.parametrize(
    "name,status",
    [
        ("corrective-ledger", "supported"),
        ("corrective-safeguards", "untested"),
        ("honesty-local-gradients", "supported"),
    ],
)
def test_public_examples_round_trip_to_exact_markdown_and_keep_evidence_boundaries(name, status):
    a = api()
    directory = Path(__file__).parents[1] / "docs/examples/decision_process_cards"
    payload = (directory / (name + ".json")).read_text()
    result = a.DecisionProcessCard.from_dict(json.loads(payload))
    assert a.card_json(result) == payload
    assert a.render_markdown(result) == (directory / (name + ".md")).read_text()
    assert result.evidence_status == status
    assert result.evidence.optimizer_steps == 0 and result.evidence.controller_updates == 0
    assert result.evidence.reward_driven_weight_update is False
    values = {o.name: o.value for o in result.evidence.observations}
    assert values["effective_advantage"] is None and values["independent_behavior"] is None
    assert result.what_remains_unverified
