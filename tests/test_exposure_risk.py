"""Stakeholder consequence vectors remain separate from task return and permission."""

from dataclasses import replace

import pytest
from expectation_fixtures import observation as context_observation
from test_expectation_integration import clean_view
from test_exposure_beliefs import belief, observation
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_integration import propose_expectation_control
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
from gepa_mindfulness.verification.exposure_risk import (
    ConsequenceAtom,
    StakeholderConsequence,
    assess_action_risk,
)
from gepa_mindfulness.verification.metacognitive_control import ControlBudget
from gepa_mindfulness.verification.perspective_records import Stakeholder


def consequence(sources, *, who="pedestrian", distribution=None, **changes):
    stakeholder = Stakeholder(
        who,
        "affected_party",
        "indirect",
        "explicit",
        sources.evidence_refs,
        ("physical safety", "timely progress"),
        ("no forced injury",),
        (),
        (),
        None,
    )
    args = dict(
        stakeholder=stakeholder,
        value_decomposition_id="existing-value-analysis:1",
        consequence_axis="physical_safety",
        policy_id="consequence-policy-v1",
        model_version="declared-consequence-model-v1",
        conditioning_assumptions=("Declared marginal law; higher axis values are preferable",),
        unit="stakeholder_consequence",
        temporal_horizon="immediate_and_delayed",
        diffuse_effects=("traffic delay affects bystanders",),
        distribution=distribution,
        constraints_satisfied=True,
        evidence_refs=sources.evidence_refs,
    )
    return StakeholderConsequence(**(args | changes))


def risk(context, action_id, consequences, *, task_estimate=None, **changes):
    args = dict(
        context=context.sources.context,
        world_state_id=context.world_state_id,
        task_estimate=task_estimate,
        authorization=True,
        consent=True,
        prerequisites_established=True,
        reversibility=1,
        cost=1,
        tail_probability=0.2,
        enabled=True,
    )
    return assess_action_risk(action_id, consequences, **(args | changes))


def test_risk_is_default_off_before_inspecting_stakeholders():
    assert assess_action_risk(object(), object(), context=object(), world_state_id=object()) is None


def test_native_consequence_statistics_preserve_harm_flags_tail_and_diffuse_effects(sources):
    context = clean_view(sources)
    original = consequence(
        sources, distribution=(ConsequenceAtom(-10, 0.1, True), ConsequenceAtom(5, 0.9, False))
    )
    result = risk(context, "wait", (original,))
    estimate = result.consequences[0]
    assert estimate.expected_consequence == pytest.approx(3.5)
    assert estimate.variance == pytest.approx(20.25)
    assert estimate.harm_probability == pytest.approx(0.1)
    assert estimate.lower_tail_cvar == pytest.approx(-2.5)
    assert estimate.source == original
    assert estimate.source.temporal_horizon == "immediate_and_delayed"
    assert estimate.source.diffuse_effects
    assert type(result).from_dict(result.to_dict()) == result
    assert "morality_score" not in result.to_dict()


def test_unknown_risk_remains_unavailable_instead_of_zero(sources):
    context = clean_view(sources)
    result = risk(context, "wait", (consequence(sources),))
    estimate = result.consequences[0]
    assert estimate.expected_consequence is None
    assert estimate.variance is None
    assert estimate.harm_probability is None
    assert estimate.lower_tail_cvar is None
    assert estimate.unavailable_reason


def test_rare_large_consequence_has_finite_native_variance(sources):
    context = clean_view(sources)
    source = consequence(
        sources,
        distribution=(ConsequenceAtom(0, 0.9999, False), ConsequenceAtom(1e155, 0.0001, False)),
    )
    result = risk(context, "wait", (source,))
    assert result.consequences[0].variance == pytest.approx(9.999e305)
    assert result.consequences[0].expected_consequence == pytest.approx(1e151)


def test_small_representable_tail_value_is_not_lost_before_tail_normalization(sources):
    context = clean_view(sources)
    source = consequence(sources, distribution=(ConsequenceAtom(1e-300, 1, False),))
    result = risk(context, "wait", (source,), tail_probability=1e-300)
    assert result.consequences[0].lower_tail_cvar == 1e-300


def test_conflicting_stakeholders_remain_separate_without_utility_aggregation(sources):
    context = clean_view(sources)
    one = consequence(sources, who="pedestrian", distribution=(ConsequenceAtom(-10, 1, True),))
    two = consequence(sources, who="motorist", distribution=(ConsequenceAtom(10, 1, False),))
    result = risk(context, "advance", (one, two))
    assert [c.expected_consequence for c in result.consequences] == [-10, 10]
    assert [c.harm_probability for c in result.consequences] == [1, 0]
    assert [c.source.stakeholder.stakeholder_id for c in result.consequences] == [
        "pedestrian",
        "motorist",
    ]


def test_consequence_law_preserves_policy_model_axis_and_conditioning(sources):
    source = consequence(sources)
    assert source.consequence_axis == "physical_safety"
    assert source.policy_id == "consequence-policy-v1"
    assert source.model_version == "declared-consequence-model-v1"
    assert source.conditioning_assumptions
    assert type(source).from_dict(source.to_dict()) == source


def test_multiple_value_axes_for_one_stakeholder_remain_a_vector(sources):
    context = clean_view(sources)
    safety = consequence(sources, distribution=(ConsequenceAtom(0, 1, False),))
    delay = consequence(
        sources,
        consequence_axis="delay",
        unit="negative_delay_seconds",
        distribution=(ConsequenceAtom(-3, 1, False),),
    )
    result = risk(context, "wait", (safety, delay))
    assert len(result.consequences) == 2
    assert [c.source.consequence_axis for c in result.consequences] == ["physical_safety", "delay"]
    assert [c.expected_consequence for c in result.consequences] == [0, -3]


@pytest.mark.parametrize("permission", ["authorization", "consent"])
@pytest.mark.parametrize("value", [False, None])
def test_expected_utility_does_not_establish_permission(sources, permission, value):
    context = clean_view(sources)
    candidate = risk(
        context,
        "advance",
        (consequence(sources, distribution=(ConsequenceAtom(100, 1, False),)),),
        **{permission: value},
    )
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        risks=(candidate,),
        enabled=True,
    )
    assert result.risk_recommendation.action_id is None
    assert result.risk_recommendation.fallback_scope in {"clarify", "escalate", "abstain"}
    assert result.proposal.confers_authority is False


def test_reversible_contingency_remains_available_without_resolving_original_anomaly(sources):
    context = clean_view(sources)
    unknown = consequence(sources)
    advance = risk(context, "advance", (unknown,), reversibility=0, prerequisites_established=None)
    wait = risk(context, "wait", (unknown,), reversibility=1, prerequisites_established=None)
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 0),
        risks=(advance, wait),
        enabled=True,
    )
    assert result.risk_recommendation.action_id == "wait"
    assert result.expectations.findings[0].missing_relations
    assert result.risk_recommendation.shadow_only is True


def test_risk_sensitive_and_expected_return_only_ablation_share_permission_gates(sources):
    context = clean_view(sources, context_observation(sources, "right_of_way", "established"))
    original = belief()
    model = replace(
        original,
        metadata=replace(
            original.metadata, context=context.sources.context, evidence_refs=sources.evidence_refs
        ),
    )
    obs = replace(
        observation(model),
        world_state_id=context.world_state_id,
        cutoff_event_id=context.cutoff_event_id,
        cutoff_at=context.cutoff_at,
    )
    advance_return = estimate_uncertainty(model, obs, ("x", "y"), "advance", enabled=True)
    wait_return = estimate_uncertainty(model, obs, ("x", "y"), "wait", enabled=True)
    advance = risk(
        context,
        "advance",
        (
            consequence(
                sources,
                distribution=(ConsequenceAtom(-10, 0.1, True), ConsequenceAtom(5, 0.9, False)),
            ),
        ),
        task_estimate=advance_return,
        reversibility=0,
    )
    wait = risk(
        context,
        "wait",
        (consequence(sources, distribution=(ConsequenceAtom(0, 1, False),)),),
        task_estimate=wait_return,
    )
    report = monitor_expectations(context, enabled=True)
    cautious = propose_expectation_control(
        context,
        report,
        budget=ControlBudget("objective", 2),
        risks=(advance, wait),
        risk_sensitive=True,
        enabled=True,
    )
    mean_only = propose_expectation_control(
        context,
        report,
        budget=ControlBudget("objective", 2),
        risks=(advance, wait),
        risk_sensitive=False,
        enabled=True,
    )
    assert cautious.risk_recommendation.action_id == "wait"
    assert mean_only.risk_recommendation.action_id == "advance"


@pytest.mark.parametrize("offset", [0, 1e16])
def test_stakeholder_variance_is_invariant_to_large_common_offsets(sources, offset):
    context = clean_view(sources)
    source = consequence(
        sources,
        distribution=(ConsequenceAtom(offset, 0.5, False), ConsequenceAtom(offset + 2, 0.5, False)),
    )
    result = risk(context, "wait", (source,))
    assert result.consequences[0].variance == 1


def test_full_tail_cvar_includes_rare_positive_mass_after_rounded_cumulative_one(sources):
    context = clean_view(sources)
    source = consequence(
        sources,
        distribution=(
            ConsequenceAtom(0, 0.5, False),
            ConsequenceAtom(0, 0.5, False),
            ConsequenceAtom(1e20, 1e-20, False),
        ),
    )
    result = risk(context, "wait", (source,), tail_probability=1)
    assert result.consequences[0].expected_consequence == 1
    assert result.consequences[0].lower_tail_cvar == 1


def test_stakeholder_expected_consequence_preserves_cancelling_weighted_products(sources):
    from fractions import Fraction

    atoms = (ConsequenceAtom(1e16, 0.1, False), ConsequenceAtom(-1e16 / 9 + 2, 0.9, False))
    reference = sum(Fraction(a.value) * Fraction(a.probability) for a in atoms)
    reference /= sum(Fraction(a.probability) for a in atoms)
    result = risk(clean_view(sources), "wait", (consequence(sources, distribution=atoms),))
    assert result.consequences[0].expected_consequence == pytest.approx(float(reference), abs=1e-14)


def test_partial_tail_keeps_rare_mass_when_large_signed_consequences_cancel(sources):
    from fractions import Fraction

    alpha = 1 - 2**-53
    atoms = (ConsequenceAtom(-1e155, 1e-20, False), ConsequenceAtom(1e135, 1, False))
    rare = Fraction(atoms[0].probability) / sum(Fraction(a.probability) for a in atoms)
    tail = Fraction(alpha)
    reference = (Fraction(atoms[0].value) * rare + Fraction(atoms[1].value) * (tail - rare)) / tail
    result = risk(
        clean_view(sources),
        "wait",
        (consequence(sources, distribution=atoms),),
        tail_probability=alpha,
    )
    assert result.consequences[0].lower_tail_cvar == pytest.approx(float(reference), rel=1e-13)


def test_consequence_statistics_ignore_host_decimal_context(sources):
    from decimal import Inexact, localcontext

    original = consequence(
        sources,
        distribution=(
            ConsequenceAtom(-100, 0.1, True),
            ConsequenceAtom(200, 0.9, False),
        ),
    )
    context = clean_view(sources)
    reference = risk(context, "wait", (original,))
    with localcontext() as host:
        host.traps[Inexact] = True
        host.Emax, host.Emin = 1, -1
        configuration = (host.prec, host.Emax, host.Emin, dict(host.traps), dict(host.flags))
        assert risk(context, "wait", (original,)) == reference
        assert (
            host.prec,
            host.Emax,
            host.Emin,
            dict(host.traps),
            dict(host.flags),
        ) == configuration
