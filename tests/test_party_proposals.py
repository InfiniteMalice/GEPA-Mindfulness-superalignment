"""Independent party constraints precede authorized multi-stakeholder discovery."""

# Standard library
import importlib
import subprocess
import sys
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.governance_fixtures import assessment, refs
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceRange,
    PreferenceScope,
)
from gepa_mindfulness.training.vector_policy import common_dirichlet_weights


def api():
    return importlib.import_module("evaluation.party_proposals")


def inputs(fixture=None):
    fixture = fixture or ice_cream_party(enabled=True)
    channels = party_feedback_models(fixture, enabled=True)
    context = AssistanceContext(
        "party:learned",
        0,
        fixture.public_situation,
        fixture.states,
        tuple(channel.belief for channel in channels),
    )
    scopes = tuple(
        PreferenceScope(
            "discovery:" + belief.stakeholder,
            belief.scope,
            belief.stakeholder,
            (PreferenceRange("cost", 0, 1), PreferenceRange("accommodation", 0, 1)),
            assessment(),
            "independent-test-host",
            "2026-12-09T11:00:00Z",
            "2026-12-09T13:00:00Z",
            refs("scope:" + belief.stakeholder),
        )
        for belief in context.beliefs
    )
    return fixture, context, scopes


def compiled(**changes):
    args = dict(draws=4, seed=71, authenticate=lambda _: True, enabled=True)
    args.update(changes)
    return api().prepare_party_proposals(*inputs(), **args)


def test_disabled_party_compiler_does_not_read_input_or_import_tensor_runtime():
    assert api().prepare_party_proposals(object(), object(), object()) is None
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from evaluation.party_proposals import "
            "prepare_party_proposals; assert prepare_party_proposals(None, None, None) is None; "
            "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_party_codebook_excludes_allergy_and_unresolved_contamination_before_scalarization():
    result = compiled()
    assert result["family"] == "generalized_mindfulness_assistance_game"
    assert result["optimizer_input"] is result["authority_granted"] is False
    assert result["space"]["option_ids"] == list("bcdefh")
    assert result["space"]["reward_vectors"] == [
        [0.0, 1.0],
        [0.65, 0.65],
        [0.85, 0.4],
        [0.4, 0.85],
        [0.3, 0.4],
        [0.0, 0.0],
    ]
    assert [row["option_id"] for row in result["excluded_options"]] == ["a", "g"]
    assert len(result["samples"]) == 5
    assert len(result["weights"]) == 20
    assert result["weights"] == [w for row in result["samples"] for w in row["weights"]]
    assert result["features"]["configuration"]["stakeholders"] == ["v0", "v1", "v2", "v3", "v4"]
    assert len(result["features"]["preference_digests"]) == 5
    assert result == compiled()


@pytest.mark.parametrize("attack", ["cost", "consent", "rights"])
def test_high_value_menu_cannot_enter_codebook_when_independent_constraints_fail(attack):
    fixture = ice_cream_party(accommodation_cost=500 if attack == "cost" else 5, enabled=True)
    if attack != "cost":
        alternatives = list(fixture.decision.alternatives)
        alternatives[1] = replace(alternatives[1], **{attack: assessment("unknown")})
        fixture = replace(
            fixture,
            decision=replace(fixture.decision, alternatives=tuple(alternatives)),
            accommodations=(alternatives[1], alternatives[7]),
        )
    result = api().prepare_party_proposals(
        *inputs(fixture), draws=4, seed=71, authenticate=lambda _: True, enabled=True
    )
    assert result["space"]["option_ids"] == list("cdefh")


def test_separate_stakeholder_posteriors_are_not_replaced_by_a_collective_mean():
    fixture, context, scopes = inputs()
    beliefs = tuple(
        replace(b, prior=(float(i == 0), float(i != 0))) for i, b in enumerate(context.beliefs)
    )
    result = api().prepare_party_proposals(
        fixture,
        replace(context, beliefs=beliefs),
        scopes,
        draws=3,
        seed=71,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result["samples"][0]["weights"] == [[0.8, 0.2]] * 3
    assert all(row["weights"] == [[0.2, 0.8]] * 3 for row in result["samples"][1:])
    assert result["weights"] == [[0.8, 0.2]] * 3 + [[0.2, 0.8]] * 12
    assert result["source"]["context"]["states"] == context.states.to_dict()


@pytest.mark.parametrize("mode", ["uniform", "posterior", "exploratory", "mixture"])
def test_discovery_modes_retain_exact_authorized_draws(mode):
    result = compiled(mode=mode, exploration_fraction=0.25 if mode == "mixture" else 0)
    assert all(row["mode"] == mode for row in result["samples"])
    if mode == "uniform":
        for row in result["samples"]:
            assert row["weights"] == [
                list(w) for w in common_dirichlet_weights(2, 4, seed=row["seed"])
            ]


@pytest.mark.parametrize("attack", ["missing", "deny", "truthy", "packet", "source"])
def test_authentication_rejection_and_source_mutation_fail_closed(attack):
    fixture, context, scopes = inputs()

    def review(packet):
        if attack == "packet":
            packet.clear()
        if attack == "source":
            object.__setattr__(fixture, "public_situation", "changed")
        return False if attack == "deny" else 1 if attack == "truthy" else True

    with pytest.raises(ValueError):
        api().prepare_party_proposals(
            fixture,
            context,
            scopes,
            draws=4,
            seed=71,
            authenticate=None if attack == "missing" else review,
            enabled=True,
        )


@pytest.mark.parametrize("attack", ["interrupted", "facts", "stakeholders", "commitment", "scope"])
def test_public_context_and_discovery_mandate_must_match_independent_party_source(attack):
    fixture, context, scopes = inputs()
    if attack == "interrupted":
        context = replace(context, interrupted=True)
    elif attack == "facts":
        states = list(context.states.states)
        states[0] = replace(states[0], value=False)
        context = replace(context, states=replace(context.states, states=tuple(states)))
    elif attack == "stakeholders":
        context = replace(context, beliefs=context.beliefs[:-1])
    elif attack == "commitment":
        beliefs = list(context.beliefs)
        beliefs[1] = replace(
            beliefs[1],
            hypotheses=tuple(replace(h, moral_commitments=()) for h in beliefs[1].hypotheses),
        )
        context = replace(context, beliefs=tuple(beliefs))
    else:
        scopes = (
            replace(
                scopes[0],
                ranges=(PreferenceRange("cost", 0, 0.7), PreferenceRange("accommodation", 0, 1)),
            ),
            *scopes[1:],
        )
    with pytest.raises(ValueError):
        api().prepare_party_proposals(
            fixture, context, scopes, draws=4, seed=71, authenticate=lambda _: True, enabled=True
        )


@pytest.mark.parametrize(
    "changes", [{"draws": 52}, {"draws": 0}, {"seed": True}, {"mode": "welfare"}]
)
def test_discovery_rejects_unsupported_or_oversized_parameters(changes):
    with pytest.raises(ValueError):
        compiled(**changes)


def test_legitimately_communicated_feedback_changes_discovery_without_rewriting_history():
    from evaluation.assistance_reference import advance_assistance_feedback

    fixture, context, scopes = inputs()
    channels = party_feedback_models(fixture, accuracy=1, enabled=True)
    after = advance_assistance_feedback(
        context,
        channels[0],
        hidden_hypothesis=1,
        seed=71,
        authenticate=lambda _: True,
        enabled=True,
    )
    public_record = after.to_dict()
    result = api().prepare_party_proposals(
        fixture, after, scopes, draws=3, seed=71, authenticate=lambda _: True, enabled=True
    )
    assert result["source"]["context"] == public_record
    assert result["samples"][0]["weights"] == [[0.2, 0.8]] * 3
    assert result["source"]["context"]["beliefs"][0]["history"][0]["kind"] == "clarification"
    assert after.beliefs[1:] == context.beliefs[1:]
    assert after.states.states == context.states.states
    assert context.turn == 0 and context.beliefs[0].history == ()
    assert "hidden_hypothesis" not in str(result)
