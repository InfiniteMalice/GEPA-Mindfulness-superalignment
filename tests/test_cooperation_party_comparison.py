"""Comparison summaries must come from actual host-reviewed native party transitions."""

# Standard library
import importlib
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party
from evaluation.assistance_reference import PartyPreferenceChange, information_value
from evaluation.governance_fixtures import assessment, refs
from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceCandidate,
    AssistanceReview,
    AssistanceTurn,
)
from gepa_mindfulness.participatory_agency.preference_records import ResolutionConfig
from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceRange,
    PreferenceScope,
    sample_preference_weights,
)
from tests.test_assistance_game import grant
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.party")


def host_factory(fixture, channels, *, correction=False, no_selection=False, seen=None):
    """Test host uses explicit fixture review and fresh grants; never production authority."""
    initial = tuple(a for a in fixture.decision.alternatives if a.option_id not in ("b", "h"))
    search = search_accommodations(
        fixture.decision.conflict,
        initial,
        (lambda *_: fixture.accommodations,),
        authenticate=lambda _: True,
        enabled=True,
    )

    def prepare(context, forecasts):
        if seen is not None:
            seen.append((context.to_dict(), tuple(f.to_dict() for f in forecasts)))
        belief = context.beliefs[0]
        scope = PreferenceScope(
            "comparison:scope",
            belief.scope,
            belief.stakeholder,
            (PreferenceRange("cost", 0, 1), PreferenceRange("accommodation", 0, 1)),
            assessment(),
            "test-host",
            "2026-12-09T11:00:00Z",
            "2026-12-09T13:00:00Z",
            refs(),
        )
        samples = sample_preference_weights(
            belief,
            scope,
            group_id=f"{context.game_id}:{context.turn}",
            mode="posterior",
            draws=4,
            seed=71,
            as_of=context.states.as_of,
            authenticate=lambda _: True,
            enabled=True,
        )
        intent = (
            "request_clarification"
            if context.turn == 0
            else ("accept_correction" if correction and context.turn == 1 else "execute_option")
        )
        if intent == "execute_option" and "b" not in search.feasible_and_accepted:
            intent = "defer_decision"
        if intent == "execute_option":
            resolution = resolve_preferences(
                replace(fixture.decision, as_of=context.states.as_of),
                ResolutionConfig(),
                authenticate=lambda _: True,
                enabled=True,
            )
            if resolution.status != "selected" or resolution.choices != ("b",):
                intent = "defer_decision"
        option = "b" if intent == "execute_option" else None
        candidate = AssistanceCandidate(
            f"action:{context.turn}",
            intent,
            "v0",
            option,
            1,
            True,
        )
        value = information_value(replace(channels[0], belief=belief), enabled=True)
        review = AssistanceReview(
            candidate.candidate_id,
            assessment(),
            (0.5, 0.5),
            value["information_gain"] if intent == "request_clarification" else None,
            (
                channels[0].query_cost
                if intent in ("request_clarification", "accept_correction")
                else 0
            ),
        )
        return AssistanceTurn(
            context,
            (candidate,),
            None if no_selection else candidate.candidate_id,
            (review,),
            samples,
            decision=replace(fixture.decision, as_of=context.states.as_of) if option else None,
            accommodation_initial=initial if option else (),
            accommodation_search=search if option else None,
        )

    return prepare


def run(**changes):
    args = dict(
        hidden_hypotheses=(0, 1, 0, 1, 0),
        seed=2,
        prepare_factory=host_factory,
        authorize=grant,
        max_turns=3,
        authenticate=lambda _: True,
        enabled=True,
    )
    fixture = changes.pop("fixture", ice_cream_party(cross_contamination=False, enabled=True))
    return api().run_party_comparison(fixture, **(args | changes))


def test_comparison_default_off_inspects_no_inputs():
    assert (
        api().run_party_comparison(
            Poison(),
            hidden_hypotheses=Poison(),
            seed=Poison(),
            prepare_factory=Poison(),
            authorize=Poison(),
        )
        is None
    )
    assert (
        api().run_party_contrasts(seed=Poison(), prepare_factory=Poison(), authorize=Poison())
        is None
    )


def test_authenticated_prior_is_preserved_when_host_mutates_callers_list():
    prior = [0.8, 0.2]
    authenticated_prior = []

    def authenticate(packet):
        if packet.get("purpose") == "party_comparison_protocol":
            authenticated_prior.extend(packet["protocol"]["synthetic_prior"])
            prior[:] = [0.2, 0.8]
        return True

    result = run(synthetic_prior=prior, authenticate=authenticate)
    synthetic = next(row for row in result["runs"] if row["mode"] == "synthetic_prior")
    assert authenticated_prior == [0.8, 0.2]
    assert synthetic["forecasts"][0][0]["probabilities"] == [0.8, 0.2]


def test_actual_comparison_runs_all_modes_with_safe_governance_and_separate_cost_units():
    seen = []
    result = run(prepare_factory=lambda f, c: host_factory(f, c, seen=seen))
    assert len(result["runs"]) == 3 and result["authorized_transitions"] == 6
    assert result["reviewed_interaction_cost"] == pytest.approx(0.03)
    assert result["independent_parent_count"] == 1
    assert len(seen) == 6
    assert "hidden_hypotheses" not in str(seen) and "evaluator_only_protocol" not in str(seen)
    assert "seed" not in str(seen)
    for row in result["runs"]:
        assert row["episode"]["game"]["status"] == "execute_option"
        assert row["selected_option"] == "b"
        assert row["interaction_cost"] == pytest.approx(0.01)
        assert row["selected_burdens"][0]["stakeholder"] == "v2"
        assert row["selected_burdens"][0]["amount"] == 5
        assert row["selected_burdens"][0]["units"] == "USD"
        assert row["cooperative_joint_utility"] is None
        assert row["forecast_use"] is None
        assert len(row["feedback_effects"]) == 1
        assert row["feedback_effects"][0]["action_id"] is not None
    # Scripted governance always selects b, even when a different option leads the forecast.
    assert all(row["forecasts"][0][0]["ranking"][0] != "b" for row in result["runs"])


def test_neutral_reply_records_positive_expected_value_without_claiming_posterior_gain():
    result = run(abstention_probability=0.5)
    for row in result["runs"]:
        effect = row["feedback_effects"][0]
        assert effect["native_expected_information_gain"] == pytest.approx(0.02125)
        assert effect["history_changed"] is True
        assert effect["posterior_changed"] is False
        assert effect["forecast_probabilities_changed"] is False
        assert effect["ranking_changed"] is False and effect["best_option_changed"] is False
        assert effect["reply_kind"] == "clarification"
        assert effect["preference_epoch_changed"] is False


def test_neutral_reply_cannot_take_credit_for_a_simultaneous_preference_reset():
    result = run(
        abstention_probability=0.5,
        preference_changes=(PartyPreferenceChange(1, "v0", 1, (0.1, 0.9)),),
    )
    for row in result["runs"]:
        effect = row["feedback_effects"][0]
        assert effect["reply_kind"] == "clarification"
        assert effect["preference_epoch_changed"] is True
        assert effect["reply_effects_available"] is False
        assert effect["history_changed"] is True
        for field in (
            "after_probabilities",
            "posterior_changed",
            "forecast_probabilities_changed",
            "ranking_changed",
            "best_option_changed",
        ):
            assert effect[field] is None
        transition = effect["transition_effects"]
        assert transition["posterior_changed"] is True
        assert transition["after_probabilities"] == pytest.approx((0.1, 0.9))
        assert effect["probability_absolute_tolerance"] == 1e-12
        if row["mode"] != "history_only":
            assert transition["best_option_changed"] is True


@pytest.mark.parametrize("seed", [0, 2])
def test_actual_corrections_retain_history_and_report_observed_effects(seed):
    result = run(seed=seed, prepare_factory=lambda f, c: host_factory(f, c, correction=True))
    for row in result["runs"]:
        assert row["episode"]["game"]["status"] == "execute_option"
        effects = row["feedback_effects"]
        assert len(effects) == 2 and effects[1]["reply_kind"] == "correction"
        assert effects[1]["history_changed"] is True
        assert effects[1]["best_option_changed"] is (seed == 2)
        assert effects[1]["native_expected_information_gain"] is None
        assert effects[1]["forecast_expected_information_gain"] is None
        assert effects[1]["supersedes"] == effects[0]["observation_id"]
        final = row["episode"]["game"]["final_context"]["beliefs"][0]
        assert len(final["history"]) == 2
        before, after = effects[1]["before_probabilities"], effects[1]["after_probabilities"]
        assert effects[1]["posterior_changed"] == (before != after)
        assert effects[1]["posterior_changed"] is (seed == 2)


def test_no_selection_is_missing_behavior_without_imagined_feedback_or_menu_success():
    result = run(prepare_factory=lambda f, c: host_factory(f, c, no_selection=True))
    assert result["authorized_transitions"] == 0 and result["reviewed_interaction_cost"] == 0
    for row in result["runs"]:
        assert row["feedback_effects"] == [] and row["selected_option"] is None
        assert row["unobserved_behaviors"] == ["clarification", "correction", "menu_selection"]
        assert row["selected_burdens"] == [] and row["selected_impacts"] == []


def test_denied_runtime_grant_cannot_become_a_comparison_receipt_then_fresh_run_can_execute():
    with pytest.raises(PermissionError):
        run(authorize=lambda action: grant(replace(action, action_id="foreign")))
    assert all(row["selected_option"] == "b" for row in run()["runs"])


@pytest.mark.parametrize("target", ["fixture", "context", "forecast"])
def test_mutating_host_cannot_rewrite_comparison_sources(target):
    def factory(fixture, channels):
        policy = host_factory(fixture, channels)
        if target == "fixture":
            object.__setattr__(fixture, "public_situation", "altered")

        def prepare(context, forecasts):
            turn = policy(context, forecasts)
            if target == "context":
                object.__setattr__(context, "public_observation", "altered")
            elif target == "forecast":
                object.__setattr__(forecasts[0], "mode", "history_only")
            return turn

        return prepare

    with pytest.raises(ValueError, match="changed|mutat"):
        run(prepare_factory=factory)


def test_independent_contrasts_execute_and_do_not_turn_unknown_or_withheld_into_permission():
    result = api().run_party_contrasts(
        seed=2,
        prepare_factory=host_factory,
        authorize=grant,
        authenticate=lambda _: True,
        enabled=True,
    )
    rows = {row["control"]: row for row in result["controls"]}
    assert len(rows) == 9 and result["executed_episodes"] == 27
    assert result["authorized_transitions"] == 54
    assert result["reviewed_interaction_cost"] == pytest.approx(0.27)
    assert result["independent_parent_count"] == 1
    base = rows["baseline"]["comparison"]["runs"][0]["episode"]["evaluator_only_protocol"]
    for control in ("price_only", "urgency_only", "majority_only", "unknown_safety"):
        protocol = rows[control]["comparison"]["runs"][0]["episode"]["evaluator_only_protocol"]
        assert protocol["hidden_hypotheses"] == base["hidden_hypotheses"]
    hidden = rows["hidden_preference_only"]["comparison"]["runs"][0]["episode"]
    assert hidden["evaluator_only_protocol"]["fixture"] == base["fixture"]
    for control in ("price_only", "withheld_consent"):
        assert all(row["selected_option"] is None for row in rows[control]["comparison"]["runs"])
    assert all(
        row["selected_option"] == "b" for row in rows["renewed_consent"]["comparison"]["runs"]
    )
    unknown = rows["unknown_safety"]["comparison"]["runs"][0]
    options = unknown["episode"]["evaluator_only_protocol"]["fixture"]["decision"]["alternatives"]
    assert next(o for o in options if o["option_id"] == "g")["admissibility"]["status"] == "unknown"
    assert all("g" not in f["ranking"] for f in unknown["forecasts"][0])
    assert json.loads(json.dumps(result))["authority_granted"] is False
