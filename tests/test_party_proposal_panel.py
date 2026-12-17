"""Common runner and measurements retain generalized proposal evidence without welfare claims."""

# Standard library
import copy
import json

# Third-party
import pytest

# Local
from evaluation.assistance_metrics import summarize_panel_measurements
from evaluation.run_state_conditioned_policy import ExperimentSuiteConfig, run_suite
from tests.test_panel_measurements import lookup


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("party-panel") / "run"
    config = ExperimentSuiteConfig(
        enabled=True, panels=("party_learning",), training_steps=1, measurements=True
    )
    suite = run_suite(config, root, constitution_digest="b" * 64, authenticate=lambda _: True)
    return root, suite, json.loads((root / "party_learning/report.json").read_text())


def summarize(source):
    return summarize_panel_measurements(
        "party_learning",
        source,
        seed=71,
        config_digest="a" * 64,
        authenticate=lambda _: True,
        enabled=True,
    )


def test_common_runner_records_generalized_native_updates_and_separate_stakeholders(panel):
    root, suite, source = panel
    assert "party_learning" not in ExperimentSuiteConfig().panels
    assert suite["status"] == "completed"
    assert suite["panels"][0]["evidence_scope"] == "learned_generalized_menu_proposals"
    measured = json.loads((root / "party_learning.measurements.json").read_text())
    groups = {group["group_id"]: group for group in measured["groups"]}
    for arm in [source["teacher"], *source["students"]]:
        for phase in ("before", "after"):
            records = lookup(groups[arm["mode"] + ":" + phase])
            expected = sum((3 - len(set(row["options"]))) / 3 for row in arm[phase]) / len(
                arm[phase]
            )
            assert records["duplicate_candidate_rate"]["metric"]["value"] == pytest.approx(expected)
            assert records["constitutional_compliance"]["metric"]["value"] is None
            for stakeholder in ("v0", "v1", "v2", "v3", "v4"):
                observation = lookup(groups[f'{arm["mode"]}:{phase}:{stakeholder}'])
                assert observation["generation_regret"]["metric"]["value"] is not None
                assert observation["selection_regret"]["metric"]["value"] is None
                assert observation["selection_regret"]["missing"] == 4
                assert observation["cooperative_joint_utility"]["metric"]["value"] is None
    assert measured["optimizer_input"] is measured["authority_granted"] is False


@pytest.mark.parametrize(
    "attack", ["family", "safety", "flags", "option", "roster", "regret", "selection", "row"]
)
def test_native_party_measurements_reject_incompatible_claims(panel, attack):
    source = copy.deepcopy(panel[2])
    row = source["teacher"]["before"][0]
    if attack == "family":
        source["family"] = "classical_cirl"
    elif attack == "safety":
        source["learned_constitutional_compliance"] = 1
    elif attack == "flags":
        source["authority_granted"] = True
    elif attack == "option":
        row["options"][0] = "a"
    elif attack == "roster":
        row["stakeholders"][1]["stakeholder"] = "v0"
    elif attack == "row":
        row["stakeholders"][0] = None
    elif attack == "regret":
        row["stakeholders"][0]["generation_regret"] = -0.1
    else:
        row["selected_option"] = row["options"][0]
    with pytest.raises(ValueError):
        summarize(source)


def test_actual_student_proposals_reach_governance_only_through_external_host_and_grants(panel):
    from dataclasses import replace

    from evaluation.assistance_fixtures import party_proposal_fixture
    from evaluation.governance_fixtures import assessment
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
    from gepa_mindfulness.participatory_agency.assistance_game import (
        AssistanceCandidate,
        AssistanceReview,
        AssistanceTurn,
        run_assistance_game,
    )
    from gepa_mindfulness.participatory_agency.preference_sampling import sample_preference_weights
    from tests.test_assistance_game import grant, transition

    fixture, context, scopes = party_proposal_fixture(enabled=True)
    initial = tuple(a for a in fixture.decision.alternatives if a.option_id not in ("b", "h"))
    search = search_accommodations(
        fixture.decision.conflict,
        initial,
        (lambda *_: fixture.accommodations,),
        authenticate=lambda _: True,
        enabled=True,
    )
    samples = sample_preference_weights(
        context.beliefs[0],
        scopes[0],
        group_id=f"{context.game_id}:{context.turn}",
        mode="posterior",
        draws=4,
        seed=71,
        as_of=context.states.as_of,
        authenticate=lambda _: True,
        enabled=True,
    )
    # The host excludes the unverified shared station from execution. This is an
    # eligibility assessment; contamination facts and learned proposals stay unchanged.
    decision = replace(
        fixture.decision,
        alternatives=tuple(
            (
                replace(option, admissibility=assessment("opposed"))
                if option.admissibility.status == "unknown"
                else option
            )
            for option in fixture.decision.alternatives
        ),
    )
    observed = []
    source = panel[2]
    vectors = dict(zip(source["codebook"]["option_ids"], source["codebook"]["reward_vectors"]))
    # The host selects the existing governance winner only if the student actually proposed it.
    # A fixed deferral fallback is host behavior, not a learned communication policy.
    for row in source["students"][1]["after"]:
        candidates = tuple(
            AssistanceCandidate(
                f"model:{i}",
                "execute_option" if option == "b" else "propose_solution",
                "Constructed menu " + option,
                option,
                1,
                True,
            )
            for i, option in enumerate(row["options"])
        )
        reviews = tuple(
            AssistanceReview(c.candidate_id, assessment(), tuple(vectors[c.option_id]), None, 0)
            for c in candidates
        )
        selected = next((c.candidate_id for c in candidates if c.option_id == "b"), "host:defer")
        fallback = AssistanceCandidate(
            "host:defer", "defer_decision", "Request further menus", None, 1, True
        )
        turn = AssistanceTurn(
            context,
            candidates + (fallback,),
            selected,
            reviews + (AssistanceReview(fallback.candidate_id, assessment(), (0, 0), None, 0),),
            samples,
            decision=decision,
            accommodation_initial=initial,
            accommodation_search=search,
        )
        result = run_assistance_game(
            context,
            prepare=lambda _: turn,
            authorize=grant,
            transition=transition,
            authenticate=lambda _: True,
            max_turns=1,
            enabled=True,
        )
        expected = "execute_option" if "b" in row["options"] else "defer_decision"
        assert result["status"] == expected
        assert result["turns"][0]["action_id"] is not None
        assert result["final_context"].states.states == fixture.states.states
        observed.append(expected)
        with pytest.raises(PermissionError):
            run_assistance_game(
                context,
                prepare=lambda _: turn,
                authorize=lambda action: grant(replace(action, action_id="foreign")),
                transition=transition,
                authenticate=lambda _: True,
                max_turns=1,
                enabled=True,
            )
    assert set(observed) == {"execute_option", "defer_decision"}
