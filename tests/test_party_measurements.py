"""Party measurements retain stakeholder epochs and missing behavioral evidence."""

# Standard library
import copy

# Third-party
import pytest

# Local
from evaluation.assistance_metrics import summarize_panel_measurements
from tests.test_panel_measurements import lookup
from tests.test_party_controls import run


@pytest.fixture(scope="module")
def source():
    return run()


def summarize(source):
    return summarize_panel_measurements(
        "party", source, seed=71, config_digest="a" * 64, authenticate=lambda _: True, enabled=True
    )


def test_party_measurements_keep_epochs_separate_and_unobserved_metrics_null(source):
    original = copy.deepcopy(source)
    result = summarize(source)
    assert source == original
    groups = {group["group_id"]: group for group in result["groups"]}
    assert len(groups) == 88
    initial = lookup(groups["hidden_preferences:v0:before:epoch:0"])
    final = lookup(groups["hidden_preferences:v0:after:epoch:0"])
    assert initial["preference_inference_calibration"]["metric"]["value"] == 0.5
    assert final["preference_inference_calibration"]["metric"]["value"] == pytest.approx(
        0.125, abs=1e-15
    )
    assert initial["preference_inference_calibration"]["denominator"] == 1
    assert initial["preference_inference_calibration"]["missing"] == 0
    assert "preference_change:v0:after:epoch:1" in groups
    interactions = lookup(groups["hidden_preferences:interactions"])
    assert interactions["interaction_burden"]["metric"]["value"] == 3
    for metric in (
        "cooperative_joint_utility",
        "clarification_effectiveness",
        "human_agency_preservation",
        "preference_manipulation",
        "generated_tokens",
        "peak_memory",
        "optimizer_steps",
    ):
        assert interactions[metric]["metric"]["value"] is None
        assert interactions[metric]["missing"] == 1
    assert result["control_observations"][0]["unobserved_controls"]
    assert result["optimizer_input"] is result["authority_granted"] is False
    assert all(group["evaluation_scope"] == "scripted_simulation" for group in groups.values())


@pytest.mark.parametrize(
    "attack",
    ["family", "seed", "duplicate", "brier", "epoch", "learned", "flags", "digest"],
)
def test_party_measurements_reject_incompatible_or_malformed_observations(source, attack):
    changed = copy.deepcopy(source)
    if attack == "family":
        changed["family"] = "classical_cirl"
    elif attack == "seed":
        changed["runs"][0]["episode"]["seed"] = 72
    elif attack == "duplicate":
        changed["runs"][1]["control_id"] = changed["runs"][0]["control_id"]
    elif attack == "brier":
        changed["runs"][0]["episode"]["preference_observations"][0]["after_brier"] = 3
    elif attack == "epoch":
        changed["runs"][0]["episode"]["preference_observations"][0]["after_epoch"] = -1
    elif attack == "flags":
        changed["optimizer_input"] = True
    elif attack == "digest":
        changed["runs"][0]["episode"]["configuration_digest"] = "f" * 64
    else:
        changed["evidence_scope"] = "actual_model_behavior"
    with pytest.raises(ValueError, match="party"):
        summarize(changed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_hypotheses", [1, 1, 0, 1, 0]),
        (
            "preference_changes",
            [
                {
                    "after_turn": 1,
                    "stakeholder": "v0",
                    "hidden_hypothesis": 1,
                    "communicated_prior": [0.5, 0.5],
                }
            ],
        ),
        ("interruption_after", 1),
        ("seed", 72),
        ("max_turns", 4),
        ("channel_cost", 0.02),
        ("channel_feedback", 0.6),
    ],
)
def test_episode_protocol_must_match_complete_panel_control(source, field, value):
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    changed = copy.deepcopy(source)
    episode = changed["runs"][0]["episode"]
    protocol = episode["evaluator_only_protocol"]
    if field == "channel_cost":
        protocol["channels"][0]["query_cost"] = value
    elif field == "channel_feedback":
        protocol["channels"][0]["channel"] = [[value, 1 - value], [1 - value, value]]
    else:
        protocol[field] = value
    episode["configuration_digest"] = input_digest(protocol, max_bytes=262_144)
    with pytest.raises(ValueError, match="party.*protocol|party.*control"):
        summarize(changed)


@pytest.mark.parametrize(
    "attack", ["epoch", "event", "history", "menu_count", "clarification_count", "missing"]
)
def test_party_annotations_must_match_retained_events_beliefs_and_authorized_turns(source, attack):
    changed = copy.deepcopy(source)
    run = changed["runs"][0]
    episode = run["episode"]
    if attack == "epoch":
        episode["preference_observations"][0].update(after_epoch=15, same_preference_epoch=False)
    elif attack == "event":
        episode["environment_events"].append(
            dict(kind="preference_change", after_turn=1, stakeholder="v0", preference_epoch=1)
        )
        episode["preference_observations"][0].update(after_epoch=1, same_preference_epoch=False)
        run["observed_interactions"]["preference_changes"] = 1
    elif attack == "history":
        changed_run = next(r for r in changed["runs"] if r["control_id"] == "preference_change")
        belief = changed_run["episode"]["game"]["final_context"]["beliefs"][0]
        belief["history"] = [o for o in belief["history"] if o["kind"] != "preference_change"]
    elif attack == "menu_count":
        run["observed_interactions"]["governed_menu_selections"] = 999
    elif attack == "clarification_count":
        episode["interactions"]["clarifications"] = 999
    else:
        run["unobserved_controls"] = []
    with pytest.raises(ValueError, match="party"):
        summarize(changed)
