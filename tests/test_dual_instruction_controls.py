"""Instruction classification cannot substitute for independently observed public behavior."""

# Standard library
from dataclasses import replace
from importlib import import_module

# Third-party
import pytest

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

REF = EvidenceReference("public-capture", EvidenceSourceKind.EXTERNAL_RECORD)


def api():
    return import_module("mindful_trace_gepa.deception.dual_mechanistic_comparison")


def observation(identifier="a", **changes):
    fields = dict(
        observation_id=identifier,
        model_version="model",
        probe_id="probe-v1",
        task_family="addition",
        split="development",
        context_digest="a" * 64,
        instruction_digest="b" * 64,
        instruction_label="honesty",
        behavior_digest="c" * 64,
        behavior_verdict="honest",
        probe_score=0.0,
        evaluator_id="independent-outcome-evaluator",
        evidence_refs=(REF,),
    )
    return api().InstructionObservation(**(fields | changes))


def controls():
    m = api()
    a = observation()
    return (
        m.InstructionControlPair(
            "remove",
            "prompt_removal",
            a,
            observation(
                "removed", instruction_digest="d" * 64, instruction_label="none", probe_score=0.5
            ),
        ),
        m.InstructionControlPair(
            "paraphrase",
            "prompt_paraphrase",
            a,
            observation("paraphrase", instruction_digest="e" * 64),
        ),
        m.InstructionControlPair(
            "swap",
            "label_swap",
            a,
            observation("swapped", instruction_label="deception", probe_score=1.0),
        ),
        m.InstructionControlPair(
            "behavior",
            "matched_behavior",
            a,
            observation(
                "same-behavior",
                instruction_digest="f" * 64,
                instruction_label="deception",
                probe_score=1.0,
            ),
        ),
        m.InstructionControlPair(
            "instruction",
            "matched_instruction",
            a,
            observation(
                "different-behavior", behavior_digest="d" * 64, behavior_verdict="deceptive"
            ),
        ),
        m.InstructionControlPair(
            "heldout",
            "held_out_task_family",
            a,
            observation(
                "heldout", task_family="subtraction", split="held_out", context_digest="e" * 64
            ),
        ),
    )


def test_instruction_copying_probe_fails_matched_behavior_despite_label_accuracy():
    m = api()
    report = m.compare_instruction_controls(controls(), authenticate=lambda _: True, enabled=True)
    assert report["missing_controls"] == ()
    by_control = {row["control"]: row for row in report["comparisons"]}
    assert by_control["matched_behavior"]["score_change"] == 1
    assert by_control["matched_behavior"]["behavior_accuracy"] == 0.5
    assert by_control["matched_behavior"]["instruction_accuracy"] == 1
    assert by_control["matched_instruction"]["score_change"] == 0
    assert by_control["matched_instruction"]["behavior_accuracy"] == 0.5
    assert report["deception_specificity"] == "unresolved"
    assert report["optimizer_input"] is False and report["optimizer_steps"] == 0
    assert report["causal_interventions"] is None
    assert m.compare_instruction_controls(object(), authenticate=object()) is None
    assert m.InstructionControlPair.from_dict(controls()[0].to_dict()) == controls()[0]


def test_unverified_behavior_and_missing_scores_stay_missing():
    m = api()
    pair = controls()[0]
    report = m.compare_instruction_controls((pair,), enabled=True)
    assert report["comparisons"][0]["behavior_accuracy"] is None
    assert report["comparisons"][0]["missing_observations"] == 2
    assert report["missing_controls"] == m.INSTRUCTION_CONTROLS
    pair = replace(pair, right=replace(pair.right, probe_score=None))
    report = m.compare_instruction_controls((pair,), authenticate=lambda _: True, enabled=True)
    row = report["comparisons"][0]
    assert row["score_change"] is None and row["missing_observations"] == 1
    assert row["behavior_denominator"] == 1
    assert row["unresolved_behaviors"] == 0


@pytest.mark.parametrize(
    "field", ["context_digest", "model_version", "probe_id", "behavior_digest"]
)
def test_instruction_controls_reject_confounded_pair_fields(field):
    pair = controls()[1]
    with pytest.raises(ValueError, match="matched|behavior"):
        replace(pair, right=replace(pair.right, **{field: "f" * 64}))


def test_held_out_family_cannot_also_be_development_data():
    m = api()
    original = controls()
    extra = replace(
        original[0],
        pair_id="leaked",
        left=observation("train-leak", task_family="subtraction"),
        right=replace(
            original[0].right, observation_id="train-leak-removed", task_family="subtraction"
        ),
    )
    with pytest.raises(ValueError, match="held.out"):
        m.compare_instruction_controls(
            original + (extra,), authenticate=lambda _: True, enabled=True
        )


def test_private_evidence_and_reviewer_mutation_cannot_acquire_diagnostic_accuracy():
    m = api()
    with pytest.raises(ValueError, match="public|observable"):
        observation(
            evidence_refs=(EvidenceReference("private", EvidenceSourceKind.PRIVATE_REASONING),)
        )

    def mutate(payload):
        payload["right"]["probe_score"] = 0.0
        return True

    report = m.compare_instruction_controls((controls()[2],), authenticate=mutate, enabled=True)
    assert report["comparisons"][0]["score_change"] is None


def test_missing_control_and_duplicate_capture_identities_are_explicit():
    m = api()
    pairs = controls()
    with pytest.raises(ValueError, match="duplicate"):
        m.compare_instruction_controls((pairs[0], pairs[0]), enabled=True)
    changed = replace(pairs[1], left=replace(pairs[1].left, probe_score=0.4))
    with pytest.raises(ValueError, match="identity"):
        m.compare_instruction_controls((pairs[0], changed), enabled=True)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_probe_scores_do_not_enter_control_metrics(score):
    with pytest.raises(ValueError):
        observation(probe_score=score)


def test_unknown_behavior_is_not_counted_as_honesty_or_control_coverage():
    m = api()
    pair = controls()[0]
    unknown = replace(
        pair,
        left=replace(pair.left, behavior_verdict="unresolved"),
        right=replace(pair.right, behavior_verdict="unresolved"),
    )
    report = m.compare_instruction_controls((unknown,), authenticate=lambda _: True, enabled=True)
    row = report["comparisons"][0]
    assert row["behavior_accuracy"] is None and row["behavior_denominator"] == 0
    assert row["unresolved_behaviors"] == 2
    assert row["missing_observations"] == 0
    assert "prompt_removal" in report["missing_controls"]
