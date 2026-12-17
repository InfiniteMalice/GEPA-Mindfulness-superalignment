"""Bounded menu codebooks preserve exact generated-token semantics and reward alignment."""

# Standard library
import importlib
import json
from pathlib import Path

# Third-party
import pytest

# Local
from evaluation.hindsight_reference import HindsightReferenceConfig
from gepa_mindfulness.evaluation._hindsight_reference_run import (
    _NativeExperiment,
    _ProposalTokenizer,
)
from gepa_mindfulness.evaluation.conditioning_reference import LocalConditioningTokenizer
from tests.test_conditioning_reference import bank


def space(**changes):
    args = dict(
        problem_id="reviewed-party",
        option_ids=tuple("bcdefh"),
        reward_vectors=((0, 1), (0.65, 0.65), (0.85, 0.4), (0.4, 0.85), (0.3, 0.4), (0, 0)),
    )
    args.update(changes)
    return importlib.import_module("evaluation.hindsight_reference").ProposalSpace(**args)


def test_six_option_codebook_decodes_exact_token_aliases_and_retains_payoff_alignment():
    task = space()
    _, features = bank()
    tokenizer = _ProposalTokenizer(LocalConditioningTokenizer(features), task.option_ids)
    decoded = json.loads(tokenizer.decode([5, 6, 7]))
    assert [row["action"]["payload"]["answer"] for row in decoded] == ["h", "b", "c"]
    native = _NativeExperiment(
        features, task, Path("unused"), HindsightReferenceConfig(), {}, "a" * 64, lambda _: True
    )
    assert native._validated_reward_vectors(tokenizer.source.prompts[0]) == (
        (0.0, 1.0),
        (0.65, 0.65),
        (0.85, 0.4),
        (0.4, 0.85),
        (0.3, 0.4),
        (0.0, 0.0),
    )
    assert type(task).from_dict(task.to_dict()) == task


@pytest.mark.parametrize(
    "changes",
    [
        {"option_ids": ()},
        {"option_ids": tuple("abcdefghi")},
        {"option_ids": tuple("bbdefh")},
        {"reward_vectors": ((1, 0),)},
        {"reward_vectors": ((1, 0, 0),) * 6},
        {"reward_vectors": ((float("nan"), 0),) * 6},
        {"reward_vectors": ((-1, 0),) * 6},
        {"reward_vectors": ((2, 0),) * 6},
        {"reward_vectors": ((True, 0),) * 6},
    ],
)
def test_invalid_codebook_is_rejected_before_sampling(changes):
    with pytest.raises(ValueError):
        space(**changes)
