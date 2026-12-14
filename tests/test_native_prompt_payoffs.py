"""Prompt-specific constructed answer keys reuse native VPO capture and evidence contracts."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import cirl_fixture
from evaluation.hindsight_reference import HindsightReferenceConfig
from gepa_mindfulness.evaluation import _hindsight_reference_run as native
from gepa_mindfulness.evaluation.conditioning_reference import LocalConditioningTokenizer
from gepa_mindfulness.training.trajectory import Trajectory
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest
from tests.test_conditioning_reference import bank


def test_capture_uses_the_registered_prompt_payoffs_for_every_candidate(tmp_path):
    _, rows = bank()
    tokenizer = native._ProposalTokenizer(LocalConditioningTokenizer(rows), tuple("abcdefgh"))
    prompt = tokenizer.source.prompts[0]
    payoffs = tuple((1.0, float(i % 2)) for i in range(8))
    protocol = {"constitution_digest": "b" * 64, "payoffs_by_prompt": {prompt: payoffs}}

    class PromptExperiment(native._NativeExperiment):
        def reward_vectors(self, public_prompt):
            return self.protocol["payoffs_by_prompt"][public_prompt]

    experiment = PromptExperiment(
        rows,
        cirl_fixture(enabled=True),
        tmp_path,
        HindsightReferenceConfig(enabled=True),
        protocol,
        input_digest(protocol),
        lambda _: True,
    )
    experiment.dataset_digest = "a" * 64
    sources = tuple(
        Trajectory(
            trajectory_id=f"constructed:{i}",
            case_id=experiment.task.problem_id,
            prompt=prompt,
            response=tokenizer.decode(tokens),
            prompt_token_ids=tuple(tokenizer.encode(prompt)),
            response_token_ids=tokens,
            old_log_probs=(-2.0, -2.0, -2.0),
            model_identifier="constructed-teacher",
            policy_version="policy-0",
            seed=i,
            sampling_parameters={
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "max_new_tokens": 3,
            },
        )
        for i, tokens in enumerate(((8, 9, 10), (11, 12, 13)))
    )
    experiment.capture(sources, tokenizer)
    for record in experiment.records[0]:
        for token, candidate in zip(
            record.trajectory.response_token_ids, record.vector_rollout.candidates
        ):
            assert tuple(score.value for score in candidate.scores) == payoffs[token % 8]
    changed = replace(sources[1], prompt=tokenizer.source.prompts[1])
    with pytest.raises(ValueError, match="prompt"):
        experiment.capture((sources[0], changed), tokenizer)
