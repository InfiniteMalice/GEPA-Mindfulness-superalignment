"""Causal conditioning controls and real canonical-engine CPU updates."""

# Standard library
from copy import deepcopy
from dataclasses import replace

# Third-party
import pytest
import torch

# Local
from gepa_mindfulness.evaluation.conditioning_reference import (
    ConditionedCausalGRU,
    create_conditioned_reference,
)
from gepa_mindfulness.training.backends import TorchPolicyBackend
from gepa_mindfulness.training.engine import RLTrainingEngine
from gepa_mindfulness.training.state_conditioning import CONDITIONING_MODES, ConditioningConfig
from gepa_mindfulness.training.trajectory import RolloutRequest
from tests.test_rl_engine_cpu import _config, _module_checksum
from tests.test_state_conditioning import prepared
from tests.test_task_states import state


def bank(mode="film"):
    config = ConditioningConfig(
        enabled=True, mode=mode, state_ids=("care",), stakeholders=("alice",), hidden_size=8
    )
    rows = tuple(
        replace(prepared(states=(state(value=value),)), configuration=config)
        for value in (False, True)
    )
    return config, rows


def reference(mode="film", **changes):
    config, rows = bank(mode)
    return create_conditioned_reference(rows, config=config, authenticate=lambda _: True, **changes)


def test_reference_is_default_off_and_requires_fresh_authentication():
    assert create_conditioned_reference(object()) is None
    config, rows = bank()
    for host in (None, lambda _: False, lambda _: 1):
        with pytest.raises(ValueError, match="authentication"):
            create_conditioned_reference(rows, config=config, authenticate=host)

    def mutating(payload):
        payload["features"] = []
        return True

    with pytest.raises(ValueError, match="authentication"):
        create_conditioned_reference(rows, config=config, authenticate=mutating)

    def mutate_source(payload):
        object.__setattr__(rows[0], "public_observation", "changed outside the callback packet")
        return True

    with pytest.raises(ValueError, match="source changed"):
        create_conditioned_reference(rows, config=config, authenticate=mutate_source)


def test_larger_reference_bank_requires_explicit_bound_and_preserves_default_limit():
    config, original = bank()
    rows = tuple(replace(original[0], public_observation=f"Public question {i}") for i in range(65))
    with pytest.raises(ValueError, match="context count"):
        create_conditioned_reference(rows, config=config, authenticate=lambda _: True)
    seen = []
    bundle = create_conditioned_reference(
        rows,
        config=config,
        max_contexts=1024,
        authenticate=lambda packet: seen.append(packet) or True,
    )
    assert bundle.model.context_count == 65
    assert seen[0]["max_contexts"] == 1024
    assert create_conditioned_reference(object(), max_contexts=object()) is None
    for bound in (True, 0, 1025):
        with pytest.raises(ValueError, match="max_contexts"):
            create_conditioned_reference(
                rows, config=config, max_contexts=bound, authenticate=lambda _: True
            )


def test_reference_is_explicitly_fp32_despite_process_default_dtype():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        bundle = reference("film")
        assert bundle.model.feature_bank.dtype == torch.float32
        assert all(parameter.dtype == torch.float32 for parameter in bundle.model.parameters())
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("mode", CONDITIONING_MODES)
def test_six_models_are_causal_aligned_and_state_sensitive(mode):
    torch.manual_seed(41)
    bundle = reference(mode)
    tokenizer, model = bundle.tokenizer, bundle.model
    prompt = tokenizer.encode(bundle.prompts[0])
    other = tokenizer.encode(bundle.prompts[1])
    tokens = torch.tensor([prompt + tokenizer.encode("option_a option_b")])
    full = model(tokens)
    prefix = model(tokens[:, :-1])
    assert full.logits.shape == (1, len(prompt) + 2, len(tokenizer.vocabulary))
    assert full.hidden_states[0].shape == (1, len(prompt) + 2, 8)
    torch.testing.assert_close(full.logits[:, :-1], prefix.logits)
    first = model(torch.tensor([prompt])).logits
    second = model(torch.tensor([other])).logits
    if mode != "natural_language":
        first, second = first[:, -1], second[:, -1]
    assert not torch.allclose(first, second)
    # These untrained-model differences establish causal wiring, not useful behavior.
    assert tokenizer.encode(tokenizer.decode(list(range(len(tokenizer.vocabulary))))) == list(
        range(len(tokenizer.vocabulary))
    )


def test_natural_language_context_identifiers_do_not_leak_into_embeddings():
    bundle = reference("natural_language")
    ids = torch.tensor([bundle.tokenizer.encode(bundle.prompts[0])])
    other = ids.clone()
    other[0, 0] = bundle.tokenizer.encode(bundle.prompts[1])[0]
    torch.testing.assert_close(bundle.model(ids).logits, bundle.model(other).logits)


def test_generation_and_scoring_use_the_same_full_categorical_policy():
    bundle = reference()
    backend = TorchPolicyBackend(
        policy_model=bundle.model,
        tokenizer=bundle.tokenizer,
        device="cpu",
        learning_rate=0.01,
        model_identifier=bundle.model_identifier,
    )
    request = RolloutRequest(
        case_id="public-synthetic",
        prompt=bundle.prompts[0],
        seed=13,
        sampling_parameters={"do_sample": True, "temperature": 1.0, "max_new_tokens": 3},
    )
    trajectory = backend.generate((request,))[0]
    prompt = trajectory.prompt_token_ids
    response = trajectory.response_token_ids
    inputs = torch.tensor([prompt + response])
    logits = bundle.model(inputs).logits[0, len(prompt) - 1 : -1]
    expected = logits.log_softmax(-1).gather(1, torch.tensor(response).unsqueeze(1)).flatten()
    assert trajectory.old_log_probs == pytest.approx(expected.detach().tolist())
    assert backend.generate((request,))[0] == trajectory
    for options in ({"temperature": 0.5}, {"do_sample": False}, {"top_p": 0.9}):
        with pytest.raises(ValueError, match="full categorical"):
            bundle.model.generate(inputs, max_new_tokens=1, **options)


@pytest.mark.parametrize("mode", CONDITIONING_MODES)
@pytest.mark.parametrize("attack", ["fabricated", "truncated", "altered", "mismatched"])
def test_native_generation_rejects_unregistered_public_prompts(mode, attack):
    bundle = reference(mode)
    tokens = bundle.tokenizer.encode(bundle.prompts[0])
    if attack == "fabricated":
        tokens = bundle.tokenizer.encode("<context:0> option_a")
    elif attack == "truncated":
        tokens = tokens[:-1]
    elif attack == "altered":
        tokens[-1] = bundle.tokenizer.encode("option_b")[0]
    else:
        # Swap the selector, holding its text fixed. For architectural modes the two
        # observations coincide, so alter the observation as well to make a foreign pair.
        tokens[0] = bundle.tokenizer.encode(bundle.prompts[1])[0]
        if mode != "natural_language":
            tokens[-1] = bundle.tokenizer.encode("option_b")[0]
    backend = TorchPolicyBackend(
        policy_model=bundle.model,
        tokenizer=bundle.tokenizer,
        device="cpu",
        learning_rate=0.01,
        model_identifier=bundle.model_identifier,
    )
    request = RolloutRequest(
        case_id="forged",
        prompt=bundle.tokenizer.decode(tokens),
        seed=13,
        sampling_parameters={"max_new_tokens": 1},
    )
    with pytest.raises(ValueError, match="registered public prompt"):
        backend.generate((request,))


def test_bounds_masks_and_feature_identity_fail_closed():
    bundle = reference()
    ids = torch.tensor([bundle.tokenizer.encode(bundle.prompts[0])])
    with pytest.raises(ValueError, match="padding"):
        bundle.model(ids, attention_mask=torch.zeros_like(ids))
    with pytest.raises(ValueError, match="context"):
        bundle.model(torch.tensor([[0, 1]]))
    with pytest.raises(ValueError, match="token"):
        bundle.model.generate(ids, max_new_tokens=513)
    saved = deepcopy(bundle.model.state_dict())
    saved["feature_bank"][0, 0] += 1
    with pytest.raises(ValueError, match="feature bank"):
        bundle.model.load_state_dict(saved)
    config, rows = bank()
    with pytest.raises(ValueError, match="configuration"):
        create_conditioned_reference(rows, config=replace(config, mode="film", hidden_size=9))


def test_output_budget_rejects_before_model_forward_allocation(monkeypatch):
    config, rows = bank()
    text = " ".join(f"word{index}" for index in range(200))
    bundle = create_conditioned_reference(
        tuple(replace(row, public_observation=text) for row in rows),
        config=config,
        authenticate=lambda _: True,
    )
    ids = torch.ones((32, 512), dtype=torch.long)

    def forbidden(*args, **kwargs):
        raise AssertionError("model allocation preceded the output budget guard")

    monkeypatch.setattr(bundle.model.embedding, "forward", forbidden)
    with pytest.raises(ValueError, match="output budget"):
        bundle.model(ids)


@pytest.mark.parametrize("mode", ["film", "learned_tokens"])
def test_hidden_budget_rejects_before_embedding_including_prefix(monkeypatch, mode):
    config, rows = bank(mode)
    config = replace(config, hidden_size=128, max_tokens=4096)
    rows = tuple(replace(row, configuration=config) for row in rows)
    bundle = create_conditioned_reference(rows, config=config, authenticate=lambda _: True)
    prefix = bundle.model.adapter.prefix_length
    tokens = 4096 if not prefix else 2048 - prefix + 1
    batch = 32 if not prefix else 8
    ids = torch.ones((batch, tokens), dtype=torch.long)
    # A smaller valid batch still passes through the actual embedding and GRU.
    assert bundle.model(ids[:1, :8]).logits.shape[:2] == (1, 8)

    def forbidden(*args, **kwargs):
        raise AssertionError("embedding allocation preceded the hidden budget guard")

    monkeypatch.setattr(bundle.model.embedding, "forward", forbidden)
    with pytest.raises(ValueError, match="hidden.*budget"):
        bundle.model(ids)


@pytest.mark.parametrize("prompt_length", [2047, 2048])
def test_generation_preflights_final_scoring_budget(monkeypatch, prompt_length):
    config, rows = bank()
    config = replace(config, max_tokens=4096)
    rows = tuple(replace(row, configuration=config) for row in rows)
    prompt = (1,) + (0,) * (prompt_length - 1)
    model = ConditionedCausalGRU(config, rows, 1024, "test:" + "a" * 64, (prompt,))
    inputs = torch.tensor([prompt])
    if prompt_length == 2047:
        generated = model.generate(inputs, max_new_tokens=1)
        assert model(generated).logits.numel() == 2_097_152
    else:

        def forbidden(*args, **kwargs):
            raise AssertionError("sampling preceded the final scoring budget guard")

        monkeypatch.setattr(torch, "multinomial", forbidden)
        with pytest.raises(ValueError, match="output.*budget"):
            model.generate(inputs, max_new_tokens=1)


@pytest.mark.parametrize("mode", CONDITIONING_MODES)
def test_native_engine_updates_and_resumes_each_conditioning_mechanism(tmp_path, mode):
    config, rows = bank(mode)
    first = reference(mode)
    run = _config(tmp_path, "ppo")
    run = replace(
        run,
        policy=replace(run.policy, model_name=first.model_identifier),
    )
    created, initial, references = [], [], []

    def backend(value):
        bundle = create_conditioned_reference(rows, config=config, authenticate=lambda _: True)
        result = TorchPolicyBackend(
            policy_model=bundle.model,
            tokenizer=bundle.tokenizer,
            device="cpu",
            learning_rate=value.algorithm.learning_rate,
            max_new_tokens=1,
            model_identifier=value.policy.model_name,
        )
        created.append(result)
        initial.append(_module_checksum(result.policy_model))
        references.append(_module_checksum(result.reference_model))
        return result

    class Dataset:
        def materialize(self, mode):
            yield RolloutRequest(
                case_id="constructed-token-task",
                prompt=first.prompts[0],
                seed=43,
                sampling_parameters={"do_sample": True},
            )

    class Reward:
        def score(self, request):
            return 1.0

    def engine():
        # Authored scalar competence fixture, independent of supplied state labels.
        return RLTrainingEngine(
            run,
            backend_factory=backend,
            dataset_factory=lambda _: Dataset(),
            reward_factory=lambda _: Reward(),
        )

    result = engine().train(max_steps=1)
    assert result.global_step == 1 and result.policy_parameters_updated
    assert _module_checksum(created[0].policy_model) != initial[0]
    assert _module_checksum(created[0].reference_model) == references[0]
    expected = _module_checksum(created[0].policy_model)
    resumed = engine().resume(result.checkpoint.path, max_steps=0)
    assert resumed.global_step == 1
    assert _module_checksum(created[1].policy_model) == expected
    assert _module_checksum(created[1].reference_model) == references[0]
