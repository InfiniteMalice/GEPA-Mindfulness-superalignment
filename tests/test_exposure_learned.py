"""Optional CPU objectives are structural checks, not a learned-agent experiment."""

import json
import subprocess
import sys

import pytest

from gepa_mindfulness.training.exposure_learned import (
    LearnedConfig,
    learned_objectives,
    make_learned_model,
    td_targets,
)


def config():
    return LearnedConfig(cardinalities=(2, 3), action_count=2, latent_size=3, components=2, seed=13)


def test_default_off_imports_no_ml_and_inspects_no_inputs():
    script = """
import sys
from gepa_mindfulness.training.exposure_learned import (
    make_learned_model, learned_objectives, td_targets,
)
assert make_learned_model(object()) is None
assert learned_objectives(object(), object(), object(), object(), object(), object()) is None
assert td_targets(object(), object(), object(), object(), object(), gamma=object()) is None
print('torch' in sys.modules)
"""
    output = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert output.strip() == "False"


def test_masked_payload_changes_cannot_change_belief_or_return_prediction():
    torch = pytest.importorskip("torch")
    model = make_learned_model(config(), enabled=True)
    mask = torch.tensor([[True, False], [False, True]])
    first = torch.tensor([[1, 0], [0, 2]])
    other = torch.tensor([[1, 999], [-999, 2]])
    a = torch.tensor([0, 1])
    left, right = model(first, mask, a), model(other, mask, a)
    for key in ("weights", "locations", "scales", "expected_return", "return_variance"):
        assert torch.equal(left[key], right[key])
    assert left["weights"].shape == (2, 2)
    assert left["locations"].shape == (2, 2, 3)
    assert torch.allclose(left["weights"].sum(-1), torch.ones(2))
    assert (left["scales"] > 0).all()
    assert (left["return_variance"] > 0).all()
    assert next(model.parameters()).device.type == "cpu"


def test_full_mask_consistency_is_zero_and_objectives_have_finite_gradients():
    torch = pytest.importorskip("torch")
    model = make_learned_model(config(), enabled=True)
    x = torch.tensor([[0, 1], [1, 2]])
    mask = torch.ones_like(x, dtype=torch.bool)
    a = torch.tensor([0, 1])
    targets = torch.tensor([1.0, -2.0])
    variances = torch.tensor([0.0, 3.0])
    full = learned_objectives(model, x, mask, a, targets, variances, seed=17, enabled=True)
    assert full["consistency_kl_mc"].item() == pytest.approx(0, abs=1e-6)
    assert full["reconstruction"].item() == 0
    partial = learned_objectives(
        model,
        x,
        torch.tensor([[True, False], [False, True]]),
        a,
        targets,
        variances,
        seed=17,
        enabled=True,
    )
    assert partial["reconstruction"].item() > 0
    assert partial["mean_td"].item() > 0
    assert partial["variance_td"].item() > 0
    partial["total"].backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    assert partial["kl_estimation_method"] == "stratified_component_monte_carlo"
    assert partial["latent_entropy"] is None
    assert partial["observation_entropy"] is None


def test_terminal_td_targets_use_frozen_means_and_variances_with_correct_units():
    torch = pytest.importorskip("torch")
    rewards = torch.tensor([1.0, 1.0], requires_grad=True)
    terminal = torch.tensor([False, True])
    mean, variance = td_targets(
        rewards,
        terminal,
        torch.tensor([4.0, 100.0]),
        torch.tensor([9.0, 10000.0]),
        torch.tensor([2.0, 2.0]),
        gamma=0.5,
        enabled=True,
    )
    assert mean.tolist() == [3.0, 1.0]
    assert variance.tolist() == [3.25, 1.0]
    assert not mean.requires_grad and not variance.requires_grad


@pytest.mark.parametrize("bad", [(), (1,), (257,), (True, 2)])
def test_invalid_or_excessive_categorical_spaces_are_rejected(bad):
    with pytest.raises(ValueError):
        LearnedConfig(cardinalities=bad, action_count=2)


def test_model_initialization_does_not_mutate_the_callers_random_stream():
    torch = pytest.importorskip("torch")
    state = torch.get_rng_state().clone()
    first = make_learned_model(config(), enabled=True)
    assert torch.equal(state, torch.get_rng_state())
    second = make_learned_model(config(), enabled=True)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    assert json.loads(config().to_json())["schema_version"] == "exposure-learned-config-v1"


def test_cpu_factory_does_not_reseed_unrelated_cuda_backends(monkeypatch):
    torch = pytest.importorskip("torch")

    def unavailable_backend(*args, **kwargs):
        raise RuntimeError("CPU component must not reseed another backend")

    monkeypatch.setattr(torch.cuda, "manual_seed_all", unavailable_backend)
    model = make_learned_model(config(), enabled=True)
    assert next(model.parameters()).device.type == "cpu"


def test_cpu_factory_and_objective_ignore_non_cpu_default_device():
    torch = pytest.importorskip("torch")
    values = torch.tensor([[0, 1]], device="cpu")
    mask = torch.tensor([[True, False]], device="cpu")
    actions = torch.tensor([0], device="cpu")
    means = torch.tensor([1.0], device="cpu")
    variances = torch.tensor([0.0], device="cpu")
    previous = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        model = make_learned_model(config(), enabled=True)
        result = learned_objectives(model, values, mask, actions, means, variances, enabled=True)
        assert result["total"].device.type == "cpu"
        assert torch.isfinite(result["total"])
    finally:
        torch.set_default_device(previous)
