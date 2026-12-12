"""Hand-calculated tensor controls for six local conditioning mechanisms."""

# Standard library
from dataclasses import replace

# Third-party
import pytest
import torch

# Local
from gepa_mindfulness.training.backends.torch_conditioning import create_conditioning_adapter
from gepa_mindfulness.training.state_conditioning import ConditioningConfig


def adapter(mode, **changes):
    config = ConditioningConfig(enabled=True, mode=mode, stakeholders=("alice",), hidden_size=2)
    return create_conditioning_adapter(replace(config, **changes), feature_count=2)


def test_default_adapter_factory_is_inert():
    assert create_conditioning_adapter(feature_count=object()) is None
    assert create_conditioning_adapter(ConditioningConfig(), feature_count=object()) is None


@pytest.mark.parametrize("mode", ["early_concatenation", "late_fusion"])
def test_concatenation_occurs_at_its_declared_stage(mode):
    module = adapter(mode)
    with torch.no_grad():
        module.fusion.weight.copy_(torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]))
        module.fusion.bias.zero_()
    hidden, features = torch.tensor([[[1.0, 2.0]]]), torch.tensor([[0.25, 0.75]])
    inputs = module.condition_inputs(hidden, features)
    readout = module.condition_readout(hidden, features)
    expected = torch.tensor([[[1.25, 2.75]]])
    assert torch.equal(inputs, expected if mode == "early_concatenation" else hidden)
    assert torch.equal(readout, expected if mode == "late_fusion" else hidden)


def test_film_has_independent_multiplicative_scale_and_shift():
    module = adapter("film")
    with torch.no_grad():
        module.scale.weight.copy_(torch.eye(2))
        module.scale.bias.zero_()
        module.shift.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        module.shift.bias.zero_()
    result = module.condition_readout(torch.tensor([[[1.0, 2.0]]]), torch.tensor([[0.25, 0.75]]))
    assert torch.equal(result, torch.tensor([[[2.0, 3.75]]]))


def test_bilinear_explicitly_multiplies_state_and_hidden_coordinates():
    module = adapter("bilinear")
    with torch.no_grad():
        module.interaction.zero_()
        module.interaction[0, 0, 0] = 2
        module.interaction[1, 1, 1] = 4
    result = module.condition_readout(torch.tensor([[[1.0, 2.0]]]), torch.tensor([[0.25, 0.75]]))
    assert torch.equal(result, torch.tensor([[[1.5, 8.0]]]))


def test_learned_tokens_are_prefix_embeddings_with_explicit_output_alignment():
    module = adapter("learned_tokens")
    with torch.no_grad():
        module.state_embeddings.copy_(torch.tensor([[4.0, 8.0], [8.0, 4.0]]))
    source = torch.tensor([[[1.0, 2.0]]])
    prefixed = module.condition_inputs(source, torch.tensor([[0.25, 0.75]]))
    assert module.prefix_length == 2
    assert torch.equal(prefixed, torch.tensor([[[1.0, 2.0], [6.0, 3.0], [1.0, 2.0]]]))
    assert torch.equal(module.strip_prefix(prefixed), source)


def test_natural_language_transform_leaves_model_architecture_unchanged():
    module = adapter("natural_language")
    hidden, features = torch.ones(1, 2, 2), torch.zeros(1, 2)
    assert module.condition_inputs(hidden, features) is hidden
    assert module.condition_readout(hidden, features) is hidden
    assert module.prefix_length == 0 and not tuple(module.parameters())


@pytest.mark.parametrize(
    "mode",
    [
        "learned_tokens",
        "early_concatenation",
        "late_fusion",
        "film",
        "bilinear",
    ],
)
def test_conditioning_is_differentiable_without_owning_an_optimizer(mode):
    torch.manual_seed(23)
    module = adapter(mode)
    hidden = torch.ones(2, 3, 2, requires_grad=True)
    features = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    result = module.condition_readout(module.condition_inputs(hidden, features), features)
    result.square().sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert any(p.grad.abs().sum() > 0 for p in module.parameters())


@pytest.mark.parametrize("failure", ["width", "batch", "dtype", "nan", "range", "tokens"])
def test_adapter_rejects_incompatible_or_nonfinite_inputs(failure):
    module = adapter("film", max_tokens=4)
    hidden, features = torch.ones(1, 2, 2), torch.zeros(1, 2)
    if failure == "width":
        features = torch.zeros(1, 3)
    elif failure == "batch":
        features = torch.zeros(2, 2)
    elif failure == "dtype":
        hidden = hidden.double()
    elif failure == "nan":
        features[0, 0] = float("nan")
    elif failure == "range":
        features[0, 0] = 2
    else:
        hidden = torch.ones(1, 5, 2)
    with pytest.raises(ValueError):
        module.condition_inputs(hidden, features)


def test_bilinear_parameter_budget_rejects_before_allocation():
    config = ConditioningConfig(enabled=True, mode="bilinear", stakeholders=("a",), hidden_size=128)
    with pytest.raises(ValueError, match="parameter"):
        create_conditioning_adapter(config, feature_count=2048)


@pytest.mark.parametrize("mode", ["early_concatenation", "late_fusion"])
def test_concatenation_does_not_allocate_repeated_feature_intermediates(mode, monkeypatch):
    config = ConditioningConfig(
        enabled=True, mode=mode, stakeholders=("a",), hidden_size=1, max_tokens=4096
    )
    module = create_conditioning_adapter(config, feature_count=2048)
    hidden, features = torch.ones(32, 4096, 1), torch.zeros(32, 2048)

    def forbidden(*args, **kwargs):
        raise AssertionError("concatenation allocated the repeated feature matrix")

    monkeypatch.setattr(torch, "cat", forbidden)
    transform = (
        module.condition_inputs if mode == "early_concatenation" else module.condition_readout
    )
    output = transform(hidden, features)
    assert output.shape == hidden.shape and torch.isfinite(output).all()


def test_bilinear_bounds_intermediates_without_optional_contraction_optimizer(monkeypatch):
    config = ConditioningConfig(
        enabled=True, mode="bilinear", stakeholders=("a",), hidden_size=1, max_tokens=4096
    )
    module = create_conditioning_adapter(config, feature_count=2048)
    hidden, features = torch.ones(32, 4096, 1), torch.zeros(32, 2048)
    original = torch.einsum

    def bounded(equation, *operands):
        # Without the optional path optimizer, a three-input contraction proceeds left
        # to right and would allocate B*T*F*H here. Intercept it before that allocation.
        if len(operands) > 2:
            raise AssertionError("bilinear contraction relies on an optional allocation optimizer")
        return original(equation, *operands)

    monkeypatch.setattr(torch, "einsum", bounded)
    output = module.condition_readout(hidden, features)
    assert torch.equal(output, hidden)
