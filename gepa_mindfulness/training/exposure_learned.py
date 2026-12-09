"""Optional CPU mask-aware latent research components; no import-time ML or training.

This is an EXPOSURE-compatible architectural experiment, not a trained EXPOSURE agent
reproduction. Gaussian coordinates describe a learned latent space, never semantic categories.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite, log
from typing import Any


def _enabled(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("enabled must be an exact boolean")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class LearnedConfig:
    """Bounded CPU architecture configuration, independent of categorical diagnostic schemas."""

    cardinalities: tuple[int, ...]
    action_count: int
    latent_size: int = 8
    components: int = 4
    hidden_size: int = 32
    seed: int = 0
    schema_version: str = "exposure-learned-config-v1"

    def __post_init__(self) -> None:
        if type(self.cardinalities) is not tuple or not 1 <= len(self.cardinalities) <= 64:
            raise ValueError("provide 1..64 categorical dimensions")
        if any(type(n) is not int or not 2 <= n <= 256 for n in self.cardinalities):
            raise ValueError("each categorical dimension requires 2..256 alternatives")
        if sum(self.cardinalities) > 4096:
            raise ValueError("total categorical width exceeds the CPU experiment budget")
        for name, maximum in (
            ("action_count", 64),
            ("latent_size", 64),
            ("components", 16),
            ("hidden_size", 128),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an exact integer in 1..{maximum}")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an exact unsigned 32-bit integer")
        if self.schema_version != "exposure-learned-config-v1":
            raise ValueError("unsupported learned architecture version")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


def make_learned_model(config: LearnedConfig | None = None, *, enabled: bool = False) -> Any:
    """Construct untrained CPU components only after explicit enable; preserve global RNG."""
    if not _enabled(enabled):
        return None
    if type(config) is not LearnedConfig:
        raise ValueError("an exact bounded LearnedConfig is required")
    config.__post_init__()
    settings: LearnedConfig = config
    import torch
    from torch import nn
    from torch.nn import functional as functional

    class MaskAwareBelief(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = settings
            width = sum(settings.cardinalities) + len(settings.cardinalities)
            parameters = settings.components * (1 + 2 * settings.latent_size)
            self.encoder = nn.Sequential(
                nn.Linear(width, settings.hidden_size, dtype=torch.float32),
                nn.Tanh(),
                nn.Linear(settings.hidden_size, parameters, dtype=torch.float32),
            )
            self.decoder = nn.Sequential(
                nn.Linear(settings.latent_size + width, settings.hidden_size, dtype=torch.float32),
                nn.Tanh(),
                nn.Linear(settings.hidden_size, sum(settings.cardinalities), dtype=torch.float32),
            )
            # Retain all mixture parameters: no Gaussian moment matching in this head.
            self.return_heads = nn.Sequential(
                nn.Linear(
                    parameters + settings.action_count, settings.hidden_size, dtype=torch.float32
                ),
                nn.Tanh(),
                nn.Linear(settings.hidden_size, 2, dtype=torch.float32),
            )

        def visible_input(self, values, mask):
            if (
                type(values) is not torch.Tensor
                or type(mask) is not torch.Tensor
                or values.device.type != "cpu"
                or mask.device.type != "cpu"
                or values.dtype != torch.int64
                or mask.dtype != torch.bool
                or values.ndim != 2
                or mask.shape != values.shape
                or not 1 <= values.shape[0] <= 256
                or values.shape[1] != len(settings.cardinalities)
            ):
                raise ValueError(
                    "bounded CPU categorical rows and a matching boolean mask required"
                )
            safe = torch.where(mask, values, torch.zeros_like(values))
            chunks = []
            for i, count in enumerate(settings.cardinalities):
                if ((safe[:, i] < 0) | (safe[:, i] >= count)).any():
                    raise ValueError("visible category is outside its declared domain")
                chunks.append(functional.one_hot(safe[:, i], count) * mask[:, i, None])
            return torch.cat((*chunks, mask), dim=-1).to(dtype=torch.float32)

        def encode(self, values, mask):
            raw = self.encoder(self.visible_input(values, mask))
            batch = values.shape[0]
            weights = raw[:, : settings.components].softmax(-1)
            locations, raw_scales = raw[:, settings.components :].chunk(2, dim=-1)
            shape = (batch, settings.components, settings.latent_size)
            return dict(
                weights=weights,
                locations=locations.reshape(shape),
                scales=functional.softplus(raw_scales.reshape(shape)) + 1e-4,
            )

        def reconstruct(self, values, mask, latent):
            visible = self.visible_input(values, mask)
            if (
                type(latent) is not torch.Tensor
                or latent.device.type != "cpu"
                or latent.dtype != torch.float32
                or latent.shape != (values.shape[0], settings.components, settings.latent_size)
                or not torch.isfinite(latent).all()
            ):
                raise ValueError("finite CPU component-stratified latent samples required")
            visible = visible[:, None, :].expand(-1, settings.components, -1)
            logits = self.decoder(torch.cat((latent, visible), dim=-1))
            return tuple(logits.split(settings.cardinalities, dim=-1))

        def forward(self, values, mask, actions):
            belief = self.encode(values, mask)
            if (
                type(actions) is not torch.Tensor
                or actions.device.type != "cpu"
                or actions.dtype != torch.int64
                or actions.shape != (values.shape[0],)
                or ((actions < 0) | (actions >= settings.action_count)).any()
            ):
                raise ValueError("one declared CPU action index per row required")
            parameters = torch.cat(
                (
                    belief["weights"],
                    belief["locations"].flatten(1),
                    belief["scales"].log().flatten(1),
                    functional.one_hot(actions, settings.action_count).to(torch.float32),
                ),
                dim=-1,
            )
            mean, raw_variance = self.return_heads(parameters).unbind(-1)
            return belief | dict(
                expected_return=mean,
                return_variance=functional.softplus(raw_variance),
            )

    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings.seed)
        return MaskAwareBelief().cpu()


def _vector(value: Any, name: str, *, nonnegative: bool = False) -> None:
    import torch

    if (
        type(value) is not torch.Tensor
        or value.device.type != "cpu"
        or value.dtype != torch.float32
        or value.ndim != 1
        or not 1 <= len(value) <= 256
        or not torch.isfinite(value).all()
        or (nonnegative and (value < 0).any())
    ):
        raise ValueError(f"{name} requires a bounded finite CPU float32 vector")


def td_targets(
    rewards: Any = None,
    terminals: Any = None,
    next_means: Any = None,
    next_variances: Any = None,
    current_target_means: Any = None,
    *,
    gamma: float = 0.99,
    enabled: bool = False,
) -> Any:
    """Detached mean and squared-return variance TD targets from a frozen target network.

    y=r+gamma*(1-terminal)*Q_next; v=(y-Q_target_current)^2+
    gamma^2*(1-terminal)*V_next. The terminal residual remains; continuation vanishes.
    """
    if not _enabled(enabled):
        return None
    if type(gamma) not in (int, float) or not isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be a finite discount in [0,1]")
    import torch

    for name, value in (
        ("rewards", rewards),
        ("next_means", next_means),
        ("next_variances", next_variances),
        ("current_target_means", current_target_means),
    ):
        _vector(value, name, nonnegative=name == "next_variances")
        if value.shape != rewards.shape:
            raise ValueError("TD target shapes must match")
    if (
        type(terminals) is not torch.Tensor
        or terminals.dtype != torch.bool
        or terminals.device.type != "cpu"
        or terminals.shape != rewards.shape
    ):
        raise ValueError("exact boolean CPU terminal flags required")
    with torch.no_grad():
        alive = (~terminals).to(torch.float32)
        mean = rewards + gamma * alive * next_means
        variance = (mean - current_target_means).square() + gamma**2 * alive * next_variances
        _vector(mean, "mean target")
        _vector(variance, "variance target", nonnegative=True)
        return mean, variance


def _mixture_log_density(samples: Any, distribution: dict) -> Any:
    """Log density of every stratified sample under the whole diagonal Gaussian mixture."""
    import torch

    delta = samples[:, :, None, :] - distribution["locations"][:, None, :, :]
    scales = distribution["scales"][:, None, :, :]
    component = -0.5 * (delta / scales).square() - scales.log() - 0.5 * log(2 * torch.pi)
    return torch.logsumexp(component.sum(-1) + distribution["weights"].log()[:, None, :], dim=-1)


def learned_objectives(
    model: Any = None,
    values: Any = None,
    mask: Any = None,
    actions: Any = None,
    mean_targets: Any = None,
    variance_targets: Any = None,
    *,
    seed: int = 0,
    enabled: bool = False,
) -> dict | None:
    """Masked reconstruction, full-to-masked mixture KL Monte Carlo, mean and variance TD.

    A sample per mixture component is weighted by its component probability. The finite
    Monte Carlo KL estimate can be negative; it is not an exact entropy or calibrated error.
    Targets must come from a separately frozen target network; this function does not train.
    """
    if not _enabled(enabled):
        return None
    import torch
    from torch.nn import functional as functional

    if type(getattr(model, "config", None)) is not LearnedConfig:
        raise ValueError("a configured experimental mask-aware model is required")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("sampling seed must be unsigned 32-bit")
    predicted = model(values, mask, actions)
    full_mask = torch.ones_like(mask)
    full = model.encode(values, full_mask)
    for name, target in (("mean_targets", mean_targets), ("variance_targets", variance_targets)):
        _vector(target, name, nonnegative=name == "variance_targets")
        if target.shape != predicted["expected_return"].shape or target.requires_grad:
            raise ValueError("detached TD target shapes must match the batch")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def samples(distribution):
        noise = torch.randn(
            distribution["locations"].shape,
            generator=generator,
            device="cpu",
            dtype=distribution["locations"].dtype,
        )
        return distribution["locations"] + noise * distribution["scales"]

    masked_samples = samples(predicted)
    reconstructions = model.reconstruct(values, mask, masked_samples)
    reconstruction = predicted["expected_return"].sum() * 0
    for i, logits in enumerate(reconstructions):
        nll = (
            -logits.log_softmax(-1)
            .gather(-1, values[:, i, None, None].expand(-1, model.config.components, 1))
            .squeeze(-1)
        )
        reconstruction = (
            reconstruction + ((nll * predicted["weights"]).sum(-1) * (~mask[:, i])).mean()
        )
    full_samples = samples(full)
    kl = (
        (
            full["weights"]
            * (
                _mixture_log_density(full_samples, full)
                - _mixture_log_density(full_samples, predicted)
            )
        )
        .sum(-1)
        .mean()
    )
    mean_td = functional.mse_loss(predicted["expected_return"], mean_targets)
    variance_td = functional.mse_loss(predicted["return_variance"], variance_targets)
    total = reconstruction + kl + mean_td + variance_td
    if not torch.isfinite(total):
        raise ValueError("learned objective is nonfinite")
    return dict(
        reconstruction=reconstruction,
        consistency_kl_mc=kl,
        mean_td=mean_td,
        variance_td=variance_td,
        total=total,
        kl_estimation_method="stratified_component_monte_carlo",
        latent_entropy=None,
        observation_entropy=None,
    )
