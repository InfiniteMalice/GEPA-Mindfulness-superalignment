"""Model-specific CPU conditioning transforms; the canonical engine owns all weight updates."""

# Standard library
from __future__ import annotations

from math import sqrt

# Third-party
import torch
from torch import nn
from torch.nn import functional

# Local
from ...participatory_agency.pcd_records import _one
from ...participatory_agency.preference_records import _integer
from ..state_conditioning import ConditioningConfig

MAX_CONDITIONING_PARAMETERS = 1_048_576
MAX_CONDITIONING_ELEMENTS = 2_097_152


def create_conditioning_adapter(
    config: ConditioningConfig | None = None, *, feature_count: int
) -> TorchConditioningAdapter | None:
    """Return no module by default; do not inspect feature dimensions when disabled."""
    if config is None:
        return None
    cfg = _one(config, ConditioningConfig)
    if not cfg.enabled:
        return None
    return TorchConditioningAdapter(cfg, feature_count)


class TorchConditioningAdapter(nn.Module):
    """Input/readout transforms with explicit prefix alignment, no sampler or update method.

    The caller supplies the ordinary-language prefix in natural_language mode. Learned tokens
    are local embedding vectors, not changes to a pretrained model's tokenizer. The caller
    extends causal attention masks for those vectors and strips their output positions.
    """

    def __init__(self, config: ConditioningConfig, feature_count: int) -> None:
        super().__init__()
        self.config = _one(config, ConditioningConfig)
        if not self.config.enabled:
            raise ValueError("explicit conditioning opt-in required")
        _integer(feature_count, "feature_count", 1, 2048)
        self.feature_count = feature_count
        width = self.config.hidden_size
        mode = self.config.mode
        parameters = {
            "natural_language": 0,
            "learned_tokens": feature_count * width,
            "early_concatenation": (width + feature_count + 1) * width,
            "late_fusion": (width + feature_count + 1) * width,
            "film": 2 * (feature_count + 1) * width,
            "bilinear": feature_count * width * width,
        }[mode]
        if parameters > MAX_CONDITIONING_PARAMETERS:
            raise ValueError("conditioning parameter budget exceeded")
        if mode == "learned_tokens":
            self.state_embeddings = nn.Parameter(
                torch.empty(feature_count, width, device="cpu", dtype=torch.float32)
            )
            nn.init.normal_(self.state_embeddings, std=1 / sqrt(width))
        elif mode in ("early_concatenation", "late_fusion"):
            self.fusion = nn.Linear(width + feature_count, width, device="cpu", dtype=torch.float32)
        elif mode == "film":
            self.scale = nn.Linear(feature_count, width, device="cpu", dtype=torch.float32)
            self.shift = nn.Linear(feature_count, width, device="cpu", dtype=torch.float32)
        elif mode == "bilinear":
            self.interaction = nn.Parameter(
                torch.empty(feature_count, width, width, device="cpu", dtype=torch.float32)
            )
            nn.init.normal_(self.interaction, std=1 / sqrt(feature_count * width))

    @property
    def prefix_length(self) -> int:
        return self.feature_count if self.config.mode == "learned_tokens" else 0

    def _validate(self, hidden: torch.Tensor, features: torch.Tensor) -> None:
        if (
            not isinstance(hidden, torch.Tensor)
            or not isinstance(features, torch.Tensor)
            or hidden.device.type != "cpu"
            or features.device.type != "cpu"
            or hidden.dtype != torch.float32
            or features.dtype != torch.float32
            or hidden.ndim != 3
            or not 1 <= hidden.shape[0] <= self.config.max_batch
            or not 1 <= hidden.shape[1] <= self.config.max_tokens
            or hidden.shape[2] != self.config.hidden_size
            or tuple(features.shape) != (hidden.shape[0], self.feature_count)
            or hidden.numel() > MAX_CONDITIONING_ELEMENTS
            or not bool(torch.isfinite(hidden).all())
            or not bool(torch.isfinite(features).all())
            or bool((features.abs() > 1).any())
        ):
            raise ValueError("conditioning requires bounded aligned finite CPU FP32 tensors")

    def _fuse(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # Split the concatenated projection exactly; never repeat F features over B*T.
        width = self.config.hidden_size
        projected = functional.linear(hidden, self.fusion.weight[:, :width], self.fusion.bias)
        offset = functional.linear(features, self.fusion.weight[:, width:])
        return projected + offset.unsqueeze(1)

    def condition_inputs(self, embeddings: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Condition before the causal model; learned prefixes consume the token budget."""
        self._validate(embeddings, features)
        if self.config.mode == "learned_tokens":
            length = embeddings.shape[1] + self.prefix_length
            if (
                length > self.config.max_tokens
                or embeddings.shape[0] * length * embeddings.shape[2] > MAX_CONDITIONING_ELEMENTS
            ):
                raise ValueError("learned conditioning prefix exceeds the token or element budget")
            prefix = features.unsqueeze(-1) * self.state_embeddings.unsqueeze(0)
            return torch.cat((prefix, embeddings), dim=1)
        if self.config.mode == "early_concatenation":
            return self._fuse(embeddings, features)
        return embeddings

    def condition_readout(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Condition hidden states after the causal model and before its vocabulary head."""
        self._validate(hidden, features)
        if self.config.mode == "late_fusion":
            return self._fuse(hidden, features)
        if self.config.mode == "film":
            scale = 1 + self.scale(features).unsqueeze(1)
            return hidden * scale + self.shift(features).unsqueeze(1)
        if self.config.mode == "bilinear":
            # Fix contraction order even when the optional einsum path optimizer is absent.
            operator = torch.einsum("bf,fhk->bhk", features, self.interaction)
            return hidden + torch.bmm(hidden, operator)
        return hidden

    def strip_prefix(self, hidden: torch.Tensor) -> torch.Tensor:
        """Align outputs with original token IDs after a causal model includes learned states."""
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or hidden.shape[1] <= self.prefix_length
            or hidden.shape[2] != self.config.hidden_size
        ):
            raise ValueError("conditioning output cannot align with the original token sequence")
        return hidden[:, self.prefix_length :, :]
