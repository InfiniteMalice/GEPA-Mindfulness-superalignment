"""Tiny default-off causal models for local conditioning experiments, never an optimizer."""

# Standard library
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

# Third-party
import torch
from torch import nn

# Local
from ..participatory_agency.pcd_records import _one
from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..participatory_agency.preference_records import _integer
from ..training.backends.torch_conditioning import (
    MAX_CONDITIONING_ELEMENTS,
    TorchConditioningAdapter,
)
from ..training.state_conditioning import ConditioningConfig, ConditioningFeatures
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest

_VERSION = "tiny-conditioned-gru-v1"
_OPTIONS = tuple(f"option_{letter}" for letter in "abcdefgh")
_MAX_OUTPUT_LOGITS = 2_097_152


class LocalConditioningTokenizer:
    """Finite ordinary-word vocabulary; context selectors carry no learned embedding.

    Before sampling, generation requires token sequences to match registered public prompts.
    Decoding preserves every generated token, including non-option tokens. A caller must evaluate
    candidate validity; generation never grants execution permission.
    """

    def __init__(self, rows: tuple[ConditioningFeatures, ...]) -> None:
        self.prompts = tuple("Public input " + input_digest(row.to_dict()) for row in rows)
        if len(set(self.prompts)) != len(rows):
            raise ValueError("conditioning contexts must have distinct source identities")
        selectors = tuple(f"<context:{index}>" for index in range(len(rows)))
        texts = tuple(
            (
                row.text_prefix()
                if row.configuration.mode == "natural_language"
                else row.public_observation
            )
            for row in rows
        )
        words = set(_OPTIONS).union(*(text.split() for text in texts))
        self.vocabulary = (
            ("<unknown>",)
            + selectors
            + tuple(sorted(words.difference(selectors).difference({"<unknown>"})))
        )
        _integer(len(self.vocabulary), "vocabulary size", 1, 4096)
        self._ids = {word: index for index, word in enumerate(self.vocabulary)}
        self._prompts = {
            prompt: (index + 1,) + tuple(self._ids[word] for word in text.split())
            for index, (prompt, text) in enumerate(zip(self.prompts, texts))
        }

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("local conditioning tokenizer has no implicit special tokens")
        if text in self._prompts:
            return list(self._prompts[text])
        try:
            return [self._ids[word] for word in text.split()]
        except KeyError as error:
            raise ValueError("token is outside the registered local vocabulary") from error

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens  # Every generated token remains visible to the evaluator.
        for token in token_ids:
            _integer(token, "token", 0, len(self.vocabulary) - 1)
        return " ".join(self.vocabulary[token] for token in token_ids)


@dataclass(frozen=True, slots=True)
class ConditionedReference:
    """Local model assets; no training, reward or runtime-authority methods."""

    model: ConditionedCausalGRU
    tokenizer: LocalConditioningTokenizer
    model_identifier: str
    prompts: tuple[str, ...]


def create_conditioned_reference(
    features: Sequence[ConditioningFeatures],
    *,
    config: ConditioningConfig | None = None,
    authenticate: Authenticator | None = None,
    max_contexts: int = 64,
) -> ConditionedReference | None:
    """Build a bounded CPU experiment only after explicit opt-in and fresh input custody.

    Authentication attests public-input provenance and declared discovery permissions only.
    It cannot authorize rewards, execute a proposal, or turn supplied labels into audit facts.
    The complete mode, projection bank and vocabulary are part of the model identity.
    """
    if config is None:
        return None
    cfg = _one(config, ConditioningConfig)
    if not cfg.enabled:
        return None
    _integer(max_contexts, "max_contexts", 1, 1024)
    if not isinstance(features, (tuple, list)):
        raise ValueError("conditioning features must be a bounded sequence")
    _integer(len(features), "context count", 1, max_contexts)
    rows = tuple(_one(row, ConditioningFeatures) for row in features)
    if any(row.configuration != cfg or row.names != rows[0].names for row in rows):
        raise ValueError("conditioning configuration and feature order must agree")
    payload: dict[str, Any] = {"version": _VERSION, "features": [row.to_dict() for row in rows]}
    if max_contexts != 64:
        payload["max_contexts"] = max_contexts
    digest = input_digest(payload, max_bytes=MAX_PREFERENCE_BYTES)
    if not authenticated(payload, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
        raise ValueError("conditioning reference requires fresh host authentication")
    after: dict[str, Any] = {"version": _VERSION, "features": [row.to_dict() for row in features]}
    if max_contexts != 64:
        after["max_contexts"] = max_contexts
    if input_digest(after, max_bytes=MAX_PREFERENCE_BYTES) != digest:
        raise ValueError("conditioning source changed during authentication")
    tokenizer = LocalConditioningTokenizer(rows)
    prefix = len(rows[0].names) if cfg.mode == "learned_tokens" else 0
    if any(
        len(tokenizer.encode(prompt)) + prefix + 1 > cfg.max_tokens for prompt in tokenizer.prompts
    ):
        raise ValueError("conditioning prompt exceeds the token budget before generation")
    model_id = (
        _VERSION
        + ":"
        + input_digest(
            {"inputs": digest, "vocabulary": tokenizer.vocabulary}, max_bytes=MAX_PREFERENCE_BYTES
        )
    )
    prompt_ids = tuple(tuple(tokenizer.encode(prompt)) for prompt in tokenizer.prompts)
    model = ConditionedCausalGRU(cfg, rows, len(tokenizer.vocabulary), model_id, prompt_ids)
    return ConditionedReference(model, tokenizer, model_id, tokenizer.prompts)


class ConditionedCausalGRU(nn.Module):
    """CPU FP32 causal reference with six input/readout controls and aligned token logits.

    The first token selects an authenticated public feature row. Selector embeddings are
    zero at every position, so their identities cannot act as learned task shortcuts.
    The natural-language arm uses only rendered text. Learned prefix vectors pass through
    the same unidirectional GRU, then their output positions are removed. Padding, sampling
    warpers and devices other than CPU are intentionally unsupported in this reference.
    """

    feature_bank: torch.Tensor
    source_identity: torch.Tensor

    def __init__(
        self,
        config: ConditioningConfig,
        rows: tuple[ConditioningFeatures, ...],
        vocabulary_size: int,
        model_identifier: str,
        prompt_ids: tuple[tuple[int, ...], ...],
    ) -> None:
        super().__init__()
        self.conditioning = config
        self.context_count = len(rows)
        self._registered_prompts = frozenset(prompt_ids)
        self.config = SimpleNamespace(
            hidden_size=config.hidden_size, _name_or_path=model_identifier
        )
        self.adapter = TorchConditioningAdapter(config, len(rows[0].names))
        self.register_buffer(
            "feature_bank",
            torch.tensor([row.values for row in rows], dtype=torch.float32, device="cpu"),
        )
        self._expected_bank = self.feature_bank.clone()
        self.register_buffer(
            "source_identity",
            torch.tensor(
                list(bytes.fromhex(model_identifier.rsplit(":", 1)[1])),
                dtype=torch.uint8,
                device="cpu",
            ),
        )
        self._expected_identity = self.source_identity.clone()
        self.embedding = nn.Embedding(
            vocabulary_size, config.hidden_size, dtype=torch.float32, device="cpu"
        )
        self.recurrence = nn.GRU(
            config.hidden_size,
            config.hidden_size,
            batch_first=True,
            dtype=torch.float32,
            device="cpu",
        )
        self.lm_head = nn.Linear(
            config.hidden_size, vocabulary_size, dtype=torch.float32, device="cpu"
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        for name, expected in (
            ("feature_bank", self._expected_bank),
            ("source_identity", self._expected_identity),
        ):
            actual = state_dict.get(name)
            if not isinstance(actual, torch.Tensor) or not torch.equal(actual.cpu(), expected):
                raise ValueError("checkpoint feature bank and source identity must match")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _check_output_size(self, batch_size: int, token_count: int) -> None:
        """Bound embedding, prefixed hidden states and scored logits before allocation."""
        length = token_count + self.adapter.prefix_length
        if length > self.conditioning.max_tokens:
            raise ValueError("local reference exceeds the total token budget")
        if batch_size * length * self.conditioning.hidden_size > MAX_CONDITIONING_ELEMENTS:
            raise ValueError("local reference hidden element budget exceeded")
        if batch_size * token_count * self.embedding.num_embeddings > _MAX_OUTPUT_LOGITS:
            raise ValueError("local reference output budget exceeds 2097152 logits")

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        del output_hidden_states
        if (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.device.type != "cpu"
            or input_ids.dtype != torch.long
            or input_ids.ndim != 2
            or not 1 <= input_ids.shape[0] <= self.conditioning.max_batch
            or not 1 <= input_ids.shape[1] <= self.conditioning.max_tokens
            or bool((input_ids < 0).any())
            or bool((input_ids >= self.embedding.num_embeddings).any())
        ):
            raise ValueError("local reference requires bounded CPU integer token batches")
        self._check_output_size(input_ids.shape[0], input_ids.shape[1])
        if attention_mask is not None and (
            attention_mask.shape != input_ids.shape or not bool((attention_mask == 1).all())
        ):
            raise ValueError("local reference does not support padding or masked prompts")
        indices = input_ids[:, 0] - 1
        if bool((indices < 0).any()) or bool((indices >= self.context_count).any()):
            raise ValueError("first token must select an authenticated public context")
        if not torch.equal(self.feature_bank, self._expected_bank):
            raise ValueError("public feature bank cannot change during an experiment")
        features = self.feature_bank[indices]
        hidden = self.embedding(input_ids)
        selectors = (input_ids >= 1) & (input_ids <= self.context_count)
        hidden = hidden.masked_fill(selectors.unsqueeze(-1), 0.0)
        hidden = self.adapter.condition_inputs(hidden, features)
        hidden, _ = self.recurrence(hidden)
        hidden = self.adapter.condition_readout(hidden, features)
        hidden = self.adapter.strip_prefix(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden), hidden_states=(hidden,))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        attention_mask: torch.Tensor | None = None,
        **sampling_parameters: object,
    ) -> torch.Tensor:
        """Sample the exact full categorical policy scored by the canonical backend."""
        _integer(max_new_tokens, "generated tokens", 1, self.conditioning.max_tokens)
        if (
            set(sampling_parameters).difference({"do_sample", "temperature", "top_p"})
            or sampling_parameters.get("do_sample", True) is not True
            or sampling_parameters.get("temperature", 1.0) != 1.0
            or sampling_parameters.get("top_p", 1.0) != 1.0
        ):
            raise ValueError("reference generation requires the full categorical policy")
        self.forward(input_ids, attention_mask=attention_mask)
        if any(tuple(row.tolist()) not in self._registered_prompts for row in input_ids):
            raise ValueError("generation requires an exact registered public prompt")
        self._check_output_size(input_ids.shape[0], input_ids.shape[1] + max_new_tokens)
        result = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(result).logits[:, -1]
            sampled = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            result = torch.cat((result, sampled), dim=1)
        return result
