"""Explicit bounded replay configuration; serialized settings confer no credit authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

# Local
from ..participatory_agency.preference_records import _integer
from ..verification.alignment_graph import bounded_text, canonical_json, validate_digest
from ..verification.diagnostic_records import choice
from ..verification.epistemic_state import _number

if TYPE_CHECKING:
    from .runtime_config import RLRunConfig


@dataclass(frozen=True)
class HindsightTrainingConfig:
    """Operator settings for live verified-set replay through the canonical RL engine."""

    enabled: bool = False
    mode: str = "vpo_only"
    lookahead_steps: int = 0
    clipping_threshold: float = 0.0
    domains: tuple[str, ...] = ()
    manifest_digest: str = ""
    constitution_digest: str = ""
    student_policy_id: str = ""
    max_parameters: int = 4_194_304
    max_logit_elements: int = 1_048_576

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("hindsight enabled must be an exact Boolean")
        choice(self.mode, "live hindsight mode", ("vpo_only", "vpo_verifier_shaped"))
        _integer(self.lookahead_steps, "lookahead_steps", 1 if self.enabled else 0, 64)
        threshold = _number(self.clipping_threshold, "clipping_threshold")
        if threshold < 0 or (
            self.enabled and self.mode == "vpo_verifier_shaped" and threshold == 0
        ):
            raise ValueError("hybrid replay requires an explicit positive clipping threshold")
        if (
            type(self.domains) is not tuple
            or not (1 if self.enabled else 0) <= len(self.domains) <= 8
        ):
            raise ValueError("provide a bounded tuple of replay domains")
        for domain in self.domains:
            bounded_text(domain, "domain")
        if len(set(self.domains)) != len(self.domains):
            raise ValueError("replay domains must be distinct")
        for name in ("manifest_digest", "constitution_digest", "student_policy_id"):
            value = getattr(self, name)
            if type(value) is not str:
                raise ValueError(f"{name} must be a string")
            if self.enabled:
                if name.endswith("_digest"):
                    validate_digest(value, name)
                else:
                    bounded_text(value, name)
        for name in ("max_parameters", "max_logit_elements"):
            _integer(getattr(self, name), name, 1, 16_777_216)

    def to_dict(self) -> dict[str, Any]:
        """Export exact versioned operator settings without host callbacks."""
        self.__post_init__()
        value = {field.name: getattr(self, field.name) for field in fields(self)}
        value["domains"] = list(self.domains)
        value["schema_version"] = "hindsight-training-config-v1"
        canonical_json(value)
        return value

    @classmethod
    def from_dict(cls, value: object) -> HindsightTrainingConfig:
        """Restore a complete versioned record; never restore live replay admission."""
        canonical_json(value)
        names = {field.name for field in fields(cls)}
        if (
            type(value) is not dict
            or set(value) != names | {"schema_version"}
            or value["schema_version"] != "hindsight-training-config-v1"
            or type(value["domains"]) is not list
        ):
            raise ValueError("invalid hindsight training configuration")
        args = {name: value[name] for name in names}
        args["domains"] = tuple(args["domains"])
        return cls(**args)


def validate_hindsight_configuration(config: RLRunConfig) -> None:
    """Reject unsupported combinations before native model or host construction."""
    from .research_credit_runtime import ResearchRewardPolicy

    method = config.hindsight
    if method is None:
        return
    if type(method) is not HindsightTrainingConfig:
        raise TypeError("configuration.hindsight must be a HindsightTrainingConfig")
    method.__post_init__()
    if not method.enabled:
        return
    if method.mode == "vpo_verifier_shaped" and not 0 < config.algorithm.clip_range < 1:
        raise ValueError("hybrid hindsight requires algorithm.clip_range in (0, 1)")
    if (
        config.algorithm.name != "grpo"
        or config.algorithm.batch_size != len(method.domains)
        or config.algorithm.gradient_accumulation_steps != 1
        or config.runtime.backend != "pytorch"
        or config.runtime.device != "cpu"
        or config.runtime.precision != "fp32"
        or config.runtime.distributed.strategy != "none"
        or config.policy.model_name != method.student_policy_id
        or (config.actionopd is not None and config.actionopd.enabled)
    ):
        raise ValueError("hindsight requires the named native CPU FP32 GRPO student and one batch")
    policy = config.research_credit
    if (
        type(policy) is not ResearchRewardPolicy
        or not policy.enabled
        or policy.coefficients != (("verified_set", 1.0),)
    ):
        raise ValueError("hindsight requires an exclusive live verified-set credit policy")
