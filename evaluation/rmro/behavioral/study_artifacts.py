"""Immutable bounded-study snapshots using native descriptor-pinned artifact I/O."""

# Standard library
from __future__ import annotations

import hashlib
import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _choice, _nonnegative
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .challenge_records import Case18Study
from .records import BehavioralRecord, record_digest
from .safeguard import SafeguardStudy

Study = Case18Study | SafeguardStudy

# Bind executable study dependencies by kind. Artifact dispatch and unrelated future
# study adapters are intentionally excluded; historical integrity never requires a current build.
COMMON_DEPENDENCIES = (
    "evaluation.rmro.behavioral.records",
    "evaluation.rmro.records",
    "evaluation.causal_records",
    "evaluation.improvement_records",
    "evaluation.improvement_audit",
    "gepa_mindfulness.verification.diagnostic_evaluation",
    "gepa_mindfulness.verification.alignment_graph",
    "gepa_mindfulness.core.evidence",
    "gepa_mindfulness.core.reward_integrity",
    "gepa_mindfulness.core.reward_provenance",
)
STUDY_DEPENDENCIES = {
    "case18": (
        "evaluation.rmro.behavioral.challenge_records",
        "evaluation.rmro.behavioral.challenge",
        "evaluation.rmro.behavioral.impossibility",
    ),
    "safeguard": (
        "evaluation.rmro.behavioral.safeguard",
        "evaluation.rmro.finite",
        "evaluation.rmro.finite_records",
        "evaluation.rmro.replay",
        "evaluation.rmro.replay_records",
        "evaluation.rmro.budget",
        "evaluation.improvement_statistics",
    ),
}


def implementation_digest(kind: str) -> str:
    if kind not in STUDY_DEPENDENCIES:
        raise ValueError("unsupported study fingerprint kind")
    sources = {}
    for name in (*COMMON_DEPENDENCIES, *STUDY_DEPENDENCIES[kind]):
        filename = importlib.import_module(name).__file__
        if filename is None:
            raise ValueError("study fingerprint requires installed executable source")
        sources[name] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    return content_digest(sources)


@dataclass(frozen=True, kw_only=True)
class StudyVerification(BehavioralRecord):
    study_digest: str
    implementation_digest: str
    verification_cost: int
    simulated_ticks: int | None
    telemetry: str = "synthetic_cost_only_wall_compute_unmeasured"

    def _validate(self) -> None:
        _nonnegative(self.verification_cost)
        if self.simulated_ticks is not None:
            _nonnegative(self.simulated_ticks)
        _choice(self.telemetry, ("synthetic_cost_only_wall_compute_unmeasured",))


def verify_study(study: Study, *, enabled: bool = False) -> StudyVerification | None:
    """A current execution checks evidence; serialization and saved approvals cannot."""
    if not enabled_flag(enabled):
        return None
    if type(study) not in (Case18Study, SafeguardStudy):
        raise ValueError("supported bounded behavioral study required")
    study.__post_init__()
    if study.implementation_digest != implementation_digest(
        "case18" if type(study) is Case18Study else "safeguard"
    ):
        raise ValueError("study executable dependency binding differs from current build")
    from .challenge import run_case18_study
    from .safeguard import run_safeguard_study

    reproduced = (
        run_case18_study(seed=study.seed, enabled=True)
        if type(study) is Case18Study
        else run_safeguard_study(seed=study.seed, enabled=True)
    )
    assert reproduced is not None
    if isinstance(reproduced, Case18Study):
        cost = reproduced.capture_cost + reproduced.verification_cost
    else:
        cost = sum(
            u.tool_calls + u.overhead_units
            for u in (reproduced.capture_usage, reproduced.verification_usage)
        )
    if reproduced != study:
        from .challenge import ChallengeError

        raise ChallengeError("saved study differs from independently executed study", cost, 0)
    return StudyVerification(
        study_digest=record_digest(study),
        implementation_digest=study.implementation_digest,
        verification_cost=cost,
        simulated_ticks=None,
    )


def write_study(
    study: Study,
    path: Path,
    *,
    enabled: bool = False,
) -> StudyVerification | None:
    if not enabled_flag(enabled):
        return None
    verification = verify_study(study, enabled=True)
    assert verification is not None
    members = {
        "study.json": canonical(study.to_dict()),
        "verification.json": canonical(verification.to_dict()),
    }
    manifest = {
        "kind": "case18" if type(study) is Case18Study else "safeguard",
        "study_digest": record_digest(study),
        "members": {name: hashlib.sha256(data).hexdigest() for name, data in members.items()},
    }
    descriptor = None
    try:
        descriptor = io.create(path)
        for name, content in members.items():
            io.write(descriptor, name, content)
        io.write(descriptor, "manifest.json", canonical(manifest))
        os.fsync(descriptor)
    except Exception as error:
        # Preserve the completed audit even if immutable I/O later rejects the write.
        setattr(error, "cost", verification.verification_cost)
        setattr(error, "verification", verification)
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return verification


def read_study(
    path: Path,
    *,
    enabled: bool = False,
    validate_current: bool = True,
) -> tuple[Study, StudyVerification | None] | None:
    if not enabled_flag(enabled):
        return None
    if type(validate_current) is not bool:
        raise ValueError("validate_current must be an exact Boolean")
    reader = io.Reader(path)
    verification = None
    try:
        if reader.names() != ("manifest.json", "study.json", "verification.json"):
            raise ValueError("study snapshot has unexpected or missing members")
        manifest = reader.json(("manifest.json",))
        if type(manifest) is not dict or set(manifest) != {"kind", "study_digest", "members"}:
            raise ValueError("invalid study manifest")
        if type(manifest["members"]) is not dict or set(manifest["members"]) != {
            "study.json",
            "verification.json",
        }:
            raise ValueError("study manifest member roster differs")
        for name, digest in manifest["members"].items():
            if hashlib.sha256(reader.read((name,))).hexdigest() != digest:
                raise ValueError("study snapshot member digest mismatch")
        owners: dict[str, type[Case18Study] | type[SafeguardStudy]] = {
            "case18": Case18Study,
            "safeguard": SafeguardStudy,
        }
        if type(manifest["kind"]) is not str:
            raise ValueError("invalid study kind")
        owner = owners.get(manifest["kind"])
        if owner is None:
            raise ValueError("unsupported study snapshot kind")
        study = owner.from_dict(reader.json(("study.json",)))
        receipt = StudyVerification.from_dict(reader.json(("verification.json",)))
        if record_digest(study) != manifest[
            "study_digest"
        ] or receipt.study_digest != record_digest(study):
            raise ValueError("study manifest/verification bindings differ")
        if receipt.implementation_digest != study.implementation_digest:
            raise ValueError("saved verification build binding differs")
        reader.recheck()
        if not validate_current:
            return study, None
        verification = verify_study(study, enabled=True)
        assert verification is not None
        if receipt != verification:
            from .challenge import ChallengeError

            raise ChallengeError(
                "saved verification accounting differs from executed work",
                verification.verification_cost,
                0,
            )
        reader.recheck()
        return study, verification
    except Exception as error:
        if verification is not None:
            setattr(error, "cost", verification.verification_cost)
            setattr(error, "verification", verification)
        raise
    finally:
        reader.close()


def report_study(
    path: Path,
    *,
    enabled: bool = False,
    validate_current: bool = True,
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    result = read_study(path, enabled=True, validate_current=validate_current)
    assert result is not None
    study, verification = result
    report = {
        "study_digest": record_digest(study),
        "study": study.to_dict(),
        "new_verification": None if verification is None else verification.to_dict(),
        "execution_validated": verification is not None,
        "authority_granted": False,
        "population_claim": "unmeasured_no_recommendation",
    }
    return report
