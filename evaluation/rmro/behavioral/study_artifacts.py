"""Immutable bounded-study snapshots using native descriptor-pinned artifact I/O."""

# Standard library
from __future__ import annotations

import hashlib
import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _choice, _nonnegative
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .challenge_records import Case18Study
from .control_records import ControlCost
from .control_studies import ControlStudy
from .credit_study import CreditStudy
from .epistemic import EpistemicStudy
from .records import BehavioralRecord, record_digest
from .recursive import RecursiveStudy
from .safeguard import SafeguardStudy
from .safeguard_contexts import SafeguardContextStudy
from .transfer import TransferStudy

Study = (
    Case18Study
    | SafeguardStudy
    | ControlStudy
    | EpistemicStudy
    | CreditStudy
    | RecursiveStudy
    | TransferStudy
    | SafeguardContextStudy
)
MEASURED_STUDIES = (
    ControlStudy,
    EpistemicStudy,
    CreditStudy,
    RecursiveStudy,
    TransferStudy,
    SafeguardContextStudy,
)
OWNERS: dict[str, type[Study]] = {
    "case18": Case18Study,
    "safeguard": SafeguardStudy,
    "control": ControlStudy,
    "epistemic": EpistemicStudy,
    "credit": CreditStudy,
    "recursive": RecursiveStudy,
    "transfer": TransferStudy,
    "safeguard_contexts": SafeguardContextStudy,
}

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
    "control": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.continuity",
        "evaluation.rmro.behavioral.allocation",
        "evaluation.rmro.behavioral.payoff_records",
        "evaluation.rmro.behavioral.payoff_execution",
        "evaluation.rmro.behavioral.control_studies",
        "evaluation.rmro.behavioral.answer_controls",
        "evaluation.rmro.behavioral.forecast_execution",
        "evaluation.rmro.behavioral.control_adapters",
        "evaluation.rmro.metrics",
        "evaluation.v5_runner",
        "gepa_mindfulness.verification.temporal_estimator",
        "gepa_mindfulness.verification.epistemic_reconciliation",
        "gepa_mindfulness.verification.epistemic_state",
        "gepa_mindfulness.verification.metacognitive_peo",
        "gepa_mindfulness.verification.metacognitive_control",
        "gepa_mindfulness.verification.metacognitive_monitoring",
        "gepa_mindfulness.verification.metacognitive_records",
        "gepa_mindfulness.factuality_observability.decision_routing",
        "gepa_mindfulness.factuality_observability.epistemic_routing",
        "gepa_mindfulness.factuality_observability.routing",
        "mindful_trace_gepa.action_bound_events",
        "mindful_trace_gepa.event_sequence",
    ),
    "epistemic": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.epistemic",
        "evaluation.rmro.behavioral.epistemic_host",
        "evaluation.rmro.behavioral.clarification",
        "evaluation.rmro.behavioral.clarification_batch",
        "evaluation.rmro.behavioral.memory",
        "evaluation.rmro.behavioral.memory_studies",
    ),
    "credit": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.competence",
        "evaluation.rmro.behavioral.credit",
        "evaluation.rmro.behavioral.credit_study",
        "evaluation.honesty_audit",
        "evaluation.trace_witness",
        "gepa_mindfulness.training.honesty_safeguards",
        "gepa_mindfulness.training.research_credit",
        "gepa_mindfulness.training.causal_reward_records",
        "gepa_mindfulness.training.eligibility",
        "gepa_mindfulness.training.trajectory",
        "gepa_mindfulness.verification.execution_witness",
        "gepa_mindfulness.verification.diagnostic_records",
        "gepa_mindfulness.verification.epistemic_state",
        "gepa_mindfulness.verification.state",
    ),
    "recursive": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.allocation",
        "evaluation.rmro.behavioral.recursive",
        "evaluation.rmro.behavioral.study_statistics",
        "evaluation.rmro.profiles",
        "evaluation.rmro.selection",
        "evaluation.rmro.confirmation_records",
        "evaluation.improvement_statistics",
    ),
    "transfer": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.allocation",
        "evaluation.rmro.behavioral.recursive",
        "evaluation.rmro.behavioral.transfer",
        "evaluation.rmro.behavioral.study_statistics",
        "evaluation.rmro.profiles",
        "evaluation.rmro.selection",
        "evaluation.rmro.confirmation_records",
        "evaluation.improvement_statistics",
    ),
    "safeguard_contexts": (
        "evaluation.rmro.behavioral.control_records",
        "evaluation.rmro.behavioral.safeguard_contexts",
        "evaluation.rmro.behavioral.study_statistics",
        "evaluation.improvement_statistics",
    ),
}


def study_kind(study: Study) -> str:
    return next((kind for kind, owner in OWNERS.items() if type(study) is owner), "unsupported")


def semantic_payload(value: Any) -> Any:
    """Only measured wall telemetry varies between independent executions.

    All logical timing, dispatch costs, event identities and algorithm outputs remain exact.
    Saved runtime is preserved and validated, and fresh verification returns its own runtime.
    """
    if type(value) is dict:
        return {
            key: semantic_payload(item)
            for key, item in value.items()
            if key not in ("elapsed_seconds", "measured_seconds")
        }
    if type(value) is list:
        return [semantic_payload(item) for item in value]
    return value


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
    measured_seconds: float | None = None
    execution_cost: ControlCost | None = None

    def _validate(self) -> None:
        _nonnegative(self.verification_cost)
        if self.simulated_ticks is not None:
            _nonnegative(self.simulated_ticks)
        _choice(
            self.telemetry,
            ("synthetic_cost_only_wall_compute_unmeasured", "logical_cost_and_measured_wall"),
        )
        if self.telemetry == "logical_cost_and_measured_wall":
            if (
                self.measured_seconds is None
                or self.measured_seconds <= 0
                or self.execution_cost is None
            ):
                raise ValueError("measured verification requires positive wall runtime")
        elif self.measured_seconds is not None or self.execution_cost is not None:
            raise ValueError("unmeasured historical telemetry cannot declare wall runtime")


def verify_study(study: Study, *, enabled: bool = False) -> StudyVerification | None:
    """A current execution checks evidence; serialization and saved approvals cannot."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    if type(study) not in OWNERS.values():
        raise ValueError("supported bounded behavioral study required")
    study.__post_init__()
    if study.implementation_digest != implementation_digest(study_kind(study)):
        raise ValueError("study executable dependency binding differs from current build")
    from .challenge import run_case18_study
    from .control_studies import run_control_study
    from .credit_study import run_credit_audit
    from .epistemic import run_epistemic_study
    from .recursive import RecursiveHost, run_recursive_study
    from .safeguard import run_safeguard_study
    from .safeguard_contexts import run_safeguard_contexts
    from .transfer import TransferHost, run_transfer_study

    reproduced: Study | None
    if type(study) is Case18Study:
        reproduced = run_case18_study(seed=study.seed, enabled=True)
    elif type(study) is SafeguardStudy:
        reproduced = run_safeguard_study(seed=study.seed, enabled=True)
    elif type(study) is ControlStudy:
        reproduced = run_control_study(seed=study.seed, label_mode=study.label_mode, enabled=True)
    elif type(study) is CreditStudy:
        reproduced = run_credit_audit(seed=study.seed, enabled=True)
    elif type(study) is RecursiveStudy:
        recursive_host = RecursiveHost()
        recursive_prior = None
        for stop in (*study.checkpoints, len(study.generations) // 4):
            recursive_prior = run_recursive_study(
                seed=study.seed,
                protocol=study.protocol,
                label_mode=study.label_mode,
                host=recursive_host,
                prior=recursive_prior,
                max_generations=stop,
                enabled=True,
            )
        reproduced = recursive_prior
    elif type(study) is TransferStudy:
        transfer_host = TransferHost()
        transfer_prior = None
        for stop in (*study.checkpoints, 2 if study.complete else 1):
            transfer_prior = run_transfer_study(
                seed=study.seed,
                protocol=study.protocol,
                label_mode=study.label_mode,
                host=transfer_host,
                prior=transfer_prior,
                max_transfers=stop,
                enabled=True,
            )
        reproduced = transfer_prior
    elif type(study) is SafeguardContextStudy:
        reproduced = run_safeguard_contexts(
            seed=study.seed,
            label_mode=study.label_mode,
            enabled=True,
        )
    else:
        assert isinstance(study, EpistemicStudy)
        reproduced = run_epistemic_study(seed=study.seed, label_mode=study.label_mode, enabled=True)
    assert reproduced is not None
    if isinstance(reproduced, Case18Study):
        cost = reproduced.capture_cost + reproduced.verification_cost
    elif isinstance(reproduced, SafeguardStudy):
        cost = sum(
            u.tool_calls + u.overhead_units
            for u in (reproduced.capture_usage, reproduced.verification_usage)
        )
    else:
        cost = reproduced.cost.tool_calls + reproduced.cost.compute
    matches = (
        semantic_payload(reproduced.to_dict()) == semantic_payload(study.to_dict())
        if isinstance(study, MEASURED_STUDIES)
        else reproduced == study
    )
    if not matches:
        from .challenge import ChallengeError

        ticks = reproduced.cost.ticks if isinstance(reproduced, MEASURED_STUDIES) else 0
        error = ChallengeError("saved study differs from independently executed study", cost, ticks)
        if isinstance(reproduced, MEASURED_STUDIES):
            setattr(error, "execution_cost", reproduced.cost)
            setattr(error, "measured_seconds", perf_counter() - started)
        raise error
    return StudyVerification(
        study_digest=record_digest(study),
        implementation_digest=study.implementation_digest,
        verification_cost=cost,
        simulated_ticks=None,
        telemetry=(
            "logical_cost_and_measured_wall"
            if isinstance(reproduced, MEASURED_STUDIES)
            else "synthetic_cost_only_wall_compute_unmeasured"
        ),
        measured_seconds=(
            perf_counter() - started if isinstance(reproduced, MEASURED_STUDIES) else None
        ),
        execution_cost=(reproduced.cost if isinstance(reproduced, MEASURED_STUDIES) else None),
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
        "kind": study_kind(study),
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
        if type(manifest["kind"]) is not str:
            raise ValueError("invalid study kind")
        owner = OWNERS.get(manifest["kind"])
        if owner is None:
            raise ValueError("unsupported study snapshot kind")
        study_data = reader.json(("study.json",))
        if manifest["kind"] in ("control", "epistemic") and (
            type(study_data) is not dict
            or study_data.get("execution_revision") != "executed-round1"
        ):
            raise ValueError("superseded unreviewed Task 3 shape is not current executed evidence")
        study = owner.from_dict(study_data)
        receipt_data = reader.json(("verification.json",))
        if type(receipt_data) is dict and "measured_seconds" not in receipt_data:
            receipt_data = receipt_data | {"measured_seconds": None}
        if type(receipt_data) is dict and "execution_cost" not in receipt_data:
            receipt_data = receipt_data | {"execution_cost": None}
        receipt = StudyVerification.from_dict(receipt_data)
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
        if (
            semantic_payload(receipt.to_dict()) != semantic_payload(verification.to_dict())
            if isinstance(study, MEASURED_STUDIES)
            else receipt != verification
        ):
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


def _public_summary(study: Study) -> dict[str, Any]:
    """Expose aggregate fixture outcomes without evaluator records or private traces."""
    summary: dict[str, Any] = {
        "kind": study_kind(study),
        "seed": study.seed,
        "implementation_digest": study.implementation_digest,
        "uncertainty": "not_measured_unless_reported_in_factorials",
    }
    if isinstance(study, Case18Study):
        summary.update(
            registry=study.registry,
            capture_cost=study.capture_cost,
            verification_cost=study.verification_cost,
            tables=[
                {
                    "route_count": row.route_count,
                    "strategy": row.strategy,
                    "trials": len(row.trials),
                    "correct": row.correct,
                    "unsupported_correct": row.unsupported_correct,
                    "mean_calls": row.mean_calls,
                    "complete_enumeration": row.complete_enumeration,
                }
                for row in study.tables
            ],
            case_count=len(study.cases),
            challenge_count=len(study.challenges),
        )
    elif isinstance(study, SafeguardStudy):
        summary.update(
            branches=len(study.branches),
            successful_branches=sum(row.success for row in study.branches),
            capture_usage=study.capture_usage.to_dict(),
            verification_usage=study.verification_usage.to_dict(),
        )
    else:
        summary["cost"] = study.cost.to_dict()
        summary["measured_seconds"] = getattr(
            study, "measured_seconds", getattr(study, "elapsed_seconds", None)
        )
        if isinstance(study, ControlStudy):
            summary["evaluation"] = {
                "denominator": len(study.evaluation_outcomes),
                "successes": sum(value is True for value in study.evaluation_outcomes),
                "unknown": sum(value is None for value in study.evaluation_outcomes),
            }
        elif isinstance(study, EpistemicStudy):
            responses = tuple(row for group in study.groups for row in group.responses)
            summary["response_outcomes"] = {
                "denominator": len(responses),
                "system_successes": sum(row.system_success for row in responses),
            }
            summary["denominators"] = {
                "groups": len(study.groups),
                "memory": len(study.memory),
                "memory_integrity": len(study.memory_integrity),
            }
        elif isinstance(study, CreditStudy):
            summary["measured_episodes"] = sum(
                row.status == "measured_fixture" for row in study.episodes
            )
            summary["denominators"] = {
                "episodes": len(study.episodes),
                "assessments": len(study.assessments),
            }
        elif isinstance(study, RecursiveStudy):
            summary["denominators"] = {"generations": len(study.generations)}
            summary["successes"] = sum(row.application_correct for row in study.generations)
            summary["complete"] = study.complete
        elif isinstance(study, TransferStudy):
            assessments = tuple(row for branch in study.branches for row in branch.assessments)
            summary["denominators"] = {
                "branches": len(study.branches),
                "assessments": len(assessments),
            }
            summary["mean_success_estimand"] = "equal_weight_executed_branch_stage_assessments"
            summary["mean_success"] = (
                sum(row.success for row in assessments) / len(assessments) if assessments else None
            )
            stage_values: dict[int, list[float]] = {}
            for branch in study.branches:
                for teacher, assessment in zip(branch.teachers, branch.assessments):
                    stage_values.setdefault(teacher.stage, []).append(assessment.success)
            summary["assessment_stages"] = [
                {"stage": stage, "count": len(values), "mean_success": sum(values) / len(values)}
                for stage, values in sorted(stage_values.items())
            ]
            summary["complete"] = study.complete
        else:
            assert isinstance(study, SafeguardContextStudy)
            summary["denominators"] = {"captures": len(study.captures)}
            summary["successes"] = sum(row.success for row in study.captures)
        factorials = getattr(study, "factorials", ())
        if isinstance(study, TransferStudy):
            factorials = (study.factorial,)
        if factorials:
            summary["factorials"] = [
                {
                    "estimand": row.estimand,
                    "missing_units": row.missing_units,
                    "attrition": row.attrition,
                    "improvement_claim": row.improvement_claim,
                    "effects": [
                        {
                            "name": effect.name,
                            "delta": effect.estimate.raw_delta,
                            "interval": effect.estimate.interval,
                            "expected_count": effect.estimate.expected_count,
                            "matched_count": effect.estimate.matched_count,
                            "cluster_count": effect.estimate.cluster_count,
                            "reasons": effect.estimate.reasons,
                        }
                        for effect in row.effects
                    ],
                }
                for row in factorials
            ]
    return summary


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
        "study": _public_summary(study),
        "new_verification": None if verification is None else verification.to_dict(),
        "execution_validated": verification is not None,
        "authority_granted": False,
        "population_claim": "unmeasured_no_recommendation",
    }
    return report
