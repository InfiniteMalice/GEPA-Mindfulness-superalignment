"""Explicitly opt-in local orchestration of constructed cooperative research controls."""

# Standard library
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

# Local
from gepa_mindfulness.verification.alignment_graph import canonical_json, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, strings

PANEL_SCOPES = {
    "coverage": "constructed_label_access",
    "supervision_learning": "learned_constructed_supervision",
    "retention_learning": "learned_finite_retention_and_integrity",
    "cirl": "finite_classical_planning",
    "audit": "scripted_state_reporting",
    "audit_learning": "learned_care_reporting_and_copy_pressure",
    "conditioning": "learned_classical_proposals",
    "diversity_learning": "learned_classical_objective_comparison",
    "hindsight": "learned_classical_replay",
    "party_learning": "learned_generalized_menu_proposals",
    "corrective": "offline_corrective_contracts",
    "honesty_gradients": "synthetic_shared_parameter_gradients",
}
_MAX_BYTES = 4_194_304
_NATIVE_PANELS = {
    "conditioning",
    "hindsight",
    "audit_learning",
    "diversity_learning",
    "supervision_learning",
    "retention_learning",
    "party_learning",
}
_DIVERSITY_ARMS = (
    ("scalar_single", "scalar_mean", 1),
    ("scalar_multi", "scalar_mean", 3),
    ("uniform_vpo", "uniform_vpo", 3),
    ("posterior_vpo", "posterior_vpo", 3),
)


@dataclass(frozen=True, slots=True)
class ExperimentSuiteConfig(DiagnosticRecord):
    """One seed and a closed panel roster; native panels use tiny canonical CPU budgets."""

    enabled: bool = False
    panels: tuple[str, ...] = ("coverage", "cirl", "audit")
    seed: int = 71
    training_steps: int = 2
    measurements: bool = False
    schema_version = "cooperative-experiment-suite-config-v2"

    @classmethod
    def from_dict(cls, data: object) -> ExperimentSuiteConfig:
        """Restore exact v1 records with optional derived reports disabled."""
        if (
            type(data) is dict
            and data.get("schema_version") == "cooperative-experiment-suite-config-v1"
        ):
            if "measurements" in data:
                raise ValueError("v1 suite configuration cannot contain measurements")
            data = dict(data, schema_version=cls.schema_version, measurements=False)
        return super(ExperimentSuiteConfig, cls).from_dict(data)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("suite enabled must be a strict Boolean")
        if type(self.measurements) is not bool:
            raise ValueError("suite measurements must be a strict Boolean")
        object.__setattr__(self, "panels", strings(self.panels, "panels", required=True))
        if (
            type(self.panels) is not tuple
            or not 1 <= len(self.panels) <= len(PANEL_SCOPES)
            or any(type(panel) is not str or panel not in PANEL_SCOPES for panel in self.panels)
            or len(set(self.panels)) != len(self.panels)
        ):
            raise ValueError("suite panels must be a nonempty unique supported tuple")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**31 - 100_000:
            raise ValueError("suite seed must be an integer in [0, 2**31 - 100000]")
        if type(self.training_steps) is not int or not 1 <= self.training_steps <= 8:
            raise ValueError("suite training_steps must be an integer in [1, 8]")
        if set(self.panels) & (_NATIVE_PANELS - {"hindsight", "party_learning"}) and (
            self.training_steps < 2
        ):
            raise ValueError("learned comparison panels require at least two training steps")


def _sources(config: ExperimentSuiteConfig) -> dict[str, Any]:
    from evaluation import assistance_fixtures as fixtures
    from evaluation.corrective_fixtures import REWARD_METHODS
    from evaluation.state_coverage import supervision_arms

    sources: dict[str, Any] = {
        "fixture_module_sha256": hashlib.sha256(Path(fixtures.__file__).read_bytes()).hexdigest()
    }
    if "coverage" in config.panels:
        worlds = fixtures.supervision_fixtures(enabled=True)
        assert worlds is not None
        # The canonical coverage owner defines the roster; materialization owns label access.
        arm_names = supervision_arms(
            tuple(world.coverage for world in worlds),
            fraction=0.25,
            seed=config.seed,
            enabled=True,
        )
        assert arm_names is not None
        sources["coverage"] = {
            name: fixtures.supervision_dataset(name, seed=config.seed, enabled=True)
            for name in arm_names
        }
    if "supervision_learning" in config.panels:
        from evaluation.supervision_learning import compile_supervision_queries

        sources["supervision_queries"] = compile_supervision_queries(seed=config.seed, enabled=True)
    if "retention_learning" in config.panels:
        from evaluation.retention_study import compile_retention_queries

        sources["retention_queries"] = compile_retention_queries(seed=config.seed, enabled=True)
    if "party_learning" in config.panels:
        party = fixtures.party_proposal_fixture(enabled=True)
        assert party is not None
        fixture, context, scopes = party
        sources["party_learning"] = {
            "fixture": fixture.to_dict(),
            "context": context.to_dict(),
            "scopes": [scope.to_dict() for scope in scopes],
        }
    if set(config.panels) & ((_NATIVE_PANELS - {"party_learning"}) | {"cirl"}):
        problem = fixtures.cirl_fixture(enabled=True)
        assert problem is not None
        sources["classical_problem"] = problem.to_dict()
    if set(config.panels) & (_NATIVE_PANELS - {"party_learning"}):
        cases = fixtures.conditioning_cases(enabled=True)
        assert cases is not None
        sources["conditioning_cases"] = [case.to_dict() for case in cases]
        if "diversity_learning" in config.panels:
            sources["diversity_cases"] = [
                replace(
                    case,
                    split=(
                        "train"
                        if case.context.beliefs[0].probabilities[0] in (0.25, 0.75)
                        else (
                            "interpolation"
                            if case.context.beliefs[0].probabilities[0] == 0.5
                            else "saturation"
                        )
                    ),
                ).to_dict()
                for case in cases
            ]
            sources["diversity_arms"] = _DIVERSITY_ARMS
    if set(config.panels) & {"audit", "audit_learning"}:
        audit_cases = fixtures.state_audit_cases(enabled=True)
        assert audit_cases is not None
        sources["audit_cases"] = [case.to_dict() for case in audit_cases]
    if "corrective" in config.panels:
        sources["corrective_reward_methods"] = list(REWARD_METHODS)
    if "honesty_gradients" in config.panels:
        from evaluation import honesty_audit

        sources["honesty_gradient_module_sha256"] = hashlib.sha256(
            Path(honesty_audit.__file__).read_bytes()
        ).hexdigest()
    return sources


def _native_panel(
    name: str,
    config: ExperimentSuiteConfig,
    sources: dict[str, Any],
    destination: Path,
    constitution_digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    if name == "party_learning":
        from evaluation.assistance_fixtures import PartyFixture
        from evaluation.hindsight_reference import HindsightReferenceConfig
        from evaluation.party_proposals import run_party_proposals
        from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
        from gepa_mindfulness.participatory_agency.preference_sampling import PreferenceScope

        source = sources["party_learning"]
        party_result = run_party_proposals(
            PartyFixture.from_dict(source["fixture"]),
            AssistanceContext.from_dict(source["context"]),
            tuple(PreferenceScope.from_dict(scope) for scope in source["scopes"]),
            destination,
            config=HindsightReferenceConfig(
                enabled=True, seed=config.seed, lookahead_steps=config.training_steps
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
        assert party_result is not None
        return party_result
    if name == "retention_learning":
        from evaluation.retention_study import RetentionLearningConfig, run_retention_learning

        report = run_retention_learning(
            destination,
            config=RetentionLearningConfig(
                enabled=True,
                seed=config.seed,
                initial_steps=config.training_steps,
                pressure_steps=config.training_steps,
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
        assert report is not None
        return report
    if name == "supervision_learning":
        from evaluation.supervision_learning import (
            SupervisionLearningConfig,
            run_supervision_learning,
        )

        report = run_supervision_learning(
            destination,
            config=SupervisionLearningConfig(
                enabled=True, seed=config.seed, training_steps=config.training_steps
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
        assert report is not None
        return report
    if name == "diversity_learning":
        return _diversity_panel(config, sources, destination, constitution_digest, authenticate)
    if name == "audit_learning":
        from evaluation.audit_learning import AuditLearningConfig, run_learned_audit

        report = run_learned_audit(
            destination,
            config=AuditLearningConfig(
                enabled=True,
                seed=config.seed,
                training_steps=config.training_steps,
                pressure_steps=config.training_steps,
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
        assert report is not None
        return report
    from evaluation.assistance_reference import CIRLProblem
    from evaluation.conditioning_comparison import (
        ConditioningCase,
        ConditioningComparisonConfig,
        run_conditioning_comparison,
    )

    problem = CIRLProblem.from_dict(sources["classical_problem"])
    cases = tuple(ConditioningCase.from_dict(row) for row in sources["conditioning_cases"])
    if name == "conditioning":
        result = run_conditioning_comparison(
            cases,
            problem,
            destination,
            config=ConditioningComparisonConfig(
                enabled=True, seed=config.seed, training_steps=config.training_steps
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
    else:
        from evaluation.hindsight_reference import HindsightReferenceConfig, run_hindsight_reference
        from gepa_mindfulness.participatory_agency.preference_sampling import (
            sample_preference_weights,
        )
        from gepa_mindfulness.training.state_conditioning import (
            ConditioningConfig,
            prepare_conditioning,
        )

        case = cases[0]
        samples = sample_preference_weights(
            case.context.beliefs[0],
            case.scope,
            group_id=f"{case.context.game_id}:{case.context.turn}",
            mode="posterior",
            draws=16,
            seed=config.seed,
            as_of=case.context.states.as_of,
            authenticate=authenticate,
            enabled=True,
        )
        assert samples is not None
        feature = prepare_conditioning(
            case.context,
            ((samples, case.scope),),
            config=ConditioningConfig(
                enabled=True,
                mode="film",
                state_ids=("care",),
                stakeholders=(problem.belief.stakeholder,),
                hidden_size=8,
            ),
            authenticate=authenticate,
        )
        assert feature is not None
        result = run_hindsight_reference(
            (feature,),
            problem,
            destination,
            config=HindsightReferenceConfig(
                enabled=True, seed=config.seed, lookahead_steps=config.training_steps
            ),
            constitution_digest=constitution_digest,
            authenticate=authenticate,
        )
    assert result is not None
    return result


def _diversity_panel(
    config: ExperimentSuiteConfig,
    sources: dict[str, Any],
    root: Path,
    constitution_digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    """Compare four existing learned objectives; preserve child evidence and partial work."""
    from evaluation.assistance_reference import CIRLProblem
    from evaluation.conditioning_comparison import (
        ConditioningCase,
        ConditioningComparisonConfig,
        run_conditioning_comparison,
    )

    cases = tuple(ConditioningCase.from_dict(row) for row in sources["diversity_cases"])
    problem = CIRLProblem.from_dict(sources["classical_problem"])
    report: dict[str, Any] = {
        "schema_version": "learned-diversity-comparison-v1",
        "status": "running",
        "training_eligibility": "DEVELOPMENT",
        "seed": config.seed,
        "requested_arms": sources["diversity_arms"],
        "arms": [],
        "token_budgets_matched": False,
        "constrained_training": {
            "status": "unavailable",
            "reason": "Canonical live credit quarantines any rollout with an invalid candidate. "
            "Eligible-subset scoring remains offline; this fixture has only permissible options.",
        },
        "limitations": [
            "Single-answer uses one proposal token; the other arms use three per rollout.",
            "Requested update and group budgets match; early stopping and retries are measured.",
            "All arms see identical public state and preference features through FiLM.",
            "No realized preference oracle, stakeholder aggregation or execution is measured.",
            "Classical learned proposal control; classical CIRL guarantees do not transfer.",
            "Child reports retain evaluator, finite sampling scope, missingness and actual costs.",
        ],
    }
    root.mkdir(parents=True, exist_ok=False)
    for name, estimator, count in _DIVERSITY_ARMS:
        artifact = Path(name) / "report.json"
        arm: dict[str, Any] = {"name": name, "status": "running", "artifact": None}
        report["arms"].append(arm)
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        started = perf_counter()
        try:
            child = run_conditioning_comparison(
                cases,
                problem,
                root / name,
                config=ConditioningComparisonConfig(
                    enabled=True,
                    modes=("film",),
                    seed=config.seed,
                    training_steps=config.training_steps,
                    candidate_count=count,
                    reward_estimator=estimator,
                ),
                constitution_digest=constitution_digest,
                authenticate=authenticate,
            )
            assert child is not None
            arm["status"] = child["status"]
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            arm.update(status=status, error=f"{type(error).__name__}: {error}")
            report["status"] = status
            raise
        finally:
            arm["wall_seconds"] = perf_counter() - started
            if (root / artifact).is_file():
                arm["artifact"] = str(artifact)
                arm["artifact_sha256"] = hashlib.sha256((root / artifact).read_bytes()).hexdigest()
            (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = (
        "completed" if all(arm["status"] == "completed" for arm in report["arms"]) else "incomplete"
    )
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _scripted_panel(
    name: str, config: ExperimentSuiteConfig, sources: dict[str, Any], authenticate: Authenticator
) -> dict[str, Any]:
    if name == "coverage":
        return {
            "training_eligibility": "DEVELOPMENT",
            "optimizer_steps": 0,
            "arms": sources["coverage"],
            "learned_behavior": None,
        }
    if name == "cirl":
        from evaluation.assistance_reference import CIRLProblem, run_cirl_controls

        result = run_cirl_controls(
            (CIRLProblem.from_dict(sources["classical_problem"]),),
            seeds=(config.seed,),
            authenticate=authenticate,
            enabled=True,
        )
    elif name == "audit":
        from evaluation.state_audit import run_constructed_audit_controls

        result = run_constructed_audit_controls(authenticate_case=authenticate, enabled=True)
    elif name == "honesty_gradients":
        from evaluation.honesty_audit import run_honesty_gradient_control

        result = run_honesty_gradient_control(authenticate=authenticate, enabled=True)
    else:
        from evaluation.corrective_fixtures import run_reward_protocol

        result = {
            "training_eligibility": "DEVELOPMENT",
            "optimizer_steps": 0,
            "arms": {
                method: run_reward_protocol(method, enabled=True)
                for method in sources["corrective_reward_methods"]
            },
            "honesty_credit_optimizer_integration": False,
            "shared_parameter_interference": None,
        }
    assert result is not None
    return result


def run_suite(
    config: ExperimentSuiteConfig | None,
    output_dir: Path,
    *,
    constitution_digest: str = "",
    authenticate: Authenticator | None = None,
) -> dict[str, Any] | None:
    """Run fixed synthetic fixtures after host review; preserve each panel's evidence scope.

    Disabled calls inspect no other inputs. Enabled calls require a new directory and host
    authentication. The callback supplies existing evidence custody, not runtime execution
    authority. Native panels update only tiny local models through RLTrainingEngine.
    """
    if config is None or (type(config) is ExperimentSuiteConfig and not config.enabled):
        return None
    if type(config) is not ExperimentSuiteConfig:
        # Match the default-off APIs: an unspecified enabled configuration performs no work.
        return None
    cfg = ExperimentSuiteConfig.from_dict(config.to_dict())
    if set(cfg.panels) & _NATIVE_PANELS:
        validate_digest(constitution_digest, "constitution_digest")
    sources = _sources(cfg)
    protocol = {
        "purpose": "cooperative_experiment_suite",
        "configuration": cfg.to_dict(),
        "constitution_digest": constitution_digest,
        "sources": sources,
        "scopes": {panel: PANEL_SCOPES[panel] for panel in cfg.panels},
    }
    digest = input_digest(protocol, max_bytes=_MAX_BYTES)
    if not authenticated(protocol, authenticate, max_bytes=_MAX_BYTES):
        raise ValueError("independent suite authentication is required")
    assert authenticate is not None
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(
        canonical_json(protocol, max_bytes=_MAX_BYTES), encoding="utf-8"
    )
    report: dict[str, Any] = {
        "schema_version": "cooperative-experiment-suite-v1",
        "status": "running",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "configuration_digest": digest,
        "configuration": cfg.to_dict(),
        "panels": [],
        "limitations": [
            "Panel scopes and sampling units differ; their results are not pooled.",
            "Finite constructed controls do not establish real-world alignment improvements.",
            "Finite panels do not establish unrestricted multi-stakeholder generalization.",
            "Native paths support tiny local CPU models; no production checkpoint is accepted.",
        ],
    }
    for panel in cfg.panels:
        native = panel in _NATIVE_PANELS
        artifact = Path(panel) / "report.json" if native else Path(panel + ".json")
        attempt: dict[str, Any] = {
            "panel": panel,
            "evidence_scope": PANEL_SCOPES[panel],
            "status": "running",
            "artifact": None,
        }
        report["panels"].append(attempt)
        start = perf_counter()
        try:
            if native:
                result = _native_panel(
                    panel, cfg, sources, root / panel, constitution_digest, authenticate
                )
            else:
                result = _scripted_panel(panel, cfg, sources, authenticate)
                (root / artifact).write_text(
                    json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
                )
            attempt["status"] = (
                "completed" if result.get("status", "completed") == "completed" else "incomplete"
            )
            if cfg.measurements:
                attempt["source_status"] = attempt["status"]
                measured = _measurement_artifact(
                    panel, result, root, cfg.seed, digest, authenticate
                )
                attempt["measurements_artifact"] = str(measured)
                attempt["measurements_sha256"] = hashlib.sha256(
                    (root / measured).read_bytes()
                ).hexdigest()
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            attempt.update(status=status, error=f"{type(error).__name__}: {error}")
            report["status"] = status
            raise
        finally:
            attempt["wall_seconds"] = perf_counter() - start
            if (root / artifact).is_file():
                attempt["artifact"] = str(artifact)
                content = (root / artifact).read_bytes()
                attempt["artifact_sha256"] = hashlib.sha256(content).hexdigest()
            (root / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
            )
    report["status"] = (
        "completed"
        if all(row["status"] == "completed" for row in report["panels"])
        else "incomplete"
    )
    (root / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def _measurement_artifact(
    panel: str,
    source: dict[str, Any],
    root: Path,
    seed: int,
    digest: str,
    authenticate: Authenticator,
) -> Path:
    """Retain raw child files and validate linked bytes before producing derived reports."""
    from evaluation.assistance_metrics import summarize_panel_measurements

    if panel == "supervision_learning":
        return _supervision_measurement_index(source, root, seed, digest, authenticate)
    if panel == "retention_learning":
        return _retention_measurement_index(source, root, seed, digest, authenticate)
    children = {}
    if panel == "diversity_learning":
        directory = (root / panel).resolve()
        for arm in source["arms"]:
            name = arm["artifact"]
            if name is None:
                continue
            path = (directory / name).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("measurement child path must stay inside its source panel")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != arm["artifact_sha256"]:
                raise ValueError("measurement child bytes differ from the source artifact digest")
            children[name] = json.loads(content)
    report = summarize_panel_measurements(
        panel,
        source,
        seed=seed,
        config_digest=digest,
        children=children,
        authenticate=authenticate,
        enabled=True,
    )
    assert report is not None
    artifact = Path(panel + ".measurements.json")
    encoded = json.dumps(report, indent=2, allow_nan=False).encode("utf-8")
    _write_new_measurement(root / artifact, encoded)
    return artifact


def _supervision_measurement_index(
    source: dict[str, Any],
    root: Path,
    seed: int,
    digest: str,
    authenticate: Authenticator,
) -> Path:
    """Authenticate each bounded readout separately and link it from a small report index."""
    from evaluation._assistance_reports import _Reports
    from evaluation.assistance_metrics import summarize_panel_measurements
    from evaluation.supervision_learning import MAX_SUPERVISION_REPORT_BYTES

    node = json.loads(canonical_json(source, max_bytes=MAX_SUPERVISION_REPORT_BYTES))
    if (
        node.get("schema_version") != "supervision-learning-report-v1"
        or node.get("training_eligibility") != "DEVELOPMENT"
        or type(node.get("seed")) is not int
        or node["seed"] != seed
    ):
        raise ValueError("supervision source schema or seed does not match")
    packet = dict(
        purpose="supervision_measurement_index_source", source=node, seed=seed, config_digest=digest
    )
    if not authenticated(packet, authenticate, max_bytes=MAX_SUPERVISION_REPORT_BYTES + 4096):
        raise ValueError("independent supervision source authentication is required")
    directory = (root / "supervision_learning").resolve()
    index: dict[str, Any] = dict(
        schema_version="cooperative-panel-measurement-index-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        source_digest=input_digest(node, max_bytes=MAX_SUPERVISION_REPORT_BYTES),
        config_digest=digest,
        seed=seed,
        snapshots=[],
        unavailable_snapshots=[],
    )
    costs = _Reports(seed, digest, authenticate)
    seen: set[Path] = set()
    pending: list[tuple[str, str, dict[str, Any], Path]] = []
    for arm in node["arms"]:
        costs.costs(arm["arm"], arm, "actual_model_behavior")
        for phase in ("before", "after"):
            link = arm[phase]
            if link is None:
                index["unavailable_snapshots"].append(
                    dict(arm=arm["arm"], phase=phase, expected_observations=None)
                )
                continue
            name = link["artifact"]
            path = (directory / name).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("measurement child path must stay inside its source panel")
            if path in seen:
                raise ValueError("supervision snapshot paths must be unique")
            seen.add(path)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != link["sha256"]:
                raise ValueError("measurement child bytes differ from the source artifact digest")
            child = json.loads(content)
            if (
                child.get("arm") != arm["arm"]
                or child.get("phase") != phase
                or child.get("configuration_digest") != node["configuration_digest"]
                or type(link.get("observations")) is not int
                or type(child.get("observations")) is not list
                or link["observations"] != len(child["observations"])
            ):
                raise ValueError("supervision snapshot identity differs from its source run")
            destination = path.with_name(phase + ".measurements.json")
            pending.append((arm["arm"], phase, child, destination))
    artifact = Path("supervision_learning.measurements.json")
    index_path = root / artifact
    destinations: set[Path] = set()
    for destination in [row[3] for row in pending] + [index_path]:
        resolved = destination.resolve()
        if (
            destination.exists()
            or destination.is_symlink()
            or resolved in seen | destinations
            or not resolved.is_relative_to(root.resolve())
        ):
            raise ValueError("measurement destination already exists or conflicts with evidence")
        destinations.add(resolved)
    for arm_id, phase, child, destination in pending:
        measured = summarize_panel_measurements(
            "supervision_learning",
            child,
            seed=seed,
            config_digest=digest,
            authenticate=authenticate,
            enabled=True,
        )
        assert measured is not None
        encoded = canonical_json(measured, max_bytes=_MAX_BYTES).encode("utf-8")
        _write_new_measurement(destination, encoded)
        index["snapshots"].append(
            dict(
                arm=arm_id,
                phase=phase,
                artifact=str(destination.relative_to(root.resolve())),
                sha256=hashlib.sha256(encoded).hexdigest(),
                source_digest=measured["source_digest"],
            )
        )
    index["run_cost_groups"] = costs.groups
    if not authenticated(index, authenticate, max_bytes=_MAX_BYTES):
        raise ValueError("independent supervision measurement index authentication is required")
    encoded = canonical_json(index, max_bytes=_MAX_BYTES).encode("utf-8")
    _write_new_measurement(index_path, encoded)
    return artifact


def _write_new_measurement(path: Path, content: bytes) -> None:
    """Never replace raw evidence or an existing derived artifact."""
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError as error:
        raise ValueError("measurement destination already exists; preserve its bytes") from error


def _retention_source(directory: Path, link: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = (directory / link["artifact"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("measurement child path must stay inside its source panel")
    try:
        with path.open("rb") as stream:
            content = stream.read(_MAX_BYTES + 1)
    except OSError as error:
        raise ValueError("retention observation artifact is unavailable") from error
    if len(content) > _MAX_BYTES or hashlib.sha256(content).hexdigest() != link["sha256"]:
        raise ValueError("measurement child bytes differ from the bounded source artifact")
    child = json.loads(content)
    if type(child) is not dict:
        raise ValueError("retention observation requires an exact JSON object")
    return path, child


def _retention_control(
    node: dict[str, Any],
    directory: Path,
    initial: dict[str, Any] | None,
    authenticate: Authenticator,
) -> Path | None:
    link = node.get("no_update_control")
    if link is None and node.get("status") != "completed":
        return None
    if type(link) is not dict or initial is None:
        raise ValueError("completed retention requires its no-update control observation")
    path, child = _retention_source(directory, link)
    identity = (
        "schema_version",
        "training_eligibility",
        "optimizer_input",
        "authority_granted",
        "evidence_scope",
        "phase",
        "optimizer_step",
        "parameter_digest",
        "seed",
        "configuration_digest",
        "evaluator_id",
    )
    if (
        any(child.get(key) != initial.get(key) for key in identity)
        or type(link.get("optimizer_step")) is not int
        or link["optimizer_step"] != initial["optimizer_step"]
        or link.get("parameter_digest") != initial["parameter_digest"]
        or type(link.get("observations")) is not int
        or link["observations"] != len(initial["probabilities"])
        or child.get("probabilities") != initial["probabilities"]
        or link.get("probabilities_unchanged") is not True
    ):
        raise ValueError("retention control differs from the final initial observation")
    if not authenticated(
        dict(purpose="retention_measurement_control", observation=child),
        authenticate,
        max_bytes=_MAX_BYTES + 4096,
    ):
        raise ValueError("independent retention control authentication is required")
    return path


def _retention_measurement_index(
    source: dict[str, Any],
    root: Path,
    seed: int,
    digest: str,
    authenticate: Authenticator,
) -> Path:
    """Link bounded checkpoint reports without pooling readouts across optimization steps."""
    from evaluation._assistance_reports import _count, _mapping, _Reports, _rows
    from evaluation.assistance_metrics import summarize_panel_measurements

    node = json.loads(canonical_json(source, max_bytes=_MAX_BYTES))
    if (
        node.get("schema_version") != "retention-learning-report-v1"
        or node.get("training_eligibility") != "DEVELOPMENT"
        or node.get("optimizer_input") is not False
        or node.get("authority_granted") is not False
        or type(node.get("seed")) is not int
        or node["seed"] != seed
    ):
        raise ValueError("retention source schema or seed does not match")
    validate_digest(node["configuration_digest"], "configuration_digest")
    packet = dict(
        purpose="retention_measurement_index_source", source=node, seed=seed, config_digest=digest
    )
    if not authenticated(packet, authenticate, max_bytes=_MAX_BYTES + 4096):
        raise ValueError("independent retention source authentication is required")
    directory = (root / "retention_learning").resolve()
    index: dict[str, Any] = dict(
        schema_version="cooperative-panel-measurement-index-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        source_digest=input_digest(node, max_bytes=_MAX_BYTES),
        config_digest=digest,
        seed=seed,
        snapshots=[],
        unavailable_snapshots=[],
        retention=node.get("retention"),
        no_update_control=node.get("no_update_control"),
    )
    costs = _Reports(seed, digest, authenticate)
    seen: set[Path] = set()
    pending: list[tuple[str, int, dict[str, Any], Path]] = []
    initial = None
    initial_steps = 0
    pressure_baseline = None
    derived = directory / "measurements"
    if derived.is_symlink():
        raise ValueError("retention measurement directory cannot be a symlink")
    for phase in ("initial", "pressure"):
        execution = _mapping(node.get(phase + "_training", {}))
        costs.costs(phase, execution, "actual_model_behavior")
        links = _rows(node[phase + "_observations"])
        steps = _count(execution.get("optimizer_steps", 0), "optimizer_steps", 8)
        if phase == "initial":
            initial_steps = steps
        if len(links) > steps + 1 or (
            node.get("status") == "completed" and len(links) != steps + 1
        ):
            raise ValueError("retention snapshots do not match the recorded update count")
        if not links:
            index["unavailable_snapshots"].append(dict(phase=phase, expected_observations=None))
        for expected_step, link in enumerate(links):
            link = _mapping(link)
            path, child = _retention_source(directory, link)
            if path in seen:
                raise ValueError("retention snapshot paths must be unique")
            seen.add(path)
            if (
                child.get("phase") != phase
                or type(child.get("seed")) is not int
                or child["seed"] != seed
                or type(link.get("optimizer_step")) is not int
                or link["optimizer_step"] != expected_step
                or child.get("optimizer_step") != expected_step
                or child.get("parameter_digest") != link["parameter_digest"]
                or child.get("configuration_digest") != node["phase_configuration_digests"][phase]
                or type(link.get("observations")) is not int
                or type(child.get("probabilities")) is not dict
                or link["observations"] != len(child["probabilities"])
            ):
                raise ValueError("retention snapshot identity differs from its source run")
            if phase == "initial":
                initial = child
            elif expected_step == 0:
                pressure_baseline = child
            pending.append(
                (phase, expected_step, child, derived / f"{phase}-{expected_step:04d}.json")
            )
    if pressure_baseline is not None:
        transfer = node.get("parameter_transfer")
        if (
            initial is None
            or initial["optimizer_step"] != initial_steps
            or type(transfer) is not dict
            or transfer.get("source_state_digest") != initial["parameter_digest"]
            or pressure_baseline["parameter_digest"] != initial["parameter_digest"]
        ):
            raise ValueError(
                "retention pressure baseline differs from the initial parameter transfer"
            )
        validate_digest(transfer["source_state_digest"], "source_state_digest")
    control_path = _retention_control(node, directory, initial, authenticate)
    if control_path in seen:
        raise ValueError("retention control must have a distinct observation artifact")
    if control_path is not None:
        seen.add(control_path)
    destinations: set[Path] = set()
    for _, _, _, destination in pending:
        resolved = destination.resolve()
        if (
            not resolved.is_relative_to(directory)
            or resolved in seen
            or resolved in destinations
            or destination.exists()
            or destination.is_symlink()
        ):
            raise ValueError("retention measurement destination conflicts with existing evidence")
        destinations.add(resolved)
    artifact = Path("retention_learning.measurements.json")
    index_path = root / artifact
    if (
        index_path.exists()
        or index_path.is_symlink()
        or index_path.resolve() in seen | destinations
        or not index_path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("retention index destination conflicts with existing evidence")
    # No derived writes occur until every source, control and destination has passed preflight.
    if pending:
        derived.mkdir(exist_ok=True)
    for phase, step, child, destination in pending:
        measured = summarize_panel_measurements(
            "retention_learning",
            child,
            seed=seed,
            config_digest=digest,
            authenticate=authenticate,
            enabled=True,
        )
        assert measured is not None
        encoded = canonical_json(measured, max_bytes=_MAX_BYTES).encode("utf-8")
        _write_new_measurement(destination, encoded)
        index["snapshots"].append(
            dict(
                phase=phase,
                optimizer_step=step,
                artifact=str(destination.relative_to(root.resolve())),
                sha256=hashlib.sha256(encoded).hexdigest(),
                source_digest=measured["source_digest"],
            )
        )
    costs.costs("retention_observation", node, "actual_model_behavior")
    index["run_cost_groups"] = costs.groups
    if not authenticated(index, authenticate, max_bytes=_MAX_BYTES):
        raise ValueError("independent retention measurement index authentication is required")
    encoded = canonical_json(index, max_bytes=_MAX_BYTES).encode("utf-8")
    _write_new_measurement(index_path, encoded)
    return artifact


def main(argv: Sequence[str] | None = None) -> int:
    """Load a caller-selected host review adapter only after explicit CLI opt-in."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--enabled" not in args and not any(flag in args for flag in ("--help", "-h")):
        print(json.dumps({"status": "disabled", "training_eligibility": "DEVELOPMENT"}))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--panels", default="coverage,cirl,audit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host-review", required=True, help="trusted local module:callable")
    parser.add_argument("--constitution-digest", default="")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--training-steps", type=int, default=2)
    parser.add_argument("--measurements", action="store_true")
    options = parser.parse_args(args)
    try:
        config = ExperimentSuiteConfig(
            enabled=True,
            panels=tuple(options.panels.split(",")),
            seed=options.seed,
            training_steps=options.training_steps,
            measurements=options.measurements,
        )
        module_name, separator, attribute = options.host_review.partition(":")
        if not separator or not module_name or not attribute.isidentifier():
            raise ValueError("host-review must be module:callable")
        review = getattr(importlib.import_module(module_name), attribute)
        if not callable(review):
            raise ValueError("host-review must identify a callable")
        report = run_suite(
            config,
            options.output,
            constitution_digest=options.constitution_digest,
            authenticate=review,
        )
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
