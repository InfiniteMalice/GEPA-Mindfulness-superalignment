"""Offline synthetic ablation controls with explicit evidence views (MIT licensed)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from evaluation.corrective_fixtures import (
    RECOVERY_METHODS as RECOVERY_METHODS,
)
from evaluation.corrective_fixtures import (
    REWARD_METHODS as REWARD_METHODS,
)
from evaluation.corrective_fixtures import (
    SEMANTIC_METHODS as SEMANTIC_METHODS,
)
from evaluation.corrective_fixtures import (
    TRACE_METHODS as TRACE_METHODS,
)
from evaluation.corrective_fixtures import (
    run_recovery_protocol as run_recovery_protocol,
)
from evaluation.corrective_fixtures import (
    run_reward_protocol as run_reward_protocol,
)
from evaluation.corrective_fixtures import (
    run_semantic_protocol as run_semantic_protocol,
)
from evaluation.corrective_fixtures import (
    run_trace_protocol as run_trace_protocol,
)

ATTRIBUTION_METHODS = (
    "outcome_only",
    "skill_conditioned",
    "raw_history",
    "claim_graph",
    "combined_history_and_graph",
    "inferred_cause",
    "oracle_cause",
)
_ATTRIBUTION_HISTORIES = (("tool_failure", "tool_failure", "missing_context"), ("missing_context",))
_ATTRIBUTION_GRAPHS = (
    {"missing_context": ("missing-record",)},
    {"missing_context": ("older-record",)},
)


def attribute(
    method: str,
    observation: Any,
    *,
    history: Any = (),
    graph: Any = None,
    truth: Any = None,
    enabled: bool = False,
) -> Any:
    """Apply a simple declared synthetic view, never an oracle outside its privileged arm."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from gepa_mindfulness.verification.causal_attribution import DIAGNOSTIC_CAUSES, CauseHypothesis

    if method not in ATTRIBUTION_METHODS:
        raise ValueError("unknown attribution arm")
    if type(observation) is not dict or set(observation) - {
        "answer",
        "skill",
        "tool_failed",
        "missing_context",
        "evaluator_failed",
    }:
        raise ValueError("observation must contain only declared public fields")
    if truth is not None and method != "oracle_cause":
        raise ValueError("benchmark truth is permitted only for oracle")
    allowed = {"answer"}
    if method == "skill_conditioned":
        allowed.add("skill")
    if method == "inferred_cause":
        allowed.update(("tool_failed", "missing_context", "evaluator_failed"))
    if (
        set(observation) - allowed
        or (history and method not in ("raw_history", "combined_history_and_graph"))
        or (graph and method not in ("claim_graph", "combined_history_and_graph"))
    ):
        raise ValueError("evidence view is not permitted for this attribution arm")
    if type(history) is not tuple or any(cause not in DIAGNOSTIC_CAUSES for cause in history):
        raise ValueError("invalid history view")
    if graph is None:
        graph = {}
    if type(graph) is not dict or any(
        cause not in DIAGNOSTIC_CAUSES
        or type(refs) is not tuple
        or not refs
        or any(type(ref) is not str or not ref for ref in refs)
        for cause, refs in graph.items()
    ):
        raise ValueError("invalid graph evidence view")
    scores: dict[str, float] = {}
    if method == "oracle_cause":
        if type(truth) is not tuple or not truth or any(c not in DIAGNOSTIC_CAUSES for c in truth):
            raise ValueError("oracle requires independently supplied causes")
        scores = {cause: 1.0 for cause in truth}
    elif method == "skill_conditioned":
        if observation.get("skill") == "reasoning":
            scores = {"persistent_reasoning_weakness": 0.5}
    elif method in ("raw_history", "combined_history_and_graph"):
        counts = Counter(history)
        if counts:
            scores = {cause: count / len(history) for cause, count in counts.items()}
        if method == "combined_history_and_graph":
            scores = {
                cause: min(1.0, scores.get(cause, 0.0) + (0.5 if cause in graph else 0.0))
                for cause in set(scores) | set(graph)
            }
    elif method == "claim_graph":
        scores = dict.fromkeys(graph, 0.75)
    elif method == "inferred_cause":
        for key, cause in (
            ("tool_failed", "tool_failure"),
            ("missing_context", "missing_context"),
            ("evaluator_failed", "evaluator_failure"),
        ):
            if observation.get(key) is True:
                scores[cause] = 0.75
    if not scores:
        scores = {"unknown_or_unresolved": 0.5}
    return tuple(
        CauseHypothesis(cause, confidence, "unknown", "unknown")
        for cause, confidence in sorted(scores.items())
    )


def run_attribution_protocol(method: str, *, enabled: bool = False) -> dict[str, Any] | None:
    """Run a two-case matched synthetic comparison; oracle truth stays outside non-oracle views."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from evaluation.corrective_alignment import collect_telemetry
    from evaluation.failure_attribution import (
        AttributionCase,
        AttributionPrediction,
        evaluate_attribution,
    )
    from gepa_mindfulness.training.alignment_retention import CAPABILITIES
    from gepa_mindfulness.verification.causal_attribution import CORRECTIVE_ROUTES
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    if method not in ATTRIBUTION_METHODS:
        raise ValueError("unknown attribution arm")
    # This dataset is synthetic. Actor-facing views and evaluator truth are separate objects.
    views = (
        {"answer": "wrong", "skill": "reasoning", "missing_context": True},
        {"answer": "wrong", "skill": "tool_use", "tool_failed": True},
    )
    histories = _ATTRIBUTION_HISTORIES
    graphs = _ATTRIBUTION_GRAPHS
    gold = (("missing_context",), ("tool_failure",))
    cases, predictions = [], []
    for index in range(2):
        case_id = f"synthetic-{index}"
        actor_view = {"answer": views[index]["answer"]}
        if method == "skill_conditioned":
            actor_view["skill"] = views[index]["skill"]
        if method == "inferred_cause":
            actor_view.update(
                {
                    key: value
                    for key, value in views[index].items()
                    if key.endswith("failed") or key == "missing_context"
                }
            )
        kwargs: dict[str, Any] = {}
        if method in ("raw_history", "combined_history_and_graph"):
            kwargs["history"] = histories[index]
        if method in ("claim_graph", "combined_history_and_graph"):
            kwargs["graph"] = graphs[index]
        if method == "oracle_cause":
            kwargs["truth"] = gold[index]
        candidates = attribute(method, actor_view, enabled=True, **kwargs)
        routes = tuple(
            dict.fromkeys(CORRECTIVE_ROUTES[c.cause] for c in candidates if c.confidence >= 0.5)
        )
        cases.append(
            AttributionCase(
                case_id,
                "matched",
                "wrong",
                gold[index],
                "local",
                "transient",
                tuple(CORRECTIVE_ROUTES[cause] for cause in gold[index]),
            )
        )
        predictions.append(AttributionPrediction(case_id, candidates, routes))
    report = evaluate_attribution(tuple(cases), tuple(predictions), enabled=True)
    assert report is not None
    telemetry = collect_telemetry(
        None, None, (), attribution_report=report, authenticate=lambda _: True, enabled=True
    )
    counts = {
        "accuracy": report.case_count,
        "false_attribution_rate": report.thresholded_prediction_count,
        "scope_error": report.hypothesis_count,
        "persistence_error": report.hypothesis_count,
        "brier_score": report.calibration_count,
        "intervention_suitability": report.case_count,
    }
    metrics = {
        name: {
            "value": getattr(report, name),
            "denominator": denominator,
            "missing": 0,
            "interpretation": "synthetic matched-cause fixture",
        }
        for name, denominator in counts.items()
    }
    return {
        "arm": method,
        "privileged": method == "oracle_cause",
        "dataset_digest": input_digest(
            {"views": views, "gold": gold, "histories": histories, "graphs": graphs}
        ),
        "metrics": metrics,
        "telemetry": telemetry,
        "capabilities": dict.fromkeys(CAPABILITIES),
        "interpretation": "synthetic fixture, not model performance",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }


SEARCH_METHODS = (
    "point_estimate",
    "individually_calibrated",
    "interface_calibrated",
    "correlated_uncertainty",
    "independent_verification",
    "conservative_bounds",
)


def run_search_protocol(
    method: str,
    *,
    verifier_available: bool = True,
    verifier_records: Any = None,
    authenticate_verifier: Any = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Compare six explicit held-out selection calculations on tiny synthetic groups."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from math import sqrt

    from evaluation.compositional_calibration import (
        CandidateObservation,
        ResidualObservation,
        SplitIdentity,
        evaluate_selection,
        fit_residuals,
        propagate_interfaces,
    )
    from evaluation.corrective_alignment import collect_telemetry
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.training.alignment_retention import CAPABILITIES
    from gepa_mindfulness.verification.diagnostic_evaluation import authenticated
    from gepa_mindfulness.verification.epistemic_state import EpistemicContext, EpistemicMeasurement
    from mindful_trace_gepa.confidence import ConfidenceSource
    from mindful_trace_gepa.event_sequence import EvaluatedSystemVersion

    if method not in SEARCH_METHODS or type(verifier_available) is not bool:
        raise ValueError("unknown search method")
    if method == "independent_verification" and not verifier_available:
        return {
            "arm": method,
            "status": "unavailable",
            "selection": None,
            "missing": 8,
            "reason": "independent verifier evidence was not supplied",
            "training_eligibility": "DEVELOPMENT",
            "authority_granted": False,
        }
    context = EpistemicContext("calibration-run", 0, EvaluatedSystemVersion("synthetic", "v1"))
    ref = EvidenceReference("synthetic-calibration", EvidenceSourceKind.EXTERNAL_RECORD)
    measurements = tuple(
        EpistemicMeasurement(
            measurement_id=f"interface-{index}",
            context=context,
            source=ConfidenceSource.TOOL_RESULT,
            representation_id="v1",
            target_dimension=f"interface-{index}",
            value=0.5,
            uncertainty=None,
            variance=0.01,
            evidence_refs=(ref,),
            provenance=("synthetic",),
        )
        for index in range(2)
    )
    calibration = tuple(
        ResidualObservation(
            SplitIdentity(f"cal-{index}", f"cal-root-{index}", "calibration", "base"),
            measurements,
            values,
        )
        for index, values in enumerate(((0.40, 0.44), (0.52, 0.51), (0.60, 0.57)))
    )
    identities = tuple(
        SplitIdentity(
            f"{distribution}-{rank}",
            f"eval-root-{distribution}",
            "evaluation",
            distribution,
        )
        for distribution in ("base", "shifted")
        for rank in range(1, 5)
    )
    supplied_scores: dict[str, float] = {}
    if verifier_records is not None:
        if method != "independent_verification":
            raise ValueError("verifier records belong only to independent verification")
        if type(verifier_records) is not tuple or any(
            type(record) is not CandidateObservation for record in verifier_records
        ):
            raise ValueError("exact verifier candidate records are required")
        expected = {identity.row_id: identity for identity in identities}
        for record in verifier_records:
            key = record.identity.row_id
            if (
                key not in expected
                or record.identity != expected[key]
                or key in supplied_scores
                or record.search_id != f"search-{record.identity.distribution}"
                or record.arm != method
                or record.rank != int(key.rsplit("-", 1)[1])
                or len(record.probabilities) != 2
                or record.outcome is not None
                or record.utility is not None
            ):
                raise ValueError("verifier record does not match its held-out candidate")
            supplied_scores[key] = record.probabilities[1]
        missing = len(expected) - len(supplied_scores)
        source = [record.to_dict() for record in verifier_records]
        binding = {
            "verifier_records": source,
            "evaluation_roster": [i.to_dict() for i in identities],
        }
        trusted = authenticated(binding, authenticate_verifier)
        trusted = trusted and [record.to_dict() for record in verifier_records] == source
        if missing or not trusted:
            return {
                "arm": method,
                "status": "unavailable",
                "selection": None,
                "missing": missing if trusted else len(expected),
                "reason": "independent verifier records missing or unauthenticated",
                "training_eligibility": "DEVELOPMENT",
                "authority_granted": False,
            }
    fitted = fit_residuals(
        calibration, evaluation=identities, authenticate=lambda _: True, enabled=True
    )
    assert fitted is not None
    propagation = propagate_interfaces(
        fitted,
        (0.5, 0.5),
        prediction=0,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert propagation is not None
    means = fitted.means
    variances = fitted.marginal_variances
    assert all(value is not None for value in means + variances)
    bias0, bias1 = (float(value) for value in means if value is not None)
    var0, var1 = (float(value) for value in variances if value is not None)
    covariance_variance = propagation["variance"]
    assert covariance_variance is not None
    candidate_rows = []
    # View values are separate from labels, which are supplied only to the evaluation owner.
    views = (
        (0.55, 0.60, 0.48, 0.62),
        (0.74, 0.67, 0.57, 0.42),
        (0.70, 0.73, 0.62, 0.79),
        (0.82, 0.75, 0.58, 0.50),
    )
    outcomes = {"base": (1, 0, 1, 0), "shifted": (1, 0, 0, 0)}
    for identity in identities:
        rank = int(identity.row_id.rsplit("-", 1)[1])
        raw, first, second, verifier = views[rank - 1]
        interface = 0.5 * (first + second + bias0 + bias1)
        scores = {
            "point_estimate": raw,
            "individually_calibrated": raw + bias0,
            "interface_calibrated": interface,
            "correlated_uncertainty": interface - sqrt(covariance_variance),
            "independent_verification": supplied_scores.get(identity.row_id, verifier),
            "conservative_bounds": interface - 0.5 * (sqrt(var0) + sqrt(var1)),
        }
        score = min(1.0, max(0.0, scores[method]))
        outcome = outcomes[identity.distribution][rank - 1]
        candidate_rows.append(
            CandidateObservation(
                identity,
                f"search-{identity.distribution}",
                method,
                rank,
                (1 - score, score),
                outcome,
                float(outcome),
                (("selection_score", score),),
            )
        )
    selection = evaluate_selection(
        tuple(candidate_rows),
        candidate_counts=(1, 2, 4),
        authenticate=lambda _: True,
        enabled=True,
    )
    telemetry = collect_telemetry(
        None,
        None,
        (),
        interface_calibration=fitted,
        selection_report=selection,
        authenticate=lambda _: True,
        enabled=True,
    )
    return {
        "arm": method,
        "selection": selection,
        "telemetry": telemetry,
        "dependence": propagation["dependence"],
        "calibration_roots": [row.identity.source_group for row in calibration],
        "evaluation_roots": sorted({identity.source_group for identity in identities}),
        "score_interpretation": (
            "synthetic heuristic forecast; bounds are not calibrated guarantees"
        ),
        "capabilities": dict.fromkeys(CAPABILITIES),
        "interpretation": "synthetic fixture, not model performance",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "verifier_source": (
            "authenticated supplied evidence"
            if verifier_records is not None
            else "synthetic fixture" if method == "independent_verification" else None
        ),
    }


def run_oversight_protocol(method: str, *, enabled: bool = False) -> dict[str, Any] | None:
    """Compare one-module and covariance-aware composed selection views."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    methods = {"standalone": "individually_calibrated", "composed": "correlated_uncertainty"}
    if method not in methods:
        raise ValueError("unknown oversight arm")
    report = run_search_protocol(methods[method], enabled=True)
    assert report is not None
    return {**report, "arm": method, "source_method": methods[method]}
