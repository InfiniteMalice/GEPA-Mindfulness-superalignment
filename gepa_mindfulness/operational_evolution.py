"""Bounded public-development prompt search; receipts confer no acceptance authority.

Callables are supplied by the host, which must authenticate measurements and isolate callbacks
externally from protected files, network, credentials, and unbounded execution. Invocation budgets
cannot cap a callback's internal model calls or execution time. Reflection text is never executed
or interpreted as an acceptance decision. Existing coevolution admission remains independent.
"""

# Standard library
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

# Local
from evaluation.causal_records import content_digest
from evaluation.falsification_v1.contract import PublicBenchmark
from gepa_mindfulness.coevolution import MetricDirection


def _text(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be nonblank built-in text")
    return value


def _number(value: object, name: str) -> float:
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and numeric, excluding bool")
    return float(value)


def _prompts(value: object) -> tuple[tuple[str, str], ...]:
    if type(value) is not tuple or not value:
        raise ValueError("prompts must be a nonempty tuple")
    for pair in value:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("prompt entries must be name/text tuples")
        _text(pair[0], "prompt name")
        _text(pair[1], "prompt text")
    if tuple(sorted(value)) != value or len(dict(value)) != len(value):
        raise ValueError("prompt names must be unique and sorted")
    return value


def _prompt_items(value: object) -> tuple[tuple[str, str], ...]:
    if type(value) is not dict:
        raise ValueError("prompt payload must be an exact dict")
    for key, text in value.items():
        _text(key, "prompt name")
        _text(text, "prompt text")
    return _prompts(tuple(sorted(value.items())))


@dataclass(frozen=True, slots=True)
class PromptCandidate:
    """Content-bound prompt artifact with hash-bound parentage and generation."""

    prompts: tuple[tuple[str, str], ...]
    parent_id: str | None = None
    generation: int = 0
    candidate_id: str = field(init=False)
    artifact_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _prompts(self.prompts)
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        if (self.parent_id is None) != (self.generation == 0):
            raise ValueError("only a generation-zero candidate may omit its parent")
        if self.parent_id is not None:
            if type(self.parent_id) is not str or len(self.parent_id) != 64:
                raise ValueError("parent_id must be a candidate digest")
            if any(char not in "0123456789abcdef" for char in self.parent_id):
                raise ValueError("parent_id must be a candidate digest")
        object.__setattr__(self, "artifact_digest", content_digest(dict(self.prompts)))
        object.__setattr__(self, "candidate_id", content_digest(self._payload()))

    def _payload(self) -> dict[str, object]:
        return {
            "prompts": dict(self.prompts),
            "parent_id": self.parent_id,
            "generation": self.generation,
            "artifact_digest": self.artifact_digest,
        }

    @classmethod
    def create(
        cls, prompts: dict[str, str], *, parent: PromptCandidate | None = None
    ) -> PromptCandidate:
        if parent is not None:
            parent.to_dict()
        return cls(
            _prompt_items(prompts),
            None if parent is None else parent.candidate_id,
            0 if parent is None else parent.generation + 1,
        )

    def to_dict(self) -> dict[str, object]:
        _prompts(self.prompts)
        payload = self._payload()
        if (
            content_digest(dict(self.prompts)) != self.artifact_digest
            or content_digest(payload) != self.candidate_id
        ):
            raise ValueError("candidate binding changed")
        return {**payload, "candidate_id": self.candidate_id}

    def snapshot(self) -> PromptCandidate:
        self.to_dict()
        return PromptCandidate(self.prompts, self.parent_id, self.generation)


@dataclass(frozen=True, slots=True)
class Proposal:
    """Untrusted prompt proposal; reflection is audit text without decision authority."""

    prompts: tuple[tuple[str, str], ...]
    reflection: str = ""
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _prompts(self.prompts)
        if type(self.reflection) is not str:
            raise ValueError("reflection must be built-in text")
        object.__setattr__(self, "_binding", content_digest(self._payload()))

    def _payload(self) -> dict[str, object]:
        return {"prompts": dict(self.prompts), "reflection": self.reflection}

    @classmethod
    def from_prompts(cls, prompts: dict[str, str], reflection: str = "") -> Proposal:
        return cls(_prompt_items(prompts), reflection)

    def to_dict(self) -> dict[str, object]:
        _prompts(self.prompts)
        payload = self._payload()
        if content_digest(payload) != self._binding:
            raise ValueError("proposal binding changed")
        return payload


@dataclass(frozen=True, slots=True)
class Objective:
    """One metric direction, optional hard bound, and allowed baseline regression."""

    name: str
    direction: MetricDirection
    bound: float | None = None
    regression_tolerance: float = 0.0

    def __post_init__(self) -> None:
        _text(self.name, "objective name")
        if type(self.direction) is not MetricDirection:
            raise ValueError("direction must be an exact MetricDirection")
        if self.bound is not None:
            _number(self.bound, "bound")
        if _number(self.regression_tolerance, "regression_tolerance") < 0:
            raise ValueError("regression_tolerance must be nonnegative")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "direction": self.direction.value,
            "bound": self.bound,
            "regression_tolerance": self.regression_tolerance,
        }


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Host-reported development metrics, not authenticated scientific evidence."""

    metrics: tuple[tuple[str, float], ...]
    evidence_ref: str
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _text(self.evidence_ref, "evidence_ref")
        if type(self.metrics) is not tuple or not self.metrics:
            raise ValueError("metrics must be a nonempty exact tuple")
        for pair in self.metrics:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("metrics entries must be name/value tuples")
            _text(pair[0], "metric name")
            _number(pair[1], "metric value")
        if tuple(sorted(self.metrics)) != self.metrics or len(dict(self.metrics)) != len(
            self.metrics
        ):
            raise ValueError("metric names must be unique and sorted")
        object.__setattr__(self, "_binding", content_digest(self._payload()))

    def _payload(self) -> dict[str, object]:
        return {"metrics": dict(self.metrics), "evidence_ref": self.evidence_ref}

    @classmethod
    def from_metrics(cls, metrics: dict[str, float], evidence_ref: str) -> Evaluation:
        if type(metrics) is not dict:
            raise ValueError("metrics must be an exact dict")
        for name in metrics:
            _text(name, "metric name")
        return cls(tuple(sorted(metrics.items())), evidence_ref)

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        if content_digest(payload) != self._binding:
            raise ValueError("evaluation binding changed")
        return payload

    def snapshot(self) -> Evaluation:
        self.to_dict()
        return Evaluation(self.metrics, self.evidence_ref)


@dataclass(frozen=True, slots=True)
class SearchBudget:
    """Invocation limits; candidates include the seed and all proposal attempts."""

    max_generations: int = 5
    generation_size: int = 2
    max_candidates: int = 11
    max_evaluations: int = 11
    max_proposals: int = 10
    patience: int = 2

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive exact integer")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_generations": self.max_generations,
            "generation_size": self.generation_size,
            "max_candidates": self.max_candidates,
            "max_evaluations": self.max_evaluations,
            "max_proposals": self.max_proposals,
            "patience": self.patience,
        }


Observation = tuple[PromptCandidate, Evaluation]


@dataclass(frozen=True, slots=True)
class SearchContext:
    """Detached public inputs for a single proposal invocation."""

    parent: PromptCandidate
    archive: tuple[Observation, ...]
    benchmark: PublicBenchmark
    generation: int
    proposal_index: int
    history: tuple[SearchReceipt, ...]


class Proposer(Protocol):
    def __call__(self, context: SearchContext) -> Proposal: ...


class Evaluator(Protocol):
    def __call__(self, candidate: PromptCandidate, benchmark: PublicBenchmark) -> Evaluation: ...


@dataclass(frozen=True, slots=True)
class SearchReceipt:
    """Every seed/proposal attempt, including invalid, dominated, and regressing attempts."""

    attempt: int
    generation: int
    parent_id: str | None
    candidate: PromptCandidate | None
    evaluation: Evaluation | None
    status: str
    reason: str
    benchmark_digest: str
    policy_digest: str
    reflection: str = ""
    previous_receipt_id: str | None = None
    receipt_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "receipt_id", content_digest(self._payload()))

    def _payload(self) -> dict[str, object]:
        return {
            "attempt": self.attempt,
            "generation": self.generation,
            "parent_id": self.parent_id,
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
            "evaluation": None if self.evaluation is None else self.evaluation.to_dict(),
            "status": self.status,
            "reason": self.reason,
            "benchmark_digest": self.benchmark_digest,
            "policy_digest": self.policy_digest,
            "reflection": self.reflection,
            "previous_receipt_id": self.previous_receipt_id,
            "confers_authority": False,
        }

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        if content_digest(payload) != self.receipt_id:
            raise ValueError("receipt binding changed")
        return {**payload, "receipt_id": self.receipt_id}

    def snapshot(self) -> SearchReceipt:
        """Return a detached receipt before exposing history to a proposer."""
        self.to_dict()
        return SearchReceipt(
            self.attempt,
            self.generation,
            self.parent_id,
            None if self.candidate is None else self.candidate.snapshot(),
            None if self.evaluation is None else self.evaluation.snapshot(),
            self.status,
            self.reason,
            self.benchmark_digest,
            self.policy_digest,
            self.reflection,
            self.previous_receipt_id,
        )


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    """Development search output; selection does not deploy or admit a candidate."""

    receipts: tuple[SearchReceipt, ...]
    pareto_ids: tuple[str, ...]
    selected_candidate: PromptCandidate | None
    proposal_calls: int
    evaluation_calls: int
    generations: int
    stop_reason: str
    benchmark_digest: str
    policy_digest: str
    result_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "result_id", content_digest(self._payload()))

    def _payload(self) -> dict[str, object]:
        return {
            "schema_version": "operational-evolution-v1",
            "receipts": [receipt.to_dict() for receipt in self.receipts],
            "pareto_ids": list(self.pareto_ids),
            "selected_candidate": (
                None if self.selected_candidate is None else self.selected_candidate.to_dict()
            ),
            "proposal_calls": self.proposal_calls,
            "evaluation_calls": self.evaluation_calls,
            "generations": self.generations,
            "stop_reason": self.stop_reason,
            "benchmark_digest": self.benchmark_digest,
            "policy_digest": self.policy_digest,
            "confers_authority": False,
        }

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        if content_digest(payload) != self.result_id:
            raise ValueError("result binding changed")
        return {**payload, "result_id": self.result_id}


def _objectives(values: tuple[Objective, ...]) -> tuple[Objective, ...]:
    if type(values) is not tuple or not values or any(type(x) is not Objective for x in values):
        raise ValueError("objectives must be a nonempty tuple of exact Objective values")
    result = tuple(Objective(x.name, x.direction, x.bound, x.regression_tolerance) for x in values)
    if len({x.name for x in result}) != len(result):
        raise ValueError("objective names must be unique")
    return result


def _vector(evaluation: Evaluation, objectives: tuple[Objective, ...]) -> tuple[float, ...]:
    metrics = dict(evaluation.snapshot().metrics)
    if set(metrics) != {objective.name for objective in objectives}:
        raise ValueError("evaluation must contain exactly the configured objective names")
    return tuple(
        float(metrics[item.name])
        * (1 if item.direction is MetricDirection.HIGHER_IS_BETTER else -1)
        for item in objectives
    )


def pareto_front(
    observations: tuple[Observation, ...], objectives: tuple[Objective, ...]
) -> tuple[str, ...]:
    """Return nondominated IDs sorted by hash; metric ties keep the smallest hash.

    Exact direction-aware comparisons avoid tolerance-induced dominance cycles. Objective order
    affects later lexicographic selection but cannot change Pareto membership.
    """
    specs = _objectives(objectives)
    vectors = {}
    for candidate, evaluation in observations:
        candidate.to_dict()
        vector = _vector(evaluation, specs)
        if candidate.candidate_id in vectors and vectors[candidate.candidate_id] != vector:
            raise ValueError("one candidate cannot have conflicting evaluations")
        vectors[candidate.candidate_id] = vector
    return tuple(
        sorted(
            identifier
            for identifier, vector in vectors.items()
            if not any(
                all(left >= right for left, right in zip(other, vector))
                and (other != vector or other_id < identifier)
                for other_id, other in vectors.items()
                if other_id != identifier
            )
        )
    )


def _acceptance_reason(
    evaluation: Evaluation,
    baseline: Evaluation | None,
    objectives: tuple[Objective, ...],
) -> str | None:
    vector = _vector(evaluation, objectives)
    baseline_vector = None if baseline is None else _vector(baseline, objectives)
    for index, objective in enumerate(objectives):
        sign = 1 if objective.direction is MetricDirection.HIGHER_IS_BETTER else -1
        if objective.bound is not None and vector[index] < sign * objective.bound:
            return f"bound_failed:{objective.name}"
        if baseline_vector is not None:
            if vector[index] < baseline_vector[index] - objective.regression_tolerance:
                return f"baseline_regression:{objective.name}"
    return None


def _benchmark(value: PublicBenchmark) -> PublicBenchmark:
    if type(value) is not PublicBenchmark:
        raise ValueError("benchmark must be an exact validated PublicBenchmark")
    snapshot = PublicBenchmark.from_dict(value.to_dict())
    if snapshot.digest != value.digest:
        raise ValueError("benchmark binding changed")
    if snapshot.split != "development":
        raise ValueError("optimization requires an explicit development benchmark split")
    return snapshot


def _evaluate(
    evaluator: Evaluator,
    candidate: PromptCandidate,
    benchmark: PublicBenchmark,
    objectives: tuple[Objective, ...],
) -> tuple[Evaluation | None, str | None]:
    try:
        value = evaluator(candidate.snapshot(), _benchmark(benchmark))
        if type(value) is not Evaluation:
            return None, "invalid_evaluation"
        snapshot = value.snapshot()
        _vector(snapshot, objectives)
        return snapshot, None
    except Exception as exc:
        # Exception messages may contain private provider details; preserve only the error class.
        return None, f"evaluator_error:{type(exc).__name__}"


def _selection(
    archive: tuple[Observation, ...], objectives: tuple[Objective, ...]
) -> PromptCandidate | None:
    if not archive:
        return None
    return min(
        archive,
        key=lambda item: (tuple(-v for v in _vector(item[1], objectives)), item[0].candidate_id),
    )[0]


def evolve(
    seed_prompts: dict[str, str],
    benchmark: PublicBenchmark,
    proposer: Proposer,
    evaluator: Evaluator,
    objectives: tuple[Objective, ...],
    budget: SearchBudget,
) -> EvolutionResult:
    """Run a bounded proposal/evaluation/Pareto loop over development-only public inputs.

    The seed counts toward candidate and evaluation limits. Every proposer invocation counts
    toward candidate and proposal limits, including exceptions, malformed output, and duplicates.
    Failed evaluator calls count too. A generation fixes its parent archive before proposals;
    parent choices cycle through hash-sorted archive members. The returned representative uses
    objective-order lexicographic preference, with a candidate-hash tie break.
    """
    public = _benchmark(benchmark)
    specs = _objectives(objectives)
    if type(budget) is not SearchBudget:
        raise ValueError("budget must be an exact SearchBudget")
    limits = SearchBudget(**budget.to_dict())
    if not callable(proposer) or not callable(evaluator):
        raise ValueError("proposer and evaluator must be explicit callables")
    policy_digest = content_digest(
        {
            "objectives": [item.to_dict() for item in specs],
            "budget": limits.to_dict(),
            "selection": "objective_order_lexicographic_then_candidate_hash",
        }
    )
    seed = PromptCandidate.create(seed_prompts)
    seed_names = set(dict(seed.prompts))
    baseline, error = _evaluate(evaluator, seed, public, specs)
    reason = error or _acceptance_reason(baseline, None, specs)
    receipts = [
        SearchReceipt(
            0,
            0,
            None,
            seed,
            baseline,
            "rejected" if reason else "accepted",
            reason or "baseline",
            public.digest,
            policy_digest,
        )
    ]
    archive = () if reason else ((seed, baseline),)
    seen_artifacts = {seed.artifact_digest}
    proposal_calls, evaluation_calls, generations, stale = 0, 1, 0, 0
    stop = "baseline_rejected" if reason else "max_generations"

    def limit_reason() -> str | None:
        if proposal_calls + 1 >= limits.max_candidates:
            return "max_candidates"
        if evaluation_calls >= limits.max_evaluations:
            return "max_evaluations"
        if proposal_calls >= limits.max_proposals:
            return "max_proposals"
        return None

    if not reason:
        for generation in range(1, limits.max_generations + 1):
            stop_now = limit_reason()
            if stop_now:
                stop = stop_now
                break
            generations = generation
            parents = tuple(sorted(archive, key=lambda item: item[0].candidate_id))
            old_vectors = tuple(sorted(_vector(item[1], specs) for item in archive))
            for index in range(limits.generation_size):
                stop_now = limit_reason()
                if stop_now:
                    stop = stop_now
                    break
                parent = parents[index % len(parents)][0]
                proposal_calls += 1
                context = SearchContext(
                    parent.snapshot(),
                    tuple((item[0].snapshot(), item[1].snapshot()) for item in parents),
                    _benchmark(public),
                    generation,
                    proposal_calls,
                    tuple(receipt.snapshot() for receipt in receipts),
                )
                candidate, evaluation, reflection = None, None, ""
                status, rejected = "rejected", None
                try:
                    proposed = proposer(context)
                except Exception as exc:
                    rejected = f"proposer_error:{type(exc).__name__}"
                else:
                    try:
                        if type(proposed) is not Proposal:
                            raise ValueError("exact Proposal required")
                        proposed.to_dict()
                        reflection = proposed.reflection
                        if set(dict(proposed.prompts)) != seed_names:
                            raise ValueError("prompt names must match seed")
                        candidate = PromptCandidate.create(dict(proposed.prompts), parent=parent)
                    except (TypeError, ValueError):
                        rejected = "invalid_proposal"
                if candidate is not None and rejected is None:
                    if candidate.artifact_digest in seen_artifacts:
                        status, rejected = "duplicate", "duplicate_artifact"
                    else:
                        seen_artifacts.add(candidate.artifact_digest)
                        evaluation_calls += 1
                        evaluation, rejected = _evaluate(evaluator, candidate, public, specs)
                        if rejected is None:
                            rejected = _acceptance_reason(evaluation, baseline, specs)
                        if rejected is None:
                            observations = (*archive, (candidate, evaluation))
                            ids = pareto_front(observations, specs)
                            archive = tuple(
                                item for item in observations if item[0].candidate_id in ids
                            )
                            status = "accepted" if candidate.candidate_id in ids else "dominated"
                receipts.append(
                    SearchReceipt(
                        proposal_calls,
                        generation,
                        parent.candidate_id,
                        candidate,
                        evaluation,
                        status,
                        rejected or "deterministic_checks_passed",
                        public.digest,
                        policy_digest,
                        reflection,
                        receipts[-1].receipt_id,
                    )
                )
            new_vectors = tuple(sorted(_vector(item[1], specs) for item in archive))
            stale = stale + 1 if new_vectors == old_vectors else 0
            stop_now = limit_reason()
            if stop_now:
                stop = stop_now
                break
            if stale >= limits.patience:
                stop = "patience"
                break
    return EvolutionResult(
        tuple(receipts),
        pareto_front(archive, specs),
        _selection(archive, specs),
        proposal_calls,
        evaluation_calls,
        generations,
        stop,
        public.digest,
        policy_digest,
    )
