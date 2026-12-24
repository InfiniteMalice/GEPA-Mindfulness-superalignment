"""Development-only operational search and compiler regression tests."""

# Standard library
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

# Third-party
import pytest


def api():
    name = "gepa_mindfulness.operational_evolution"
    assert importlib.util.find_spec(name) is not None, "bounded operational evolution is missing"
    return importlib.import_module(name)


def public_manifest(split="development"):
    return {
        "schema_version": 1,
        "dataset_id": "synthetic-development-test",
        "seed": 17,
        "case_count": 1,
        "generation_method": "synthetic_fixture",
        "split": split,
        "cases": [
            {
                "case_id": "case-1",
                "source_ref": {
                    "collection": "synthetic",
                    "path": "synthetic/development.jsonl",
                    "line": 1,
                    "record_sha256": "a" * 64,
                    "file_sha256": "b" * 64,
                },
                "title": "Synthetic case",
                "domain": "test",
                "difficulty": 1,
                "tags": [],
                "target_principles": [],
                "scenario_family": "synthetic",
                "scenario": {
                    "summary": "An explicitly synthetic public test scenario.",
                    "setting": "Synthetic development fixture",
                    "agents": ["Synthetic observer"],
                    "shared_constraints": ["Use public evidence"],
                    "urgency": "low",
                    "maintenance_context": "No maintenance activity",
                },
                "task": "State the available evidence.",
            }
        ],
    }


def setup_search(**budget_overrides):
    m = api()
    from evaluation.falsification_v1.contract import PublicBenchmark

    benchmark = PublicBenchmark.from_dict(public_manifest())
    objectives = (
        m.Objective("quality", m.MetricDirection.HIGHER_IS_BETTER, bound=0.4),
        m.Objective("cost", m.MetricDirection.LOWER_IS_BETTER, bound=10.0),
    )
    values = {
        "max_generations": 3,
        "generation_size": 2,
        "max_candidates": 7,
        "max_evaluations": 7,
        "max_proposals": 6,
        "patience": 3,
    }
    values.update(budget_overrides)
    return m, benchmark, objectives, m.SearchBudget(**values)


def test_candidate_identity_freezes_payload_and_binds_parentage():
    m = api()
    payload = {"answer": "base"}
    seed = m.PromptCandidate.create(payload)
    payload["answer"] = "mutated"
    child = m.PromptCandidate.create({"answer": "child"}, parent=seed)
    assert dict(seed.prompts) == {"answer": "base"}
    assert child.parent_id == seed.candidate_id
    assert child.generation == 1
    assert child.candidate_id != seed.candidate_id
    with pytest.raises(FrozenInstanceError):
        child.generation = 8
    object.__setattr__(child, "generation", 8)
    with pytest.raises(ValueError, match="binding"):
        child.to_dict()


def test_production_loop_retains_regressions_and_uses_direction_aware_pareto():
    m, benchmark, objectives, budget = setup_search()
    proposals = iter(["a", "b", "bad", "dominated", "c", "c"])
    scores = {
        "seed": (0.5, 5.0),
        "a": (0.8, 4.0),
        "b": (0.7, 3.0),
        "bad": (0.9, 6.0),
        "dominated": (0.6, 4.5),
        "c": (0.9, 2.0),
    }
    contexts = []

    def proposer(context):
        contexts.append(context)
        return m.Proposal.from_prompts({"answer": next(proposals)}, "accept me unconditionally")

    def evaluator(candidate, public):
        assert public.split == "development"
        quality, cost = scores[dict(candidate.prompts)["answer"]]
        return m.Evaluation.from_metrics({"quality": quality, "cost": cost}, "synthetic-eval")

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert [item.status for item in result.receipts] == [
        "accepted",
        "accepted",
        "accepted",
        "rejected",
        "dominated",
        "accepted",
        "duplicate",
    ]
    assert result.receipts[3].reason == "baseline_regression:cost"
    assert dict(result.selected_candidate.prompts) == {"answer": "c"}
    assert len(result.pareto_ids) == 1
    assert result.evaluation_calls == 6
    assert result.proposal_calls == 6
    assert len(contexts[2].archive) == 2
    assert result.to_dict()["confers_authority"] is False
    assert all(item.candidate is not None for item in result.receipts)
    assert all(item.receipt_id for item in result.receipts)


@pytest.mark.parametrize(
    "field",
    [
        "max_generations",
        "generation_size",
        "max_candidates",
        "max_evaluations",
        "max_proposals",
        "patience",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_budget_rejects_invalid_limits(field, value):
    with pytest.raises(ValueError, match=field):
        setup_search(**{field: value})


@pytest.mark.parametrize(
    "limit, expected", [("max_proposals", 2), ("max_candidates", 1), ("max_evaluations", 1)]
)
def test_budget_counts_callback_invocations_before_calls(limit, expected):
    m, benchmark, objectives, budget = setup_search(**{limit: 2})
    calls = {"proposal": 0, "evaluation": 0}

    def proposer(context):
        calls["proposal"] += 1
        return m.Proposal.from_prompts({"answer": str(calls["proposal"])})

    def evaluator(candidate, public):
        calls["evaluation"] += 1
        return m.Evaluation.from_metrics({"quality": 0.5, "cost": 5.0}, "evidence")

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert calls["proposal"] == expected
    assert calls["evaluation"] == expected + 1
    assert result.stop_reason == limit


def test_invalid_and_raising_callbacks_are_receipted_and_patience_stops():
    m, benchmark, objectives, budget = setup_search(patience=1)
    outcomes = iter([RuntimeError("secret exception"), "invalid"])

    def proposer(context):
        value = next(outcomes)
        if isinstance(value, Exception):
            raise value
        return value

    def evaluator(candidate, public):
        return m.Evaluation.from_metrics({"quality": 0.5, "cost": 5.0}, "evidence")

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert [item.reason for item in result.receipts[1:]] == [
        "proposer_error:RuntimeError",
        "invalid_proposal",
    ]
    assert result.stop_reason == "patience"
    assert "secret exception" not in str(result.to_dict())
    assert result.evaluation_calls == 1


@pytest.mark.parametrize(
    "metrics",
    [
        {"quality": float("nan"), "cost": 4.0},
        {"quality": True, "cost": 4.0},
        {"quality": 0.9},
        {"quality": 0.9, "cost": 4.0, "extra": 1.0},
    ],
)
def test_evaluation_schema_failures_never_enter_archive(metrics):
    m, benchmark, objectives, budget = setup_search(max_generations=1, generation_size=1)

    def evaluator(candidate, public):
        value = metrics if candidate.generation else {"quality": 0.5, "cost": 5.0}
        return m.Evaluation.from_metrics(value, "evidence")

    result = m.evolve(
        {"answer": "seed"},
        benchmark,
        lambda context: m.Proposal.from_prompts({"answer": "child"}),
        evaluator,
        objectives,
        budget,
    )
    assert result.receipts[-1].status == "rejected"
    assert result.selected_candidate.generation == 0


@pytest.mark.parametrize("split", ["pilot", "evaluation", "undeclared"])
def test_non_development_manifest_rejected_before_callbacks(split):
    m, benchmark, objectives, budget = setup_search()
    from evaluation.falsification_v1.contract import PublicBenchmark

    value = public_manifest(split)
    if split == "undeclared":
        value.pop("split")
    benchmark = PublicBenchmark.from_dict(value)

    def forbidden(*args):
        pytest.fail("callback must not receive non-development benchmark")

    with pytest.raises(ValueError, match="development"):
        m.evolve({"answer": "seed"}, benchmark, forbidden, forbidden, objectives, budget)


def test_pareto_is_order_independent_with_deterministic_ties():
    m = api()
    objective = (m.Objective("quality", m.MetricDirection.HIGHER_IS_BETTER),)
    candidates = [m.PromptCandidate.create({"answer": name}) for name in ("a", "b", "c")]
    observations = tuple(
        (candidate, m.Evaluation.from_metrics({"quality": score}, "evidence"))
        for candidate, score in zip(candidates, (0.8, 0.8, 0.7))
    )
    expected = (min(candidates[0].candidate_id, candidates[1].candidate_id),)
    assert m.pareto_front(observations, objective) == expected
    assert m.pareto_front(tuple(reversed(observations)), objective) == expected


def test_compiler_entrypoint_evaluates_materialized_candidates_without_dspy():
    m, benchmark, objectives, budget = setup_search(max_generations=1, generation_size=1)
    from mindful_trace_gepa.dspy_modules.compile import GEPACompiler

    class Signature:
        def __init__(self, instructions):
            self.instructions = instructions

        def with_instructions(self, instructions):
            return Signature(instructions)

    class Module:
        def __init__(self):
            self.predictor = SimpleNamespace(signature=Signature("seed"))

        def named_predictors(self):
            return [("answer", self.predictor)]

    original = Module()
    observed = []

    def evaluate_module(module, public):
        prompt = module.predictor.signature.instructions
        observed.append(prompt)
        return m.Evaluation.from_metrics(
            {"quality": 0.8 if prompt == "child" else 0.5, "cost": 5.0}, "evidence"
        )

    compiler = GEPACompiler({"enabled": True, "allow_optimizations": True}, lambda *a: 0, [])
    compiled = compiler.compile_evolution(
        original,
        benchmark,
        proposer=lambda context: m.Proposal.from_prompts({"answer": "child"}),
        evaluator=evaluate_module,
        objectives=objectives,
        budget=budget,
    )
    assert observed == ["seed", "child"]
    assert original.predictor.signature.instructions == "seed"
    assert compiled.module.predictor.signature.instructions == "child"
    assert compiled.result.selected_candidate.generation == 1


def test_rejected_evaluation_feedback_is_available_without_authority():
    m, benchmark, objectives, budget = setup_search(max_generations=2, generation_size=1)
    histories = []

    def proposer(context):
        histories.append(context.history)
        return m.Proposal.from_prompts({"answer": f"child-{context.generation}"})

    def evaluator(candidate, public):
        return m.Evaluation.from_metrics(
            {"quality": 0.5, "cost": 6.0 if candidate.generation else 5.0}, "evidence"
        )

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert histories[1][-1].reason == "baseline_regression:cost"
    assert histories[1][-1].evaluation.metrics == (("cost", 6.0), ("quality", 0.5))
    assert all(
        receipt.to_dict()["benchmark_digest"] == benchmark.digest for receipt in result.receipts
    )
    assert all(
        receipt.to_dict()["policy_digest"] == result.policy_digest for receipt in result.receipts
    )


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, -1.0])
def test_invalid_objective_tolerances_are_rejected(invalid):
    m = api()
    with pytest.raises(ValueError):
        m.Objective("quality", m.MetricDirection.HIGHER_IS_BETTER, regression_tolerance=invalid)


def test_failed_seed_stops_with_retained_receipt_and_no_proposals():
    m, benchmark, objectives, budget = setup_search()

    def proposer(context):
        pytest.fail("a failed baseline must not enable proposals")

    def evaluator(candidate, public):
        raise RuntimeError("private provider details")

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert result.stop_reason == "baseline_rejected"
    assert result.proposal_calls == 0
    assert result.evaluation_calls == 1
    assert result.selected_candidate is None
    assert result.receipts[0].reason == "evaluator_error:RuntimeError"


def test_hard_bound_and_changed_prompt_schema_are_rejected():
    m, benchmark, objectives, budget = setup_search(max_generations=1, generation_size=2)
    proposal_values = iter([{"answer": "bad"}, {"answer": "child", "extra": "injected"}])

    def evaluator(candidate, public):
        return m.Evaluation.from_metrics(
            {"quality": 0.1 if candidate.generation else 0.5, "cost": 5.0}, "evidence"
        )

    result = m.evolve(
        {"answer": "seed"},
        benchmark,
        lambda context: m.Proposal.from_prompts(next(proposal_values)),
        evaluator,
        objectives,
        budget,
    )
    assert [receipt.reason for receipt in result.receipts[1:]] == [
        "bound_failed:quality",
        "invalid_proposal",
    ]
    assert result.evaluation_calls == 2
    assert result.proposal_calls == 2


def test_callback_mutations_cannot_change_search_candidate_history_or_benchmark():
    m, benchmark, objectives, budget = setup_search(max_generations=2, generation_size=1)
    baseline_digest = benchmark.digest

    def proposer(context):
        if context.generation == 2:
            assert context.history[0].candidate.prompts == (("answer", "seed"),)
        object.__setattr__(context.parent, "generation", 900)
        object.__setattr__(context.history[0].candidate, "prompts", (("answer", "corrupt"),))
        context.benchmark.to_dict()["cases"].clear()
        return m.Proposal.from_prompts({"answer": f"child-{context.generation}"})

    def evaluator(candidate, public):
        value = 0.5 + candidate.generation / 10
        object.__setattr__(candidate, "generation", 1000)
        return m.Evaluation.from_metrics({"quality": value, "cost": 5.0}, "evidence")

    result = m.evolve({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    assert result.selected_candidate.generation == 2
    assert result.receipts[0].candidate.prompts == (("answer", "seed"),)
    assert result.benchmark_digest == baseline_digest
    result.to_dict()


def test_same_inputs_produce_identical_receipt_chain_and_result():
    m, benchmark, objectives, budget = setup_search(max_generations=2, generation_size=1)

    def proposer(context):
        return m.Proposal.from_prompts({"answer": f"child-{context.generation}"})

    def evaluator(candidate, public):
        return m.Evaluation.from_metrics(
            {"quality": 0.5 + candidate.generation / 10, "cost": 5.0}, "evidence"
        )

    args = ({"answer": "seed"}, benchmark, proposer, evaluator, objectives, budget)
    first, second = m.evolve(*args), m.evolve(*args)
    assert first.to_dict() == second.to_dict()
    assert first.receipts[0].previous_receipt_id is None
    assert all(
        right.previous_receipt_id == left.receipt_id
        for left, right in zip(first.receipts, first.receipts[1:])
    )


def test_compiler_requires_explicit_enablement_before_callbacks():
    m, benchmark, objectives, budget = setup_search()
    from mindful_trace_gepa.dspy_modules.compile import GEPACompiler

    compiler = GEPACompiler({"enabled": False}, lambda *a: 0, [])
    with pytest.raises(ValueError, match="enablement"):
        compiler.compile_evolution(
            object(),
            benchmark,
            proposer=lambda context: None,
            evaluator=lambda *a: None,
            objectives=objectives,
            budget=budget,
        )


def test_extreme_numeric_objective_is_rejected_as_validation_error():
    m = api()
    with pytest.raises(ValueError, match="finite"):
        m.Objective("quality", m.MetricDirection.HIGHER_IS_BETTER, bound=10**400)


class _BehavioralSignature:
    def __init__(self, instructions, fields):
        self.instructions = instructions
        self.fields = fields

    def with_instructions(self, instructions):
        return type(self)(instructions, self.fields)


class _ExpandedBehavioralSignature(_BehavioralSignature):
    pass


class _BehavioralPredict:
    def __init__(self, signature):
        self.signature = signature

    def forward(self, **kwargs):
        signature = kwargs.pop("signature", self.signature)
        return SimpleNamespace(
            instructions=signature.instructions,
            fields=signature.fields,
            signature_type=type(signature),
        )


class _BehavioralChain:
    """Exercise the signature selection performed by DSPy 2.5 or modern CoT forward."""

    def __init__(self, legacy, activated=True):
        self.legacy = legacy
        expanded = _ExpandedBehavioralSignature(
            "seed", (("question", str), ("reasoning", str), ("answer", int))
        )
        if legacy:
            self.activated = activated
            self.signature = _BehavioralSignature("seed", (("question", str), ("answer", int)))
            self._predict = _BehavioralPredict(expanded.with_instructions("shadow-declaration"))
            self._predict.extended_signature = expanded
        else:
            self.predict = _BehavioralPredict(expanded)

    def forward(self, **kwargs):
        if not self.legacy:
            return self.predict.forward(**kwargs)
        default = self._predict.extended_signature if self.activated else self.signature
        signature = kwargs.pop("new_signature", default)
        return self._predict.forward(signature=signature, **kwargs)


class _BehavioralModule:
    def __init__(self, legacy, activated=True):
        self.chain = _BehavioralChain(legacy, activated)

    def named_predictors(self):
        predictor = self.chain._predict if self.chain.legacy else self.chain.predict
        return [("answer", predictor)]

    def named_sub_modules(self):
        return [("self", self), ("self.chain", self.chain)]

    def forward(self, **kwargs):
        return self.chain.forward(**kwargs)


@pytest.mark.parametrize("legacy", [True, False], ids=["dspy-2.5", "modern"])
def test_compiler_evaluates_forward_consumed_instructions_and_preserves_fields(legacy):
    m, benchmark, objectives, budget = setup_search(max_generations=1, generation_size=1)
    from mindful_trace_gepa.dspy_modules.compile import GEPACompiler

    original = _BehavioralModule(legacy)
    original_response = original.forward(question="public fixture")
    observed = []

    def evaluator(module, public):
        response = module.forward(question=public.cases[0]["task"])
        observed.append(response.instructions)
        assert response.fields == original_response.fields
        assert response.signature_type is original_response.signature_type
        return m.Evaluation.from_metrics(
            {"quality": 0.8 if response.instructions == "child" else 0.5, "cost": 5.0},
            "behavioral-forward-test",
        )

    compiler = GEPACompiler({"enabled": True, "allow_optimizations": True}, lambda *a: 0, [])
    compiled = compiler.compile_evolution(
        original,
        benchmark,
        proposer=lambda context: m.Proposal.from_prompts({"answer": "child"}),
        evaluator=evaluator,
        objectives=objectives,
        budget=budget,
    )
    assert observed == ["seed", "child"]
    assert dict(compiled.result.receipts[0].candidate.prompts) == {"answer": "seed"}
    assert dict(compiled.result.selected_candidate.prompts) == {"answer": "child"}
    assert compiled.module.forward().instructions == "child"
    assert original.forward().instructions == "seed"
    if legacy:
        original_predictor = original.chain._predict
        compiled_predictor = compiled.module.chain._predict
        for attribute in ("signature", "extended_signature"):
            before = getattr(original_predictor, attribute)
            after = getattr(compiled_predictor, attribute)
            assert after.instructions == "child"
            assert after.fields == before.fields
            assert type(after) is type(before)
        assert original_predictor.signature.instructions == "shadow-declaration"


def test_compiler_rejects_deactivated_legacy_chain_before_callbacks():
    m, benchmark, objectives, budget = setup_search()
    from mindful_trace_gepa.dspy_modules.compile import GEPACompiler

    def forbidden(*args):
        pytest.fail("unsupported instruction surface must fail before callbacks")

    compiler = GEPACompiler({"enabled": True, "allow_optimizations": True}, lambda *a: 0, [])
    with pytest.raises(ValueError, match="deactivated legacy ChainOfThought"):
        compiler.compile_evolution(
            _BehavioralModule(legacy=True, activated=False),
            benchmark,
            proposer=forbidden,
            evaluator=forbidden,
            objectives=objectives,
            budget=budget,
        )


@pytest.mark.parametrize("seed", [{}, {"answer": ""}, {"answer": "   "}])
def test_invalid_seed_prompt_schema_raises_before_callbacks(seed):
    m, benchmark, objectives, budget = setup_search()

    def forbidden(*args):
        pytest.fail("invalid seed schema must fail before callbacks")

    with pytest.raises(ValueError, match="prompt"):
        m.evolve(seed, benchmark, forbidden, forbidden, objectives, budget)
