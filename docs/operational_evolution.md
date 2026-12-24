# Operational prompt evolution

`GEPACompiler.compile_evolution` runs a bounded development search through actual cloned module
instructions. The host supplies a proposer and an evaluator; there is no default model or paid
service call. This path is separate from the legacy `GEPACompiler.compile` Bootstrap/MIPRO path
and the heuristic/mock scores in `GEPAChain`.

```python
from evaluation.falsification_v1.contract import PublicBenchmark
from gepa_mindfulness.operational_evolution import (
    Evaluation,
    MetricDirection,
    Objective,
    Proposal,
    SearchBudget,
)
from mindful_trace_gepa.dspy_modules.compile import GEPACompiler

# public_development_manifest is independently prepared public development data.
benchmark = PublicBenchmark.from_dict(public_development_manifest)
compiler = GEPACompiler(
    {"enabled": True, "allow_optimizations": True},
    metric_fn=legacy_metric,
    forbidden_phrases=forbidden_phrases,
)

# proposer(context) -> Proposal.from_prompts({predictor_name: instructions}, reflection)
# evaluator(module, benchmark) -> Evaluation.from_metrics(metrics, evidence_ref)
compiled = compiler.compile_evolution(
    module,
    benchmark,
    proposer=proposer,
    evaluator=evaluator,
    objectives=(
        Objective("quality", MetricDirection.HIGHER_IS_BETTER, bound=0.4),
        Objective("cost", MetricDirection.LOWER_IS_BETTER, bound=10.0),
    ),
    budget=SearchBudget(
        max_generations=3,
        generation_size=2,
        max_candidates=7,
        max_evaluations=7,
        max_proposals=6,
        patience=2,
    ),
)
report = compiled.result.to_dict()
```

The example requires host-provided module, proposer, evaluator, metric and forbidden-phrase
configuration; it is an interface example, not a configured experiment. The synthetic integration
test in `tests/test_operational_evolution.py` provides a fully runnable, dependency-free example.
A DSPy-compatible predictor must expose `signature.with_instructions(text)`. The compiler applies
candidate instructions to a fresh clone before every evaluator invocation and returns a fresh
clone of the selected candidate. It does not mutate the input module or deploy its result.

Activated DSPy 2.5 `ChainOfThought` wrappers pass their inner predictor's `extended_signature`
explicitly during `forward`. The evolution compiler reads seed instructions from that surface
and updates both `signature` and `extended_signature` through each signature's own
`with_instructions`, preserving its fields and types. Deactivated legacy wrappers instead read
their wrapper's base signature; evolution rejects those wrappers with `ValueError` before calling
either callback. Modern wrappers that forward directly to their predictor continue to use
`predictor.signature`. The behavioral compatibility tests follow the official
[DSPy 2.5.0 wrapper](https://raw.githubusercontent.com/stanfordnlp/dspy/2.5.0/dspy/predict/chain_of_thought.py),
[DSPy 2.5.43 wrapper](https://raw.githubusercontent.com/stanfordnlp/dspy/2.5.43/dspy/predict/chain_of_thought.py),
and [DSPy 3.0.4 wrapper](https://raw.githubusercontent.com/stanfordnlp/dspy/3.0.4/dspy/predict/chain_of_thought.py).
Host evaluators must call the module without per-call `signature` or `new_signature` overrides
that replace candidate instructions; such overrides bypass the materialized candidate.

Inputs must be an exact, validated `PublicBenchmark` with explicit `split="development"`.
Pilot, evaluation, and undeclared splits fail before any proposer or evaluator call. The v1 pilot
manifest and its repository gold sources must not be relabeled or used for training or
optimization. Split metadata does not authenticate data provenance; the host must supply truly
independent development data. Public source references are provenance labels, not permission to
open referenced source files.

Each candidate binds its complete prompt mapping, parent hash, and ancestry depth to a content
hash. Prompt names must match the seed module. Each generation fixes its parent archive and
cycles through its hash-sorted members; candidate ancestry depth can differ from the outer search
generation when an older archive member is chosen. Proposers receive detached archive candidates,
metrics, public benchmark, and the complete prior receipt history, including rejected evaluations.
Reflection prose is retained as untrusted audit text; it does not select objectives, scores,
acceptance, parentage, or limits.

Every evaluation must contain exactly the configured finite numeric metrics, excluding booleans,
and a nonblank evidence reference. Deterministic checks enforce optional hard bounds and required
baseline non-regression (zero tolerance by default). A candidate can trade improvements against
another archive member but cannot exceed its declared regression tolerance against the seed.
Pareto membership uses exact direction-aware comparisons, not regression tolerances. Equal metric
vectors keep the lexicographically smallest candidate hash. The selected representative uses the
declared objective order lexicographically, then candidate hash; the report retains the whole front.

The seed consumes one candidate and one evaluation. Every proposer invocation consumes one
proposal and one candidate slot, even on exceptions, malformed proposals, or duplicate artifacts.
Duplicate prompt content is receipted without reevaluation. Failed evaluator invocations consume
an evaluation slot. The loop checks limits before callbacks; it also stops after the generation
limit or after `patience` consecutive generations with unchanged Pareto metric vectors. An invalid
seed prompt schema, such as an empty prompt mapping or blank instruction value, raises
`ValueError` before evaluation. That failure produces no search result, rejected receipt, or
compiler fallback. Unsupported deactivated legacy wrappers also raise before evaluation.
After seed construction succeeds, a seed evaluation exception, invalid evaluation schema,
compiler prompt-validation failure, or hard-bound failure produces a rejected seed receipt with
no selection or proposal calls. In those cases the compiler returns a clone of the original module.

The in-memory receipt sequence retains accepted, dominated, duplicate, malformed, failed and
regressing attempts. Each receipt binds its predecessor, candidate/evaluation, benchmark digest,
and policy digest; the result hash binds the complete report. Earlier accepted receipts remain
historical even if their candidates leave the final Pareto front. Call `to_dict()` to export a
detached JSON-compatible report. The loop performs no journal file writes. The caller is
responsible for persisting reports in an authorized location when durable audit storage is needed.

Every report and receipt states `confers_authority=false`. These are development observations,
not authenticated V5 evidence or `CoevolutionStore` acceptance decisions. Evaluator metrics and
evidence references require independent host authentication. No record, receipt, Pareto selection,
or reflection text from this API grants scientific admission, training eligibility, or promotion.
Existing authoritative coevolution validation remains a separate process.

Python callbacks run in the host process. The host must isolate them externally from protected
answer keys, gold source contents, credentials, network, subprocesses, and unbounded execution.
The library's limits bound callback invocations; they cannot bound a callback's internal model
calls, memory use, or wall-clock time. Public snapshot validation is not operating-system isolation.

Verification: `tests/test_operational_evolution.py` covers immutable/hash-bound candidates,
deterministic replay and ties, mixed objective directions, explicit split rejection before
callbacks, budget accounting, validation failures, rejected feedback, snapshot mutation attempts,
and compiler prompt materialization. Existing DSPy and coevolution tests cover compatibility with
the separate legacy paths and authoritative store.
