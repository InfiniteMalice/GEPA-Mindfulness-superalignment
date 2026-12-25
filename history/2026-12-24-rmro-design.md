# RMRO implementation design

The permanent task specification is `docs/specs/rmro.md`; architecture and alternatives are in
`docs/adr/0029-recursive-meta-reward-optimizer.md`. The maintainer supplied detailed behavior
and authorized implementation, PR creation, comment resolution and merge. Implementation
choices below are engineering decisions within that scope, not additional empirical claims.

## Modules and interfaces

Use the package `evaluation/rmro/`. `records.py` extends `ImprovementRecord` with frozen exact
v1 records: `StudyProtocol`, `RewardHypothesis`, `RewardImplementation`, `SearchStrategy`,
`Intervention`, `Trial`, `Lesson`, `Comparison`, and explicit budget/objective/observation
records. Each has a semantic digest through `record_digest`. Reuse existing manifest and
evaluator types. A single protocol fixes source bindings, objective and cohort rosters,
resampling, budgets, seeds, all splits and confirmation reserve before generation.

`selection.py` reuses `estimate_paired` and existing Pareto logic for authenticated matched
observations, oriented intervals, anchor/parent non-inferiority and protected failure inventory.
Report per-coordinate effects and missingness; selection never writes promotion authority.
`strategy.py` validates ancestry and generates typed hypotheses/implementations; a deterministic
update adjusts operator counts and retry counts from admitted development evidence only.
All operators keep positive allocation, warm-up is equal, ties are lexical and bounds are fixed.

`finite.py` owns synthetic scenarios, a branching resettable environment, fixed policies,
observable events and independent oracle. `replay.py` performs matched interventions and
interactions. `abstraction.py` retains sources/purposes and reversible distinctions; proposed
lessons use existing learning-surface and skill lifecycle concepts for external admission.
`metrics.py` computes missingness-aware metacognitive readouts, reusing existing calibration
and PEO diagnostics where compatible. `experiments.py` defines separate five-arm comparisons
and matched ablations, with unsupported live slots retained explicitly.

`search.py` runs finite L0/L1/L2/L3 with complete costs, family partitions, frozen parent/child
comparisons, late-improver exploration and confirmation exclusion. `artifacts.py` owns bounded
exclusive JSON/JSONL output, private capture, public summary and resume integrity. It does not
replace research archive, memory or credit accounting. `__main__.py` exposes default-disabled
offline, validate, cpu, resume and report modes; no implicit host provider import from data.

`cpu.py` compiles supported reward operations into existing `RewardConfig` and uses only
`RLTrainingEngine` through an operator-supplied host binding. It checks enablement and admission
before model/dataset/output access. Test-only independent host authorization uses the existing
isolated fixture pattern. At least two legal effective reward configurations share initialization,
data, seed and update count, retain effective advantages and actual checkpoints and run a complete
development comparison and L3 update. `cards.py` adapts supported RMRO claim evidence directly
to the existing 20-field card builder and current review, without impersonating a suite.

## Delivery and review

Deliver focused sequential PRs: contracts/selection; finite environment/replay/abstraction;
recursive search/experiments; canonical CPU integration; artifacts/reporting/docs and end-to-end
qualification. Each contains its relevant tests and documentation. Later PRs may be stacked
until earlier review completes; merge in dependency order after all comments and CI are handled.
Run a builder check now and an independent code review for each implemented task and final
branch. Do not add another markdown issue tracker or invoke beads. The execution ledger is
ignored agent recovery state, not repository issue tracking.

## Decisions left to implementation

Names and signatures may be refined to match discovered owners; record changes in the plan.
Finite tasks use invented entities and authored public controls. No claims about real people,
internal reasoning, unobserved gradients, empirical transfer or constitutional scalar utility.
Declare unavailable rather than inventing evidence. The full original attachment remains the
acceptance source, including scenario and measurement details summarized in the task spec.
