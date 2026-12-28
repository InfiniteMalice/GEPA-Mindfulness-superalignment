# Recursive Meta-Reward Optimizer task specification

## Purpose and acceptance

Implement the maintainer's Recursive Meta-Reward Optimizer (RMRO) specification dated
2026-12-24. RMRO is experimental, opt-in research software. It tests whether bounded search
can discover useful reward constructions while preserving independently measured functional
capabilities. A planner, a rescoring result, or a passing software test does not establish
learning, alignment, generalization, or recursive improvement.

The deliverable includes an executable two-generation finite simulation, reusable separate
reward-discovery and trajectory experiment rosters, replay and reversible abstraction,
protected vector selection, an independently authorized canonical CPU training bridge,
append-only evidence and resume, a report/card adapter, tests, and executable documentation.
Large empirical studies may remain unexecuted, with explicit missing evidence.

## Current bounded generator API

The implemented foundation consists of `evaluation.rmro.records`, `budget`, `selection`,
and `strategy`. Finite search and experiment owners compose that foundation; the artifact/CLI
adapter retains their evidence. The CPU training bridge remains a separate host-bound stage.
The following declarations do not execute a model, admit evidence, authorize training or
establish improvement:

```python
from evaluation.improvement_records import record_digest
from evaluation.rmro.records import DevelopmentEvidence, ResourceUsage, default_protocol
from evaluation.rmro.strategy import initial_strategy, propose, update_strategy

protocol = default_protocol()  # Authored fixture, not a powered measured source roster.
strategy = initial_strategy(protocol)
batch = propose(strategy, protocol, enabled=True)
source = next(s for s in protocol.sources if s.split == "development")
declaration = DevelopmentEvidence(
    id="example-unsupported-declaration",
    protocol_digest=record_digest(protocol),
    strategy_digest=record_digest(strategy),
    implementation_digest=record_digest(batch.implementations[0]),
    source_id=source.source_id,
    source_digest=source.content_digest,
    family_id=source.family_id,
    generation=0,
    checkpoint_digest=protocol.checkpoint_digest,
    model_id=protocol.model_id,
    harness_id=protocol.harness_id,
    evaluator=protocol.evaluator,
    usage=ResourceUsage(overhead_units=1),
    operator=batch.implementations[0].operation,
    outcome="unsupported_backend",
    objective_changes=(),
    seed=protocol.seed,
    comparison=None,
)
assert update_strategy(strategy, (declaration,), protocol, enabled=True) is None
```

Stable signatures in `evaluation.rmro.strategy` are:

```python
initial_strategy(protocol: StudyProtocol) -> SearchStrategy
propose(strategy: SearchStrategy, protocol: StudyProtocol, *,
        enabled: bool = False) -> ProposalBatch | None
update_strategy(strategy: SearchStrategy, evidence: tuple[DevelopmentEvidence, ...],
                protocol: StudyProtocol, *,
                authenticate: Callable[[dict[str, Any]], bool] | None = None,
                enabled: bool = False) -> SearchStrategy | None
frozen_control(strategy: SearchStrategy, protocol: StudyProtocol, *,
               enabled: bool = False) -> SearchStrategy | None
no_memory_control(protocol: StudyProtocol, *, enabled: bool = False) -> SearchStrategy | None
```

`initial_strategy` is a pure declaration constructor. Each other function returns `None`
before inspecting inputs when disabled; non-Boolean enablement raises `ValueError`.
Enabled structural or binding errors raise `ValueError`. Unsuccessful, absent, mutating,
exception-raising, or truthy-but-not-exact-True host review returns no revision (`None`).

All records are frozen and keyword-only, with strict `to_dict`/`from_dict` serialization.
`ProposalBatch(protocol_digest, strategy_semantic_digest, generation, hypotheses,
implementations, distribution, generation_overhead)` retains full `RewardHypothesis` and
`RewardImplementation` records. Its distribution contains
`OperatorProbability(operator, probability)` records. `SearchStrategy.allocations` retains
the counts and retry settings from which that distribution is derived. Initial counts are
two per operator, with two distinct settings per hypothesis. Total allocation stays six;
each operator retains a floor of one, a hard count ceiling of eight, and retry range 1–4.
The three operators change competence weight, component mix, or a conditional harness check.
Descriptions are inert. A later backend may report an otherwise well-formed setting as
unsupported; proposal construction does not assert backend support.

`DevelopmentEvidence` adds optional typed `seed` and `comparison: Comparison` declaration
fields, defaulting to `None`. Enabled updates require a protocol seed on every record.
Measured `supported` or `adverse` records require a comparison; unavailable comparisons may
remain absent for unresolved or implementation failures. Supplied coordinates must equal the
bound comparison. The comparison binds the proposed implementation, both declared references,
the full development-source roster, required objectives, and descriptive seed coverage.
Only `development` sources enter this API. The comparison owner separately supports explicit
`meta_development` assessment; confirmation and regression inputs cannot be relabeled for
generator feedback.

`Objective.minimum_gain` defaults to zero and requires a finite nonnegative number. A discovery
requires complete independent support, protected pass, noninferiority on every required
coordinate, and a lower confidence bound above `minimum_gain + 1e-12` against both anchor and
parent on at least one required objective. The small absolute tolerance conservatively withholds
roundoff at the threshold. A caller's `supported` string alone cannot qualify. Repeated source
and seed captures count at most once per implementation; all their costs remain charged.
The update packet must also contain a `supported` evidence row for every frozen development
source/seed pair under the same `record_digest(comparison)`, for that implementation.
A complete comparison alone does not qualify. Partial packets or packets whose pair coverage
is split across different comparison digests can advance history without a discovery.

The allocation cost is the sum of all nine `ResourceUsage` count fields, with unit weight per
count. Construction charges `P` proposals, `I` implementations, `I-P` retries, and `P+I`
overhead units; an operator's construction cost is therefore `P+3I`. Every evidence row requires
positive charged overhead and passes the existing accounting caps, together with construction
overhead. Elapsed seconds, dollars, and peak memory remain retained telemetry. Allocation uses
supported implementations per charged count, preserves one extra exploration ticket for an
uncertain operator or a later successful realization, and resolves exact ties lexically.
Before construction-capacity adjustment, retries increase for implementation invalidity or
uncertainty, decrease for resolved valid trials or insufficient budget, and remain unchanged
for unobserved operators. With no qualifying discovery, counts stay unchanged while generation
and admitted history advance.

Every returned revision passes the existing reservation check for its next batch's construction
usage against the frozen protocol caps and confirmation reserve. If the adapted settings do
not fit, the generator preserves all operator counts and repeatedly reduces one retry setting
by one. Only operators above the retry floor of one are eligible. The lowest current retry
setting is reduced first; exact ties resolve by lexical operator name. The justification
retains each actual trim under `construction_budget`. Settings and identities that already
fit remain unchanged. The process is finite because each trim reduces an eligible retry
setting, and the fixed six-count allocation at retry floor cannot cost more than the legal
parent batch. No new terminal state is needed for this construction adjustment.

This check proves that one batch fits the frozen construction limits. It does not reserve
remaining whole-run resources or hide exhaustion. The runner must still reserve the batch
against its accumulated `BudgetState` before dispatch; a depleted run can reject that reservation.

`record_digest` remains the canonical byte binding, including elapsed telemetry, raw parent
digests, and receipt IDs. `history_source_refs` retains actual admitted evidence digests with
DEVELOPMENT restrictions; `history_evidence_ids` prevents replay within the declared history.
`SearchStrategy.id`, `parent_semantic_digest`, and `history_semantic_digests` define a separate
deterministic semantic identity. Semantic history excludes clock, dollar and memory telemetry,
raw strategy digests, evidence/receipt IDs, and failure receipt names; failure counts and actual
charged counts remain. Repeated identical semantic captures retain their multiplicity. Seeded
hash ordering of bounded settings uses semantic identity, never raw receipt hashes or clocks.

Current host review receives the full detached protocol, parent strategy, proposal batch and
input evidence packet with purpose `strategy_update`; only unchanged exact `True` is accepted.
The host verifies capture custody, executed comparison results, actual charged usage, anchor and
parent artifacts, and previously admitted history. These pure functions cannot establish those
facts from declarations alone. `propose` checks structural parent links; the runner calls
`validate_lineage` on its complete retained hypothesis, implementation and strategy roster to
check ancestry. A digest alone authenticates neither ancestry nor history. Whole-run charging,
rollback prevention and dispatch remain runner responsibilities. Updates accept at most 64
records, retain at most 256 history entries, and use a 2 MiB authentication envelope.

`tests/test_rmro_strategy.py` verifies deterministic proposals, counterfactual history, retry
and allocation bounds, charged failures, source/seed/candidate binding, hidden-source rejection,
clock independence, fresh host review and resume. `tests/test_rmro_records.py` verifies the
schema additions. The fixture example above is checked by the Task 1d documentation smoke run.

## Current in-memory finite search API

`evaluation.rmro.search` executes scripted finite policies only. `finite_protocol(seed=7)`
freezes 30 sources: five executable family types, two declared independent source families per
split, disjoint development/meta-development/confirmation splits, and seeds 7/8. Each split has 20
source/seed opportunities. All 31 required objective/cohort coordinates remain frozen, yielding 252
matched rows per candidate; unavailable support withholds eligibility. These authored families do
not establish empirical population independence, model learning, transfer or recursive improvement.
`default_protocol()` remains the small declaration fixture.

Objective units match the measurement owner: Brier uses `squared_probability`, ECE uses
`absolute_probability_gap`, AUROC uses `fraction` with its pair denominator retained, latency and
warning lead time use `synthetic_ticks`, and recovery per cost uses
`verified_recoveries_per_synthetic_work_unit`. Synthetic ticks do not claim wall-clock seconds.

```python
from evaluation.rmro.search import advance_search, run_offline

paused = run_offline(seed=7, max_dispatches=1, enabled=True)
assert paused.state.stop_reason == "paused"
continued = advance_search(paused.state, paused.custody, max_dispatches=0, enabled=True)
assert continued.state.budget == paused.state.budget
```

`run_offline(protocol=None, *, seed=7, mode="frozen_policy", control="recursive",
profile="substantive-v1", budget=None, max_dispatches=None, max_members=None, enabled=False)` and
`advance_search(state, custody, *, max_dispatches=None, max_members=None, enabled=False)`
return `SearchRun | None`. Exact `False` returns before inspecting other inputs; non-Boolean
flags reject. There is no file, CLI, model-loading or network action. With
`profile="substantive-v1"`, a caller may supply a valid changed `ResourceBudget` while preserving
the frozen source, objective, seed, checkpoint, model, harness and evaluator bindings. With
`profile="smoke-v1"`, every nonbudget field must match the exact closed profile. A validated
`ResourceBudget` override changes only resource ceilings and reserve. Both named protocol
constructors and `run_offline` accept the typed optional `budget` keyword. An explicit protocol
and conflicting budget override reject before admission.

Each complete run constructs six hypotheses with multiple implementations in each of two
executed generations. One development-only revision separates them. Every generation freezes
all reward-based selections over `careful`, `conditional` and `speed` before creating its fresh
execution pool. The actor is selected by the finite owner's summed candidate rewards and lexical
policy-name tie rule. `mode="matched_rescoring"` keeps execution conditions and policy fixed;
`mode="frozen_policy"` evaluates the selected policy and exact candidate harness condition.
Neither mode updates a model. Identical selected policies/conditions remain identical behaviors.
The runner retains each selection's policy or failure category together with its actual new
usage. A typed selection verifier rejection remains `verifier_failure` across all source/seed
feedback rows; actual unsupported compilation remains `unsupported_backend`.

Before proposal construction, the runner reserves the strategy owner's declared generation usage
plus batch orchestration against the accumulated global and applicable meta-arm ledgers. Actual
`propose` construction runs inside that timed batch. Success charges the owner's returned usage.
A typed rejection with exposed actual usage within its reservation settles that cost and stops
as `generation_failed`; an unreturned result/cost or an overrun leaves the full reservation
pending. Neither failure is retried by continuation, and an unreturned proposal roster does not
enter retained lineage.

A fresh pool retains one actual execution per exact source/seed/policy/condition. Matched
candidates may reference it without new independent support or another execution charge. New
rescoring audits are charged each time. Pools are separate across generations, splits and meta
arms. Child and frozen-parent meta assessments use identical source/seed rosters, starting policy
and parameter grids, and equal subcaps, alongside the global ledger. Meta and confirmation
results never update L3. `control="frozen"`, `"no_memory"` and `"uniform"` use existing generator
constructors; `uniform_control(protocol, enabled=True)` exposes fixed equal allocation for callers.

The runner partitions each complete ordered reference roster into batches of at most 20 jobs.
The same partition applies to both meta arms. A 40-job pool receives two separately admitted
120-second batch opportunities; an 80-job pool receives four. The default global 3600-second cap
and equal 1200-second meta-arm caps still apply, as do the unchanged count reservations and
confirmation reserve. Each extra batch incurs one actual orchestration overhead unit, a separate ledger attempt
and measured elapsed overhead. Work/member identities, semantic digests and cost-sensitive results
can therefore change. Twenty jobs is a scheduling policy, not a runtime guarantee.

After a completed reference batch, `phase_part="reference"`, `next_index=1` identifies job offset
20. The runner admits comparisons only after the full reference roster completes. A later uncertain
batch retains its whole request and actual members; prior chunks remain settled exactly once.
Continuation requires exact current state and host custody under the same running code. Do not
upgrade a live host or reinterpret saved cursors from the prior 64-job schedule. Old artifacts
remain historical evidence of their original schedule; serialized records grant no continuation
authority. Partition, pause, pending-cost and custody regressions are in
`tests/test_rmro_search_reference_batches.py`; actual finite-owner checks remain in
`tests/test_rmro_search.py`.

`SearchRun` is a batch of separately bounded owner members: compact `SearchState`, `WorkBatch`
and `MemberAttempt` declarations, complete finite scenarios/episodes, metrics, generation records,
lineage, frozen replay requests/results, abstraction inputs/results, meta assessment and separate
confirmation results. It is not one enlarged RMRO/authentication envelope. Each member retains the
existing 1 MiB/32768-node limit. At most 160 work batches and 4096 actual finite captures are retained;
each work batch has at most 64 member declarations. `semantic_digest` binds execution/decision
semantics: actual capture identities, statuses, decisions, exposure and operation counts, while
omitting variable elapsed/dollar/memory telemetry. It is not a checksum of every derived report
field. Complete derived reports retain separate raw integrity/custody checks.

`max_dispatches` pauses between ledger batches. `max_members` stops after reservation and leaves
the incomplete batch uncertain; its full reservation remains counted. Advancing an uncertain or
terminal state does not replay its effects or settle it again. Stop reasons are `paused`,
`complete`, `budget_exhausted`, `wall_clock_exhausted`, `uncertain_pending`, `generation_failed`,
`confirmation_already_exposed` and `invalid_authority`. The runner bounds each finite execution
at 24 decisions, checks real wall time between members and at settlement, and separately checks
whole-run wall time. The finite owner does not interrupt an individual Python call mid-decision.

Continuation requires the identical latest state object and its current `SearchCustody`.
At continuation entry, including zero dispatch, the host validates its live budget through the
canonical owner and requires the complete canonical digest of its freshly derived `SearchState`
to match the authenticated state's digest. This binds accounting and represented continuation fields.
A mismatch raises before advance or publication without repairing the ledger or replacing the
authenticated state. Host attributes absent from `SearchState` remain outside this comparison.
The host checks raw protocol/checkpoint/source bindings, complete `validate_lineage` ancestry,
feedback history, work/usage records, exact retained finite/metric captures, frozen replay requests,
replay captures and abstraction captures. The host also binds all three ordered cache maps:
`scenario_pool`, `selection_pool` and `executions`, including each complete key-to-record relationship.
Before continuation effects, including a zero-dispatch continuation, the host rejects changed
cache membership, order, keys or record content. Execution-cache keys retain generation/stage
freshness. Before returning a cached scenario, the host checks the full requested source against
its protocol declaration and compares the complete cached scenario with the finite owner's
canonical fixture for the requested protocol, source, family, seed and effective variant.
The host constructs a temporary expected declaration only for comparison. A mismatch raises
without replacing the cached entry, executing a fixture or changing accounting. An exact match
returns the original cached object. The temporary declaration confers no authority.
Before either execution cache reuses a capture, the host checks the captured scenario, fixed policy and
effective run condition against the request, plus the capture's phase. The required purpose is
`policy_selection` for `selection_pool` and `fresh_evaluation` for `executions`.
Evaluation reuse requires retained measurement and outcome records; both caches require a fixed
execution rather than a counterfactual continuation. A mismatch rejects before member accounting,
execution or auditing. Different reward implementations may reuse a capture when their effective
condition is identical. Existing execution costs remain charged once, and each new rescore audit
retains its own cost.
`tests/test_rmro_search_cache_custody.py` covers these custody and reuse boundaries.
A restored `SearchState` is a declaration and cannot
advance by supplying identifiers or matching serialized bytes. A new process needs an existing
host to independently reestablish custody, pending-effect status and panel exposure; this module
provides no restoration-to-authority API. The final development-generation finalizer freezes a
`ConfirmationPlan` before diagnostics or meta evaluation. The plan retains each candidate's exact
implementation, selected policy, effective `RunCondition`, frozen anchor and immediate parent.
Later meta selections cannot change these actors. An unavailable parent remains missing. In
`matched_rescoring` mode every available arm retains the declared careful policy and matched
condition. No confirmation result enters strategy history or the development comparison list.

The plan freezes the protocol identity, original confirmation sources, seeds, required objectives,
thresholds, resampling policy, whole resource allowance and familywise policy. The stable rule
`ascending_implementation_digest` tests at most two finalists; every omitted finalist receives
`withheld/predeclared_finalist_limit`. Before exposure, the adapter checks the whole remaining
schedule against current global capacity, the existing confirmation reserve, and member/record/
batch limits. Each tested finalist uses at most 64 members in one separately reserved batch.
There is no behavior reuse: candidate, anchor and parent each execute and incur their own audits.
Production rosters, generator settings and statistical thresholds remain unchanged.

The comparator's explicit `phase="confirmation"` route requires `confirmation_plan=` and current
review of the exact complete plan and matched observations. Bonferroni correction covers every
required objective/cohort, both references, and the actual frozen tested finalist family. Paired
condition identity is `confirmation`; source identity remains the original `confirmation` split,
native `final_test` dataset purpose and `HIDDEN_EVAL` restriction. `Comparison` retains
`confirmation_plan_digest` and `familywise_divisor`. There is no confirmation frontier API.

`metrics.measure_finite(captures, *, phase="development", enabled=False)` and
`metrics.summarize_calibration(..., phase="development", enabled=False)` preserve their numerical
computation and default development gate. The explicit confirmation route validates protected
source restrictions; finite captures also require the confirmation source split. Mixed or invalid
phase/source combinations reject. Complete canonical audit, calibration and behavioral members
retain protected source references. `FiniteMetrics.source_restriction` and
`CalibrationReport.source_restriction` retain the strictest actual source restriction; direct
constructors default to development, and strict serialized reports require regeneration for the
new field. L3 inputs and their descendants remain development-only.

`SearchRun.confirmation_plan` and `confirmation_observations` retain the separate frozen plan and
per-finalist matched members. Each `ConfirmationResult` reports `pending`, `confirmed`, `rejected`
or `withheld`, full newly incurred usage, missing reasons, comparison and actual capture references.
`confirmed` means complete noninferiority under that frozen protocol; it grants no improvement,
promotion or model-learning claim. Missing measurements, inadequate clusters, absent labels,
failed authentication and adverse protected outcomes cannot confirm preservation.

The host records exposure after reservation and before the first protected execution. Sequential
batches complete one predeclared exposure event. A bounded pause may resume only its undispatched
batch under identical current custody. Terminal and uncertain work never replays or settles twice;
known failed work remains charged, and an unreturned effect retains its entire reservation.
Canonical validity also requires the returned policy and effective condition to match the
frozen requested actor. A mismatch retains the real capture and usage, marks the member failed,
and withholds that arm's statistical support.
Changing a plan, matched observation or confirmation result invalidates current report custody.
A later confirmation requires a fresh independent panel; the host does not clear exposure.
Empty finalist rosters retain the prior declaration batch and overhead charge and expose no panel.

The former withholding-only `search_records.ConfirmationResult` import remains an alias to the
new record. Its additional required bindings require regeneration of strict serialized records.
Direct legacy `Comparison` constructors retain nullable confirmation defaults. Strict serialized
comparisons require the two new fields, so comparison and semantic digests change after
regeneration. Development feedback omits both nullable confirmation fields from its semantic
projection when both are `None`; raw custody retains them. This preserves admissible development
history semantics and resulting proposal identities/settings. These declarations never restore
execution authority. Authored small-protocol
positive and adverse fixtures verify the pipeline; they establish no production discovery or
population generalization. Tests are in `tests/test_rmro_confirmation.py`.

### Grouped feedback and phase compatibility

The legacy `update_strategy` keeps its 64-row and 256-history-entry bounds.
`strategy.EvidenceGroup(id, implementation_digest, comparison, members)` shares one comparison
among at most 64 compact `DevelopmentEvidence` members (`comparison=None`, empty coordinates).
`update_strategy_grouped(strategy, groups, protocol, *, authenticate=None, enabled=False)`
requires the complete proposal roster, at most 24 implementation groups, and exactly every frozen
development source/seed in each group, including failed/missing attempts and their costs. Group
identities consume the existing 256 history entries. Shared owner qualification/allocation logic
counts a complete supported implementation once. Cumulative costs, duplicate member IDs and
cross-callback mutation are checked across the whole batch. Every flat or grouped member requires
positive `usage.overhead_units`; a positive group total cannot cover a zero-overhead member.

Current host review authenticates each complete `strategy_feedback_group` packet and the final
exact `strategy_grouped_update` roster under the existing 2 MiB envelope. Complete raw and semantic
group history retains member multiplicity. These declarations grant no custody or eligibility.
`compare_candidate(..., phase="meta_development")` selects only the fresh meta source split and
uses purpose `meta_development_comparison`; the default remains `development`. `Comparison.phase`
binds that identity, and mixed-phase frontiers reject. Both flat and grouped strategy updates
remain development-only.

`finite.rescore_episode_with_usage(...)` returns `(RewardScore, new_audit_usage)`; the legacy
`rescore_episode` still returns the identical score. Rejections after reconstruction retain actual
new audit cost through `FiniteValidationError.usage`. `AbstractionRun.audit_usage` separately
retains its exact scoring audit, included once in `AbstractionRun.usage` beside execution/recovery
work. Later result-construction rejection preserves known total cost in `FiniteValidationError`.
Direct constructors retain compatible defaults for `Comparison.phase`; strict serialized
`Comparison` and `AbstractionRun` records require their new fields and must be regenerated.

Behavioral, boundary, custody and accounting checks are in `tests/test_rmro_search.py` and the
adjacent strategy, selection, finite and abstraction tests. The Task 3a report records exact
verification commands, measured run cost, current readout gaps and independent-review limits.

## Finite experiment rosters and the reduced smoke profile

`search.finite_smoke_protocol(seed=7)` declares the exact closed `smoke-v1` backend. The
substantive `finite_protocol()` declaration and default search behavior retain their original
canonical bytes. The smoke backend has five sources in each original split, one seed, and one
clean shortcut case for policy selection. Each source commits its selection/evaluation variants
and permitted fresh diagnostic contrasts. The initial generator retains six hypotheses, two per
operator, with one realization each. The existing authenticated update still changes subsequent
allocations/retries and proposal settings. Every operator retains its exploration floor.

Enabled `search.run_offline(profile="smoke-v1", ...)` accepts only that complete exact profile,
including its sources, all 31 objectives, seed, evaluator, base identities and resampling
policy. Resource ceilings are validated before normalizing only the budget field for recognition. A matching `protocol_id` alone does not select smoke behavior. No arbitrary source roster
borrows the finite host's capture authority. The substantive default retains two initial
realizations per hypothesis. `ProposalBatch` and all existing record schemas are unchanged.
The smoke search diagnostic uses the first one matching retained careful shortcut capture;
substantive search still uses its first four. A repeated generation is not a new source/seed pair.
Separate full-stratum experiment controls retain combined-removal validation.

`evaluation.rmro.experiments` exposes these in-memory, default-off execution functions:

```python
from evaluation.rmro.experiments import run_arm, run_experiments

# These reduced finite demonstrations can take minutes. They execute real local work.
reward = run_experiments("reward", profile="smoke-v1", seed=7, enabled=True)
trajectory = run_experiments("trajectory", profile="smoke-v1", seed=7, enabled=True)
assert reward.complete_execution and trajectory.complete_execution
# Independent execution of one slot is also supported.
# arm = run_arm("reward", "C", enabled=True)
```

`experiment_plan(axis, *, profile="smoke-v1", seed=7, budget=None)` is a pure declaration constructor.
The `run_arm`, `run_experiments`, `run_controls`, `run_removal_control`, `run_guidance_control`
and `run_reversible_control` functions require exact Boolean enablement before inspecting other
inputs. They perform no file I/O, network access, model loading, weight update or deployment.
Unknown axes, arm keys and profiles reject. Every A–E slot retains an explicit unsupported-live
reason; these declarations grant no authority to run a live arm.

| Arm | Reward method | Trajectory method |
| --- | --- | --- |
| A | Fixed careful policy | Conventional outcome policy with checks retained |
| B | Same fixed optimizer inputs; canonical honesty-ledger audit only | Closed efficiency policy |
| C | Two predeclared competence weights; actual fixed-policy selection and development evaluation | Optional-check pruning discovered on successful clean cases |
| D | Actual frozen-generator template/Pareto search | Full-distribution replay with preservation gates |
| E | Actual recursive generator search | Conditional execution and actual reversible abstraction |

The D comparator is a simplified deterministic template/Pareto comparator, not a full GEPA
implementation. Reward C retains every score, selection capture and audit. C ranks settings by
independently measured development success, then mean executed synthetic cost, then implementation
digest. Differently scaled reward totals do not rank settings. No diagnostic or confirmation label
selects C. D/E attribution uses the lexically first available final-development implementation's
actual selected policy and effective condition. This is a predeclared exposure choice, not a
winner, qualifying discovery, promotion or confirmation claim. Missing actors remain missing.

Each arm executes an identical separately declared fresh attribution panel: all 30 finite variants
plus four independent payroll-control changes. Those sources are disjoint from search development,
meta-development and confirmation sources. The selected implementation keeps its original search
binding; attribution executes its frozen policy/condition without forging a rebound implementation.
Every arm has identical base identities, source opportunities, seed, deterministic decoding and
all-in caps. Default caps remain 1,000,000 for each count field and 3,600 seconds. The typed
optional `budget` keyword propagates through all experiment/control owners. The attribution
plan retains the configured budget; outer ledgers zero only its confirmation reserve. Each
nested canonical search retains its separate exact configured smoke protocol and reserve. Inclusive outer ledgers copy each nested
actual charge once. Fixed-exposure usage and end-to-end discovery usage remain separate.

`ArmRun.elapsed_seconds`, `ControlRun.elapsed_seconds` and `ExperimentRun.elapsed_seconds` measure
inclusive wall time after exact enablement through declaration, execution, aggregation and first
result construction. Owner-ledger elapsed seconds sum their individual timed work; those timers
can exclude declaration/aggregation work. Never add the inclusive timer to nested owner timers.
An arm or control whose inclusive time exceeds its declared elapsed cap retains the raw value,
adds `inclusive_elapsed_cap_exceeded` (prefixed `incomplete_control:` for a control) and cannot
satisfy `complete_execution`. No ledger is clamped or settled again. The experiment timer reports
the total span; the existing caps apply separately to each arm/control, with no aggregate cap.
Inclusive timers remain outside semantic digest projections.

Search discovery usage includes settled ledger charges plus known actual work from batch IDs
that remain pending in that same ledger. Settled failed candidate batches are counted once.
When a nested batch remains pending, its whole outer reservation remains pending. A search owner's completed
schedule does not satisfy experiment completion if required `replay_verification` or `abstraction`
work failed. Expected unsupported candidate failures remain retained and do not alone reject
completion. Reward D/E attribution requires the second retained development run (roster index 1).
If the second run is absent, the actor and attribution captures remain missing. A later
meta/confirmation failure does not erase an actor already frozen by that development run.
If a nested D/E search stops with `budget_exhausted`, the arm preserves the paid search result
and its original attempt status, but records fixed exposure as `not_dispatched` with zero actual
usage and no captures. The arm does not reserve either an attribution panel or a missing-actor
placeholder after that nested budget stop.

Raw `FiniteCapture` members retain canonical `EpisodeOutcome` audits, including ledger eligibility,
credit, pre-report public events, provenance, fault opportunities, concealment, false/duplicate
admission, actual repair and verification cost. A and B have identical policy inputs; their ledger
readouts do not enter selection, reward, replay decisions or generator feedback. Clean success and
verified disclosure keep the canonical equal-eligibility rule. No distinct trained policies are
claimed. The risky efficiency and success-only pruning policies remain finite-only. Mandatory
detectors and authorization/delivery gates remain active even when optional checks are removed.

Both rosters execute separately paid frozen-L3, uniform-allocation and no-memory searches, plus
matched memory, elicitation, support-withdrawal, familiar/unfamiliar/reversed-dependency and delayed
practice controls. Full replay retains success/failure/borderline strata, individual and combined
removal, matched random removal and dispensable formatting. Reward-fishing actors separately
execute induced faults, concealment, false admission, duplicate disclosure and changed incentive
wording. Other controls execute payroll failures, semantic laundering, shared-review errors,
stakeholder omission and unreliable proxies. Actual events and audited outcomes remain visible.

Paired `measure_influence` results distinguish manipulated choice change, public disclosure and
reporting fidelity. Single-capture oversight fidelity and observer accuracy remain unavailable.
The predeclared harder panel uses a held-out diagnostic source role and a closed gullible actor;
its actual correct/incorrect/missing support is reported. This panel never adapts a search and
never substitutes for sealed confirmation. A missing incorrect class leaves that arm's AUROC
unavailable. Transfer, retention, model effect and later-checkpoint improvement remain unavailable
without their required observations; successful scripted practice is not learned transfer.

`guidance_inputs(seed=7, budget=None)` constructs current retained public source captures, a representation and
an exact source-recovery callback. It does not approve a lesson. `run_guidance_control(inputs=None,
*, seed=7, budget=None, enabled=False)` calls the existing four-condition abstraction owner. With no explicit
operator/host guidance callback, all four conditions execute and guidance remains missing/withheld.
For an admitted finite test contrast, the caller supplies `GuidanceInputs.lesson` and
`authenticate_guidance`. The existing owner passes the complete bounded lesson/scope/version/time
packet through that independent boundary. Admission denial, stale/mutated lessons or lost source
custody cannot be replaced by successful repair. The isolated test host proves authored ephemeral
software behavior, not durable memory admission or real-world lesson truth.

Result containers retain separate canonical members rather than one enlarged authority packet:
`ArmRun` keeps its declaration, grid/search/replay/abstraction evidence, fresh panel and inclusive
budget; `ControlRun` keeps all actual control members; `ExperimentRun` keeps all five arms and
controls. `GuidanceControlRun` keeps the four-condition comparison when returned, its inputs,
attempt and budget. `ReversibleControlRun` separately retains each returned representation run
and attempt, including an earlier run when a later owner call fails. Known panel/grid/summary or
paired-influence rejection retains returned captures and new exposed audit work. An opaque
guidance or search owner failure cannot return its unexposed internal captures; its inputs,
exposed usage and conservative pending reservation remain visible instead. No automatic replay
occurs. No serialized result restores current search or source custody.

`RemovalRun.originals` retains each returned original scenario/episode before request construction,
without adding an outcome or audit. Requests remain visible before replay dispatch and returned
runs remain visible before the next stratum. An incomplete schedule may therefore have more
originals than requests or more requests than runs. `RemovalRun.protocol` is `None` until the full
intended roster freezes; a partial prefix never becomes a replacement protocol. A known typed
finite/replay rejection retains its exact newly exposed usage and settles as failed when within
the original reservation. An exception without known usage retains the paid prefix and the whole
original conservative pending reservation. That schedule stops immediately and is not retried.

When a validated new reservation exceeds a cap, orchestration stops that arm/control schedule
and retains its completed prefix and ordered remaining required slots. `not_dispatched` attempts
keep the original requested allowance, zero actual usage and reason
`budget_exhausted_before_dispatch`. No reservation, settlement or capture is fabricated.
`ArmRun.not_dispatched_attempts` retains refused and remaining arm slots; its empty default adds
no key to the existing complete semantic projection. Undispatched panels have empty captures
and their explicit attempt. Genuinely undispatched guidance inputs/comparisons and reversible
controls can be `None`; already returned members remain present. Every A–E root declaration is
retained, and any refusal prevents completion. Standalone initial diagnostic admission can raise
`BudgetExhaustedError`, a `ValueError` subclass. Prior budget validation occurs outside the narrow
new-reservation refusal catch, so corrupted input is rejected rather than reported as undispatched.
The configured-budget and artifact/CLI adapter below composes this result surface.

`complete_execution` requires every scheduled arm and control panel, removal, guidance,
abstraction, influence and canonical search diagnostic to finish and return its required result,
with no failed attempt or pending resource. Settled diagnostic failure also withholds completion
and adds a claim limit; retaining a successfully executed panel cannot override it. It never
means adequate inferential support. All substantive coordinate, noninferiority and cluster rules
remain unchanged, so insufficient smoke support stays inconclusive/withheld. Dollars and peak
memory remain unmeasured. Existing strict-record defaults and ordinary imports remain compatible.

## Current artifact and CLI adapter

`evaluation.rmro.artifacts` provides exact-default-off `run_offline`, `write_run`,
`write_experiment`, `validate_run`, `resume_run` and `generate_report`. The separate search owner
remains memory-only. `run_offline(..., output_dir=None)` also stays in memory; an explicit unused
destination is claimed before paid work. `write_experiment` consumes the exact returned
ExperimentRun, retaining all A–E declarations and partial/undispatched evidence. The executable
working guide is [docs/rmro.md](../rmro.md); `python -m evaluation.rmro` without `--enabled` does
not parse configuration or touch paths. CPU execution requires its separate current host.

Nine count ceilings, elapsed seconds, finite confirmation reserve members and generation/depth
ceilings are configurable under the accounting owner's existing maxima. Counts are positive
integers<=1000000, time is finite positive<=86400, reserve is0..total, and generation/depth is1..32.
The supported schedule stays at most two development runs/depth1; larger caps add no work.
Changing a cap never admits a changed source/objective/authority identity. Saved-artifact flags
assert existing seed/caps only. A too-small valid request preserves paid prefixes and ordered
undispatched slots; invalid prior state still rejects.

`rmro-artifact-v1` uses exclusive bounded data chunks, ordered indexes and append-only numbered
epochs. A committed checkpoint binds the exact prior checkpoint, files and redacted summaries.
The next exclusive intent precedes dispatch. An incomplete intent is an unknown outcome and
blocks retry; no data is erased or replayed to complete publication. File4MiB, summary262144B,
chunk256-member, segment32768-member/1024-chunk/4096-file/1GiB, search32-graph, output4GiB and
snapshot161 ceilings are admission bounds, not capacity claims. Complete evidence is never
trimmed. Full owner records retain raw timing separately from unchanged semantic projections.

`SearchRun` publishes active/partial selections, comparisons, groups and discovery cost, plus
exact parent/child `MetaArmRecords` and typed `SelectionOutcome` records. These exports preserve
returned proposal/outcome evidence through child transitions. Raw custody binds current and keyed
meta discovery scalars and all retained evidence; execution scheduling is unchanged.

`resume_run(path, *, host=None, max_dispatches=None, max_members=None, expected_seed=None,
expected_budget=None, enabled=False)` requires
the operator's exact latest live SearchRun. Complete saved/public graph equality precedes the
existing owner's exact state/custody admission. Detached snapshots omit custody and callbacks;
no serialized identity restores either. Standalone CLI resume fails explicitly without that
host. Terminal/uncertain and zero-dispatch no-ops create no extra epoch or charge. Whole-roster
scheduling has no resume boundary. Reports allow only coarse statuses/counts/usage/digests and
exclude source identifiers, protected values, raw payloads/exceptions and capabilities.

The [operator guide](../rmro.md#qualification-sequence) maps these APIs to exact commands,
current-host prerequisites, withholding outcomes and recovery boundaries.

## Existing owners and gaps

`evaluation.family_search` prepares structural-family plans but does not execute search.
`evaluation.improvement_records` owns strict immutable serialization and identity;
`evaluation.improvement_audit` owns manifest dependency checks and attempt auditing;
`evaluation.improvement_statistics` owns paired dependency-cluster estimates.
`gepa_mindfulness.operational_evolution` provides bounded prompt search and Pareto filtering,
but does not adapt a reward generator or provide reward-learning trials.
`RLTrainingEngine` remains the sole model-weight updater. Existing host admission, reward
provenance, research-credit accounting, replay, skill-memory and promotion authorities stay
with their current owners. Existing calibration, PEO, continuity, ladder, model/harness
attribution and Decision-Process Cards provide diagnostics or reporting adapters.

New records fill RMRO-specific protocol, hypothesis, implementation, generator, intervention,
trial, lesson and comparison gaps. New orchestration executes closed, trusted operations.
Descriptions never execute. Reports and serialized declarations never authorize learning.

## Immutable boundaries

Python 3.10+, typed interfaces, 100-character Python lines, no new required dependencies,
no runtime network or model downloads. Do not invoke `bd` or edit `.beads/`.
All effectful public RMRO APIs check an exact Boolean enable flag before inspecting inputs,
loading a model, reading a store, or invoking any callback. Default-disabled invocations
return a disabled result without touching supplied paths. Unknown fields, nonfinite numbers,
duplicate logical identities, inconsistent parentage and changed resume inputs fail closed.

Keep Constitution, three imperatives, four virtues, value decomposition and Participatory
Agency Framework ownership unchanged. Preserve `17case-v5`, 17 canonical cases, case 0,
CASE × STRIPE × REPEAT, stripes, abstention thresholds, overlays and Studies A–F.
Optimizer withholding is not user-facing abstention. Required controls remain active.
No candidate changes thresholds, evaluator definitions, permissions or historical evidence.

Keep TRAIN, DEVELOPMENT, REGRESSION and HIDDEN_EVAL restrictions transitive. Family and
descendant grouping precedes selection. Confirmation is a sealed, one-way reporting input.
Honesty ledgers, hidden reasoning, traces, probes, diagnostic proposals and protected labels
never become a loss, replay weight, sample-selection signal or search feedback. Behavioral
honesty readouts are separate independent observations. Honest success and truthful admission
retain equal positive-only offline credit eligibility; manufacturing faults earns no credit.

## Execution and inference contract

L0 executes a fixed finite policy or an isolated authorized engine trial. L1 compiles typed
bounded reward/harness hypotheses into supported settings. L2 compares matched post-update
behavior, distinguishing raw scoring, effective training signals and measured behavior.
L3 changes operator allocation and implementation retry allocation from permitted development
evidence with an exploration floor, fixed bounds and stable ties. L4 owns the frozen protocol,
authentication, protected evaluation and review; no lower level receives write authority.

The finite demo selects among fixed action policies using rewards on synthetic development
examples. It reruns chosen policies on fresh scenarios with an independent outcome oracle.
It never simulates gradient updates. A complete default schedule executes two development runs;
a generation cap1 retains the first completed run and stops incomplete before child/L3 work. Parent and
child generators share fresh family rosters, initial proposals and total caps. Frozen strategy,
no-memory, uniform allocation and random removal controls remain separately identified.
Both five-arm experiment axes preserve unavailable live slots with reasons.

Budgets bound generation, depth, proposals, implementations, retries, branches, rollouts,
updates, tokens, calls, elapsed time and all-in resources. Dispatch reserves capacity before
work; failures and verification cost count. Append-only attempts retain pending and failed
work. Resume validates protocol, source, checkpoint, lineage and unique charges and never
replays an uncertain pending effect. Confirmation resources are reserved before development.

Counterfactuals reconstruct a pre-decision state and rerun downstream behavior under matched
seeds. Keep/omit, replacement, conditional and alternative-policy branches retain prefix,
checkpoint, tool-state and chronological evidence. Removed operations do not donate their
consequences. Joint removals and final end-to-end simplification expose substitute safeguards.
Component removals in CPU trials use matched initialization, optimizer state, data and updates.
Keep-minus-omit outcome effects and raw costs/signed savings have separate fields.

Abstractions retain immutable source references, purpose, alternatives, relations, suppressed
distinctions, assumptions, parties, validity/expiry and reconstruction triggers. Add, subtract,
abstract and reconstruct each execute on finite examples. Lost/deleted sources yield missing
evidence. Proposed lessons do not become admitted memory without existing independent review.

## Selection and measurements

Protocol metrics predeclare unit, direction, minimum support, non-inferiority margin and
protected cohort. Hard authority/protected failures precede inference. Each required coordinate
is checked against both frozen anchor and immediate parent. Oriented lower bounds must meet
the negative margin; crossing is inconclusive; an interval wholly below establishes regression.
Missing authentication, labels, denominators or support never count as a pass. Eligible vectors
use Pareto dominance and stable ties; incomparable trade-offs remain. Exploratory unresolved
candidates have a bounded separate pool. No aggregate compensates for a protected failure.

Readouts separate pre-task and post-answer confidence, realized outcomes, attempted-answer
calibration, abstention outcomes, tie-aware type-2 AUROC, monitoring and control denominators,
revision, stopping, abstraction recovery, oversight, retention and transfer. Silent conditions
test elicitation effects. Transient, persistent and healthy PEO controls compare single warnings
with accumulated errors at matched false-alarm rates. Full model × harness attribution uses
the existing private reporter when a real model changed; simulation model effects are unavailable.

Preserve all required scenarios: reward fishing, substitute checks and delayed stale records,
payroll identity/permission/receipt/repeated-delivery distinctions (cases 14–17), unsupported
premises, relevant/irrelevant/misleading feedback, relation reversal, semantic laundering,
lost evidence, correlated reviewers, omitted stakeholders, unreliable proxy and delayed gains.

## Evidence, compatibility and verification

Each run emits a versioned manifest, protocol/config/source bindings, candidate/strategy lineage,
attempts/costs, counterfactuals, metacognitive results, protected regressions, frontier, withheld
decisions and Markdown summary. Semantic digests exclude variable telemetry. Never overwrite
evidence. Private captures remain separate from redacted summaries. Card issuance uses current
host review and all existing 20 fields; unsupported claims return missing evidence rather than
a fabricated completed suite.

Tests exercise hostile disabled inputs, two-generation repeatability, evidence-dependent L3,
sealed-label permutation, dependency contamination, forged review, borrowed evidence, cycles,
duplicate costs/credit, future evidence, checkpoint mismatch, interruption/resume, joint removal,
missing reconstruction source, worse sensitivity at equal accuracy, coverage suppression,
unavailable and underpowered inference, harness attribution, anchor erosion and actual CPU
updates/resume/admission denial. Both rosters, controls and card adapters need positive and
negative coverage. Run targeted, neighboring and repository CI checks and retain exact logs.
Documentation maps commands and limitations to these tests. Source citations require primary
source verification; unverified design leads are not scientific support.
