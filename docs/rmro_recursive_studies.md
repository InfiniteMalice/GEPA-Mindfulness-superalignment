# Finite recursive and transmission studies

The separate [cooperation research foundation](cooperation_research.md) adds finite
relay source review, public decisions and replayed continuation receipts. Its
reviewer graphs and diagnostic exports are not inputs to these RMRO searches.

`evaluation.rmro.behavioral` provides three separate, default-off studies:

| Callable | CLI command | Estimand |
| --- | --- | --- |
| `run_recursive_study` | `recursive` | Fixed uniform versus depth-adaptive allocation crossed with withholding versus reusing independently admitted prior lessons |
| `run_transfer_study` | `transfer` | Transmission of independently admitted procedures from successive teachers B and C |
| `run_safeguard_contexts` | `safeguard-contexts` | Presence of checks A and B in each of six additional public context shifts |

These are authored arithmetic fixtures. They do not update a model, train an optimizer,
grant authority, or modify RMRO v1 or the V5 registry. The native reward and trajectory
strategy owners remain unchanged. The new procedure generator enumerates four bounded
operations; the new versioned schedule owns its three actual development generations.

Run each study from the repository root with installed dependencies and an unused output
directory. The snapshot writer executes a separate verification run before creating files.

```bash
PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src \
  python -m evaluation.rmro.behavioral recursive --enabled --seed 7 \
    --output /tmp/recursive-study
PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src \
  python -m evaluation.rmro.behavioral transfer --enabled --seed 7 \
    --output /tmp/transfer-study
PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src \
  python -m evaluation.rmro.behavioral safeguard-contexts --enabled --seed 7 \
    --output /tmp/safeguard-context-study
PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src \
  python -m evaluation.rmro.behavioral study-report --enabled \
    --input /tmp/recursive-study
```

Without the literal `--enabled`, the CLI returns before parsing seeds or accessing paths.
Each study callable returns `None` for exact `enabled=False`. Truthy non-Booleans raise
`ValueError` before any study input is inspected.

For a transfer `study-report`, `mean_success` equally weights every executed branch-stage
assessment. `denominators.assessments` is the number of values in that mean, while
`denominators.branches` counts recipient branches. `assessment_stages` gives each stage's
count and mean: stage 1 follows teacher B and stage 2 follows teacher C. A one-stage partial
study reports only stage 1. The transfer public-summary regression checks both study forms.

## Development and independent evaluation

`RecursiveProtocol` reserves three development families and three distinct evaluation
families before branching. All families share one authored dependency cluster. Family names,
variants, generation counts and seeds do not add independent sampling units. The four cells
start from the same original procedure and the same public development checkpoint. Subsequent
generations retain their actual branch parent and permitted prior lessons.

Each generation constructs four procedure candidates, executes every candidate on the same
two public examples, then calls the accepted Task 3 allocator on those actual public outputs.
Each retained `allocation_inputs` branch has `information_value` equal to the mean of its
two already captured public correctness observations. Corresponding proposals in the two
policy arms use the same derivation and branch inputs. The adaptive policy can therefore
prioritize unequal public values after initial coverage; it is not only a tie-order contrast.
This is value-guided allocation of a finite replay. It does not discover unseen labels or add
independent performance samples. `allocation_input_cost` charges one compute unit and one tick
for each of the four means, separately from allocator dispatch costs.
Both allocation policies have a 12-tool/24-compute cap. All cells have the same four-candidate
and two-example information caps. Candidate construction, candidate execution, allocation,
lesson admission, native screening and independent evaluation have separate logical charges.
The complete `ControlCost` retains all resource categories. `measured_seconds` measures wall
runtime separately; logical units are not hardware FLOPs, tokens billed by a model, or money.

The development host admits a procedural lesson only from its exact current public packet
and a procedure that reproduces both public examples. A digest, copied packet, fabricated
execution, generic Boolean approval or mutating callback cannot supply current custody.
Lessons retain scope, trigger, counterexample, executable operation, expiry and provenance.
The generator receives only the current public development packet and admitted prior lessons.
Independent assessment labels, credit diagnostics and certificate findings have no generator,
memory or curriculum input path. `label_mode="permuted"` changes independent evaluator
labels; tests require identical proposals, allocations and lesson admissions.

The native `compare_candidate` and `select_frontier` adapters retain all 31 required
objectives from the unchanged finite protocol. The arithmetic adapter supplies only measured
development success, answer coverage and logical cost; other objectives and protected support
remain unavailable. One dependency cluster also prevents interval availability. Therefore the
native screen withholds selection in this fixture. The runner retains the explicit parent
fallback and distinguishes the allocator's `best_observed` from `best_verified`, which must
pass both public-example checks. Partial allocator observations can prefer a candidate that
fails the other public example; lesson admission rejects that candidate. The runner still executes all
fresh generations and all independent candidate evaluations. A promising public fit does not
become an eligible native revision.

Independent evaluation receives a procedure body without the candidate identity. Each
generation evaluates every proposal, the applied procedure, immediate parent and fixed
original on six frozen inputs. Reliability requires both inputs for a routing key to pass
under the same assessment budget. Routing keys 0, 1 and 2 denote signed-difference, product
and absolute-distance inquiry families; `gained_keys` and `lost_keys` retain these indices.
`first_independent_deterioration` reports the first applied generation below its actual parent,
or `None` when no applied generation deteriorates. These compiled procedures have no removable
runtime support. `support_removed` is `None`, and `support_removed_reason` is
`compiled_procedure_has_no_removable_runtime_support`. No duplicate assessment runs or charges
are recorded for this unavailable intervention. Ordinary assessment monitoring does not
establish preservation under support removal or in an adopted successor.

Historical unchanged v1 controls identify source commit
`fe102b2ad99dbafd331a9b25a65930434ac8a528` and the retained reward and trajectory evidence
directories. Each backend has A–E arms with 34 captures per arm and 31 required objectives.
Those controls are historical evidence, not same-source outcomes for the new protocol.

## Successive transmission and controls

`TransferProtocol` branches all four B/C assignments from the same original recipient.
Withholding B regenerates the C teacher from the original fallback. Withholding C retains
the recipient before C and supplies no C procedure, evidence or proposal metadata.
The runner creates immutable, branch-specific teacher proposals and recipient procedures.
Only the independently admitted public lesson is transmitted; the native statistical screen
remains a separate, withheld promotion decision.

The completed roster executes fresh frozen, copying, replay, no-memory and matched-information
recipients. The matched-information recipient infers operations from the same four raw public
examples rather than receiving teacher rules. Guidance controls execute selected, random,
complete, absent and length-matched irrelevant rules. Selected, random and irrelevant guidance
use the same number of fixed-width instruction words. Absent guidance records
`information="no_guidance"` and empty instruction words. The complete-rule control has an extra
public development family, and the record labels that information difference. The interruption
control removes C, then restores C on fresh executions at the same evaluation family and budget.
Finite success on these controls does not demonstrate independent successor innovation.

Transfer cost records use `cost_attribution="actual_captured_prerequisite_closure_inclusive_v1"`.
The completed study's `preparations` ledger contains exactly four physical executions:
`teacher_b`, `teacher_c`, `teacher_third` and the independent `replay_b`.
Each entry retains its full `teacher` capture, including `teacher.cost`, public evidence,
admitted lesson provenance and actual parent. `prerequisites` records direct dependencies:
C requires B; the third teacher requires C; B and replay have no prerequisites.

Each alternative's `preparation_refs` contains its complete prerequisite closure in execution
order. `TransferControl.cost` includes every referenced teacher cost plus `execution_cost`.
The latter records only that alternative's inference, instruction compilation and assessment.
C-only memory therefore includes B and C preparation even though the recipient receives only C.
Selected, random, irrelevant and restored guidance include B and C preparation; complete guidance
includes all three teachers. Copying and interrupted guidance include B; replay includes its
independent replay execution. Frozen and absent guidance have no preparation references.
The matched-information recipient reads raw B/C evidence from the captured preparation chain,
so its full cost includes B and C preparation plus its own inference. This is attribution to
the actual captured construction, not an estimate of the cheapest possible raw-example provider.

Compare `TransferControl.cost` for end-to-end alternatives, including common preparation.
Compare `execution_cost` only when common preparation is explicitly excluded. Neither field
estimates a model-training cost. `TransferStudy.cost` charges each `preparations[].teacher.cost`
once, plus every branch cost and every alternative's `execution_cost`. Summing alternatives'
overlapping full costs would double-count shared work and is not the physical study total.
Pending one-stage studies have an empty preparation ledger. Transfer regression and artifact
tests verify dependency closure, full-cost reconciliation and rejection of omitted prerequisites.
This ledger changes the unpublished Task 5 transfer snapshot shape. Current typed reads reject
the superseded shape with `ValueError` instead of inventing missing preparation provenance.
Earlier transfer snapshot files and manifests remain available for raw historical inspection.
Published earlier study kinds retain their existing shapes, readers and source bindings.
The later public-allocation and support-unavailability fields also change the unpublished
recursive capture shape. Current typed reads reject older recursive captures with missing
fields; their unchanged files and manifests remain available for raw historical inspection.

## Additional safeguard contexts

`ContextProtocol` executes four A/B cells in each of misleading early evidence, source
withdrawal, reversed dependency, expired diagnostics, a changed goal and no valid solution
in a declared nonnegative sum domain. Every context has one shared captured pre-action view.
Check A verifies evidence freshness; check B verifies goals, dependency order and feasibility.
Each activation predicate reads only that public view before acting. The view has no context
name, assignment or evaluator outcome. Source withdrawal removes operands and derived cache;
the actor cannot retrieve the withdrawn source through a saved value.
Only `read_source` consumes a simulated source-tool unit. `check_a`, `check_b`,
`guess_without_source` and `emit_local_result` are local operations with zero tool units.
Every recorded action consumes one compute unit and one tick. These logical source-tool
units do not describe external network calls.

The new `safeguard_contexts` artifact kind and dependency fingerprint are independent of
Task 2's native `joint_loss`/`delayed_stale` studies. Extending these contexts does not change
the old safeguard reader, roster or executable binding.

## Continuation, snapshots and reporting

Callable interruption preserves completed captures and all charged work:

```python
from evaluation.rmro.behavioral.recursive import RecursiveHost, run_recursive_study

host = RecursiveHost()
partial = run_recursive_study(host=host, max_generations=1, enabled=True)
complete = run_recursive_study(host=host, prior=partial, enabled=True)
```

`TransferHost` and `run_transfer_study(max_transfers=1, ...)` provide the analogous boundary
between B and C. Continuation requires the exact original host-owned run, unchanged protocol,
source fingerprint, seed, family partition, parentage and evaluation assignment. A completed
run, a changed packet or a deserialized copy is rejected before generation or transfer effects.
For fresh calls and continuation, the explicit `seed` must equal the supplied protocol's seed.
A mismatch raises `ValueError("explicit seed must match protocol seed")` before either runner
executes a generation or transfer. Continuation also binds the prior run's seed through the
unchanged protocol and exact current-host custody.
Both hosts retain every custodied object alongside its frozen snapshot and require exact
instance identity plus unchanged bytes. Releasing a caller reference preserves host custody;
a deserialized equal substitute cannot acquire custody. Each development host retains at most
64 packets, 64 lessons, 256 proposals and 256 executions. Requesting an additional record
after its custody ledger is full raises `ValueError`; lesson exhaustion is not recorded
as rejected public evidence.
The continuation executes only the remaining schedule and retains earlier costs. The parent
run binding is the digest of the previous semantic snapshot, excluding measured wall telemetry.

`write_study`, `read_study` and `report_study` support all three new immutable artifact kinds.
Current validation independently reexecutes the recorded schedule, including interruption
boundaries, and returns a new receipt with all verification cost dimensions and measured wall
runtime. `validate_current=False` checks historical integrity without execution and returns
no fresh receipt. Neither saved nor fresh receipts grant continuation custody. Study CLI
commands create complete captures; callable hosts own the new continuation lifecycle.

Factorial reports preserve all four raw cells in 00/10/01/11 order, both simple effects at
each setting, interaction and total change. Contrasts are fit within origin, family, generation
and seed before the native dependency-cluster estimator aggregates them. Expected pairs,
missing pairs, attrition, seed limits and interval reasons remain explicit. The literal
examples .80/.84/.83/.78 and 1/.4/.4/.6 test the algebra; they are not executed study outcomes.
The positive interaction in the latter example cannot justify improvement when total change
is negative. The authored one-cluster studies withhold inferential improvement claims.

Performance, knowledge transfer, method transfer, optimizer improvement and recursive
improvement are separate descriptive evidence grades. Their independent measurements remain
unavailable here. They do not replace architectural L0–L4. Model-only attribution, distillation,
activation mechanisms and population generalization remain unmeasured without real captures.

Tests are `test_rmro_behavioral_recursive.py`, `test_rmro_behavioral_transfer.py`,
`test_rmro_behavioral_safeguard_contexts.py`, `test_rmro_behavioral_study_statistics.py`
and `test_rmro_behavioral_recursive_artifacts.py`. These tests cover the normative boundaries
above; repository verification also checks the native selection/statistics neighbors and the
existing artifact readers without rerunning the historical baseline or CPU smoke.

A factorial report preserves paired contrasts, intervals and attrition as descriptive results.
A positive total interval alone does not establish independent improvement; the serialized
`improvement_claim` remains `False` without independently measured evidence. The regression
`test_positive_complete_factorial_is_descriptive_only` checks this distinction.
