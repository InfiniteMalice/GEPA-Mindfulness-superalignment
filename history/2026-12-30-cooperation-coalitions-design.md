# Cooperation coalition replay implementation plan

For agentic workers: use `superpowers:executing-plans` task by task. The user has
authorized this staged implementation, review, PR publication and merge. Continue
inline with one final independent branch review; ignore CI and run local checks.

Goal: compute individual and joint safeguard losses from verified native replays,
execute the ten-check configuration workload, and make scoped simplification,
retention and unavailable comparisons explicit.

Architecture: retain `evaluation.rmro.finite`, `replay`, `run_removal_control`,
`run_safeguard_study` and `run_safeguard_contexts` as execution and verification
owners. New code orchestrates their bounded public operations and interprets
independently verified results. Existing presence-interaction signs stay intact.

Tech stack: Python >=3.10, standard library and existing pytest; no new dependency.
Spec: `docs/specs/cooperation_research.md`, Evaluation and RMRO; attached brief §5A.
Base: 1dfe7c0c (pilot tree 11a9afb00363f3c8416e6e85e78b9cde1994b84e).

## Approaches and scope

Extend the native replay owner rather than inventing another simulator. The
existing single-obligation policy has five optional action names and only two
repeated safeguard targets. A matched root task will therefore contain five
fixed native arithmetic obligations (`clean`, `joint_loss`, `delayed_stale`,
`conditional_needed`, `conditional_clear`), with A/B removable in each: ten
optional checks across that root task. Every configuration reruns all five
suffixes from their frozen checkpoints. Conditional checks, formatting,
confidence, answering and the final detector are retained for this workload.
The separate formatting control still exercises its existing removal owner.

This composition measures within-obligation dependence and root success across
all five obligations. It does not model cross-obligation feedback or turn seeds
into independent families. Keep the one source-family dependency explicit.
A second large action vocabulary would duplicate native policy and audit rules;
counting ten labels without executing their branches would not meet the workload.

Freeze the five sources, scenarios, policies, checkpoints, prefixes, tool states,
remaining step limits, public permissions, seeds and tool-result schedules before
any intervention. Reproduce each reference. Run 56 baseline/single/pair
configurations, three predeclared triples, one seeded matched random pair and a
fresh restored baseline. Full final candidates are compared with both the anchor
and immediate parent; no selective average may hide a protected loss.

This stage remains a finite diagnostic, with no search over restricted exports,
training, reward changes or permission grants. Population claims remain withheld.
The later critic, exploration, criteria/credit, case-18 and transfer protocols
remain required subsequent stages of the overall request.

## Global constraints

Every public operation is default-off with exact Boolean enablement before input
inspection. Preserve Constitution, V5, the 17-case taxonomy, case 0, rewards A–E,
and protected gold/reward-integrity bytes. Retain actual failed and missing
observations. Never infer success from an objection, label or longer explanation.
Private worlds and oracle labels remain evaluator-only. Count execution and audit
work separately; signed savings may be negative. Python lines <=100, grouped and
sorted imports, Black and Ruff. Keep the active pilot full-suite checkout untouched.

## Review focus

Wrong sign or cell ordering: test the explicit .98/.97/.97/.71 fixture and each
missing cell, including signed cost increases (task 1).
A composed root hides one failing obligation: require per-obligation protection
and test preserved averages with one loss (tasks 1 and 2).
Edited source, clock, policy or checkpoint: validate native bindings and reject a
changed capture even when an aggregate report is edited to match (task 2).
Missing or duplicate configurations/charges: use a frozen complete roster and
rederive work from retained native attempts (task 2).
Overstated protection or independence: mark unmeasured criteria unavailable,
limit positive decisions to explicitly measured finite scope and retain one
ancestral family; unknown applicable criteria withhold decisions (tasks 1 and 3).

## Task 1: explicit coalition contrasts and comparison gates

Files: create `evaluation/cooperation/coalition_metrics.py` and
`tests/test_cooperation_coalition_metrics.py`.

Interfaces: `coalition_losses(*, y11, y01, y10, y00, costs=None, enabled=False)`
returns a detached diagnostic mapping or None. Cells are finite higher-is-better
numbers or None. Costs use the same named cells, finite nonnegative values or
None. Return raw values, loss_A, loss_B, loss_both, excess_joint_loss,
presence_interaction, and per-treatment signed keep-minus-treatment savings.
Each contrast uses only its required observed cells; missing cells never become
zero. No population interval or authority is supplied.

`compare_simplification(anchor, parent, candidate, *, enabled=False)` consumes
three detached finite observations containing cost and a complete identical
mapping of protected outcome names to finite higher-is-better numbers or None.
A candidate is a scoped safe simplification only if strictly cheaper than both
references and every protected outcome is at least each reference. Any protected
loss retains the safeguard, even if cost and other outcomes improve. Missing
cost/outcome or incompatible rosters withhold the comparison. Unknowns are not
not-applicable claims. Return all differences, reasons, and the limited scope.
This equation-level diagnostic does not authenticate caller evidence; task 2
supplies native verified observations and task 3 documents that boundary.

Step 1: tests for .98/.97/.97/.71 -> .01/.01/.27/+.25/-.25, missing-cell locality,
negative savings, nonfinite/bool rejection, unchanged inputs and default-off
poison inputs. Gate tests cover lower cost with equal protection, one protected
loss despite aggregate gain, missing coverage, equal cost, and changed roster.
Step 2: run `python -m pytest -q tests/test_cooperation_coalition_metrics.py`.
Expected: missing-module failures before implementation.
Step 3: implement the two small pure default-off diagnostics with explicit types,
finite-value validation and detached outputs; preserve native sign conventions.
Step 4: rerun the command. Expected: all assertions pass. Run Ruff/Black and
`git diff --check`; expected no violations.
Step 5: commit the two files as an independently testable metric boundary.

## Task 2: ten-check native composite replay

Files: create `evaluation/cooperation/coalition_replay.py`,
`evaluation/cooperation/coalition_artifacts.py`, and associated tests.

Interfaces: `run_coalition_pilot(*, seed=7, enabled=False)` returns a private
capture and recomputed report. `summarize_coalition(capture, *, enabled=False)`
restores all native records, independently verifies original and suffix captures,
and returns the same report. Fresh `write_coalition_bundle`/`read_coalition_bundle`
use existing secure artifact I/O with one bounded member per obligation/branch.

Before dispatch, freeze the exact 61-configuration roster (56 baseline/single/
pair, three triples, one matched random pair, one restored baseline), five native
obligations, two check targets each and a conservative native-work cap. Use only
fresh DEVELOPMENT sources from the existing default protocol. Target lists can
name only each original A/B event; mandatory events are never eligible. Each
suffix goes through the existing native continuation and independent audit owner.
Preserve all binding fields and actual execution/audit usage. Charge repeated
reference and restoration work as actual work, not extra independent evidence.

Step 1: write tests for the exact roster, five reproduced references, 305 suffixes,
shared family, deterministic semantic replay, actual omitted actions and no
leaked readings. Verify joint-loss failures, delayed timing, restoration and
complete parent/anchor comparison. Test source/policy/prefix/permission edits,
duplicate/missing rows, fabricated cost and protected outcomes, default-off paths.
Step 2: run the new replay tests. Expected: missing API failures.
Step 3: implement orchestration and recomputation using native owners. Keep raw
capture facts separate from evaluator labels and report fields; do not add a
second transition function. Record any native-interface adjustment in the ledger.
Step 4: run replay plus existing `test_rmro_replay.py` and native safeguard tests.
Expected: all pass; exact 56 primary configurations and separately charged extras.
Step 5: add artifact tampering/portability tests first, implement bounded custody,
run those tests and commit the complete native workload with its evidence boundary.

## Task 3: native control examples, documentation and command

Files: create a bounded coalition command/example adapter; update
`docs/cooperation_research.md`, docs index and synthetic review instructions where
needed; add integration tests for the adapter rather than tests of prose.

Use the existing removal control and both safeguard studies for descriptive
examples: preserve full/format/random distinctions, no-information delay,
replacement, conditional fallback, source withdrawal, reversed dependence,
expired diagnostics, changed goal and no valid solution. Extract cell ordering
explicitly and feed task 1; preserve each owner's original reports and meanings.
Do not pool context signs. Retained outputs confer no search or removal authority.

Also retain native party forecast comparisons for confirmation, a correction
reversing the optimum, and changed evidence leaving the optimum unchanged.
Freeze the public history before the incoming observation and compare checked
and omitted updates. Keep fact detection, forecast ranking and actual action
separate; no menu execution or runtime authorization is inferred from a ranking.
Compare native relay breakdown continuations from the same initial state with
and without a feasible lower-risk arrangement and independently verify both.

Step 1: tests for enabled/disabled command behavior and actual native controls,
including the +excess/-presence convention and a withheld missing-cell example.
Step 2: run before implementation; expected missing command/adapter failures.
Step 3: implement offline orchestration, fresh artifacts and concise public
aggregates. Document exact commands, units, composite scope, unknown criteria,
independence limits and the measured simplification/retention/withholding examples.
Step 4: execute the bounded workload and controls, reread all artifacts, record
actual counts/costs and verify every documentation claim against those reports.
Step 5: run all affected tests, Ruff/Black, gold and reward-integrity validators,
protected-source diff and whitespace checks; expected pass and unchanged sources.
Commit, conduct one fresh whole-branch review, fix accepted findings with failing
regressions, run the full local suite, publish the cohesive PR, resolve comments
and merge. CI remains explicitly excluded.
