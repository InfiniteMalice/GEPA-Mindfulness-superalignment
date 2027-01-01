# Native structured exploration implementation plan

For agentic workers: use `superpowers:executing-plans` inline, task by task, with
one final fresh branch reviewer. The user authorized implementation, PRs, comment
resolution and merge. Ignore CI and perform local verification.

Goal: compare six bounded ranking drivers and three timing rules on independently
replayed native source-search routes, retaining costs, stopping and negative results.

Architecture: deterministic development calibration owns offset banks; a public-only
controller freezes allowed probes before ranking; unchanged Boolean simulation and
PEO own execution; the evaluator replays and aggregates immutable evidence.

Tech stack: Python >=3.10, standard library, existing native records and pytest.
No new dependency, external model or policy training.

Spec: `history/2026-12-31-cooperation-exploration-design.md`,
`docs/specs/cooperation_research.md` and attached brief section 5C.
Base: f688d679; incorporate accepted progress-stage review fixes before final gates.

## Global constraints

Public entry points require exact Boolean enablement before inspecting input.
Disabled experiment APIs return None without work; disabled/ineligible internal
ranking preserves the baseline. Never change allowed actions, permission, native
evidence, verification, final scoring or stopping authority. Preserve Constitution,
V5, 17-case taxonomy, case0, A–E, protected gold and reward-integrity bytes.
All cases are DEVELOPMENT only. Keep one authored family and withhold population
intervals. Count variants, seeds and verification runs separately. Python <=100
columns, sorted imports, Ruff and Black. Preserve retained verification artifacts.

## Review focus

An unavailable source or future cancellation leaks through a world field: the
controller receives only native visible claims and public action contracts (task 2).
Removing a candidate changes offsets for every remaining candidate: map frozen
source IDs to fixed bank slots, with stable baseline ties and a pre-offset set (tasks 1/2).
Matching parameters or timing use evaluation routes or realized duration: fit only
32 separate development streams and use the planned 16-step horizon (tasks 1/2).
Resume erases a contradictory observation, restores authority, or charges execution
twice: validate the immutable prefix and restore only working-plan state (task 3).
A bundle consistently changes ranks, labels or costs: regenerate native worlds,
banks, controller decisions, PEO and audit receipts before accepting reports (task 4).

## Task 1: deterministic six-driver banks and variance diagnostics

Files: create `evaluation/cooperation/exploration_drivers.py`,
`evaluation/cooperation/exploration_diagnostics.py`,
`tests/test_cooperation_exploration_drivers.py`.

Interfaces: `fit_exploration_scale(enabled=False) -> dict | None` returns the
fixed calibration protocol, moments, matched scale, diagnostics and work.
`exploration_bank(seed=7, calibration, enabled=False) -> dict | None` returns all
six 16-by-six arrays, identities and measured generation work.
Internal `_stream_seed(namespace, seed)` uses content identity; `_rk4(state)`
performs one frozen Lorenz step. `bank_diagnostics(banks)` reports post-clip
moments, accumulated variances at 1/4/8/16 and lag-one correlation, with sample counts.

Step 1: add tests before modules exist. Test default-off poison arguments; exact
Boolean seed/enablement validation; deterministic arrays; fixed slot lookup under
candidate omission; equal sequential/shuffled multisets with a nonidentity seeded
permutation; bounded finite values; separate stream identities; unrelated random
state independence; and a hand-checked RK4 step against analytic derivatives.
Test development fitting has no evaluation-input argument, all64 grid candidates
are evaluated, selected loss is minimal with deterministic ties, and calibration
residuals are retained instead of an exact-match claim. For a small literal bank,
independently calculate cumulative variance and lag-one correlation expectations.

Step 2: run `python -m pytest -q tests/test_cooperation_exploration_drivers.py`.
Expected: failures because the APIs are absent, not a malformed test fixture.

Step 3: implement the frozen design constants and bounded algorithms. Keep all
normalization and scale fitting independent of scenario/episode outcomes. Count
all RK4 derivative calls, random draws and grid evaluations at their execution sites.
Validate saved calibration against the closed protocol before bank generation.

Step 4: rerun driver tests; expected all pass. Run Ruff, Black and `git diff --check`;
expected no findings. Commit these modules/tests as one deterministic-driver change.

## Task 2: public candidate ranking and native execution

Files: create `evaluation/cooperation/exploration_worlds.py`,
`evaluation/cooperation/exploration_ranking.py`,
`evaluation/cooperation/exploration_execution.py`,
`tests/test_cooperation_exploration_execution.py`.

Interfaces: `exploration_world(context, seed=7, enabled=False)` returns the frozen
native SyntheticWorld. Internal `_public(world)` exposes detached native visible
claims, public actions and permissions. `_rank(candidates, row, cap, rotation)`
accepts a pre-frozen tuple of action IDs/base scores/source slots only.
`run_exploration_episode(world, bank, driver, timing, max_decisions=16,
enabled=False) -> dict | None` returns bounded native execution and public decisions.
Only fixed protocol worlds/banks enter the public runner. Focused internal tests
may pass authored initial-world variations to exercise native stop boundaries.

Step 1: add native behavior tests for early/late/misleading/no-route/cancel/refusal
outcomes; denied permissions; initial completion; zero budget; fewer than two
alternatives; repeated state; fixed stable ties; and offsets unable to add a
forbidden action. Use identical public worlds with different hidden values to
prove identical next candidates/ranking until native observation reveals them.
Assert no offsets in timing none; middle indices5..10 only; public triggers read
only prior observations. Test failed probes rotate patterns without cap increase,
contradictory checks halve the cap and retain observed facts, and completion or
withdrawal prevents later work. Show a literal offset row changes source order
while leaving the allowed set and subsequent verification unchanged.

Step 2: run the new execution tests; expected missing-API failures.
Step 3: implement native worlds and public-only decisions. Keep execution and
verification reserve distinct; preflight maximum native work before dispatch.
Record each actual candidate set, baseline and chosen rank, applied offset, public
trigger, milestone, stop reason and work. Reuse native simulate for every transition.
No outcome is calculated from driver labels or hand-authored success tables.
Step 4: run driver/execution plus existing synthetic-world tests; expected all pass.
Run style/whitespace checks and commit.

## Task 3: PEO, independent replay, resume and paired reporting

Files: create `evaluation/cooperation/exploration_replay.py`,
`evaluation/cooperation/exploration_study.py`,
`tests/test_cooperation_exploration_replay.py`,
`tests/test_cooperation_exploration_study.py`.

Interfaces: `capture_exploration(seed=7, enabled=False) -> dict | None` freezes
12 native parents and the216-arm roster, calibration and banks, executions, native
PEO and audit receipts. `verify_exploration(capture, enabled=False) -> dict | None`
independently reconstructs the study and returns aggregates/work.
`run_exploration_pilot(seed=7, enabled=False)` returns capture/report.
`resume_exploration(checkpoint, source, bank, enabled=False)` validates the retained
prefix and continues the same driver/timing/root/budget; counts extra prefix audit
separately. The internal executor supports a bounded pause after a public decision.

Step 1: tests require 216 eligible runs and every six-by-three arm for all12 parents;
same cap/reserve; native audit and PEO action bindings; default-off poison capture;
changed source/permission/bank/timing/decision/stop/receipt/cost rejected. Verify
every no-intervention arm matches its unperturbed partner. Split a real misleading
route before and after a mismatch; resumed route/observations/outcome/execution
charges equal uninterrupted, with additional prefix-audit cost explicitly retained.
Reject duplicate receipt or mismatched root/context. Assert withheld population
intervals, native protected violations separate from gains, and all exits retain
the eligible denominator. Test false-hypothesis counts require observed evidence;
remaining options include unknown possibilities and do not claim verified viability.

Step 2: run replay/study tests; expected failures on absent APIs.
Step 3: reuse native build_episode with fixed prospective0.5 values, normalize JSON
at export, and independently replay transitions in the verification namespace.
Count controller/PEO/audit calls separately. Implement paired rank/route statistics,
actual applied-offset diagnostics and scoped knowledge counts. Preserve finite
coverage versus budget exhaustion and report missing opportunities as None.
Step 4: run all new exploration tests plus native PEO tests; expected all pass.
Run style/whitespace checks and commit.

## Task 4: bounded artifacts, commands and actual example

Files: create `evaluation/cooperation/exploration_artifacts.py`,
`tests/test_cooperation_exploration_artifacts.py`,
`tests/test_cooperation_exploration_cli.py`, `docs/cooperation_exploration.md`.
Extend cooperation `__main__.py`, docs indexes, RMRO/research/dataset links,
package-data and installed-resource tests, and relevant review instructions.

Interfaces: `write_exploration_bundle(result,path,enabled=False)` writes only to
a fresh path after preflight and full verification. `read_exploration_bundle(path,
enabled=False)` requires the exact roster, bounded canonical members and unchanged
descriptor identities, then independently reconstructs all evidence/report.
Commands `exploration` / `exploration-report` follow existing opt-in conventions.
CLI output contains aggregate reports and whole-invocation work, never private worlds.

Step 1: artifact tests for default-off, valid move/reread, existing/missing parent,
extra/missing member, changed source/model/ranking/cost with consistently updated
manifest, and false report rejected before publication. CLI tests prove no work
when disabled/invalid output, and capture/write/read are all charged once.
Step 2: run tests; expected absent APIs. Implement bounded immutable artifacts
using native artifact_io; retain per-episode private evidence under4MiB and whole
bundle under64MiB, with exact roster/version checks and exclusive creation.
Step 3: execute seed7, explicitly reread, compare reports, and retain both logs.
Document actual achieved matching, rank/route changes, native outcomes/costs and
strongest finding, including negative/inconclusive results. Document one-family
scope and no transfer of diffusion guarantees. Add the guide to built wheel data.
Step 4: run all affected tests, installed-resource/protected tests and validators;
check protected diffs against e31e473b. Run whole Ruff/Black, Python100-column and
whitespace checks. Expected all pass and protected diffs empty. Commit.

## Final validation and delivery

Build one whole-branch review package against f688d679 and dispatch one fresh
read-only reviewer, including this review-focus section and ledger rulings. Fix
accepted findings with regressions; run the full local suite. Publish a cohesive
PR, resolve all external review threads and merge. Ignore CI. Preserve diagnostic
and verification artifacts for the overall user goal; later comparisons remain
separate stages rather than claims made from this one-family experiment.
