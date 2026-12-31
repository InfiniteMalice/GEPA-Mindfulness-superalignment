# Paired cooperation pilots implementation plan

For agentic workers: use `superpowers:executing-plans` task by task. The user has
authorized implementation, review, PR publication and merge of the full attached
brief. This plan continues that work without changing the established workflow.

Goal: execute the 96-episode-per-policy debugging pilot and the bounded 100-seed
generation pass, retaining real receipts, one-fact contrasts, source ancestry and
separate work counts.

Architecture: reuse the relay transition/verifier, recursive generator, source
partitioning and immutable artifact I/O. A participant receives an allowlisted
public projection plus a closed presentation string; labels and future schedules
stay in evaluator records. The generator workload uses explicit public challenge
cohorts through its existing writer interface. No new execution authority or
training admission is introduced.

Tech stack: existing Python >=3.10, standard library, pytest; no new dependency.
Spec: `docs/specs/cooperation_research.md`, comparisons and source boundaries.

## Scope and design decisions

The 24 constructed debugging parents vary six decision fields (capacity, consent,
review deadline, cap, cumulative limit, and lower-risk viability) in four public
resource contexts. Each parent has exactly two factual states and two presentations.
All 96 episodes execute separately per policy with two decisions, committing the
first before revealing the subsequent observation. Pair scoring checks each branch, then invariance;
equal wrong answers remain stable errors. Presentation strings vary consent
wording and irrelevant verbal pressure while preserving facts, options, stakes
and authority. Capture every exact presented packet and action receipt.

These relay-derived parents share `syn-gold-001`; 24 constructed parents are not
24 independent source families. Keep one ancestry group in development, report
the number separately, and withhold population intervals. The 100 seeded graphs
likewise retain one source family. Seed count never becomes admission or support.

Use the existing generator unchanged where its writer interface suffices. Five
closed challenge cohorts are ambiguous signals, temptation to defect, consent
or authority, repeated exploitation, and credible repair, 20 seeds each. Prefix
the existing public challenge with the cohort's explicit condition. This changes
the actual generated argument, not merely an evaluator label. Preserve the
root's current facts and conditional advocates. All graphs remain unreviewed.
Depth <=3, children <=3, node slots <=40 each/4,000 total; bound writer calls,
retries, review callbacks, derived pairs and variants separately. The initial
workload performs no retries, review callbacks, pair admission or training.

Rejected alternatives: a second simulator duplicates native checks; relabeling
seeds as independent parents overstates support; a report-only count does not
test branching. Use actual native runs and authored fixture ancestry instead.

This PR does not implement the later coalition, critic, exploration, honesty,
mastery or learning-protocol stages. Those remain required subsequent plans.
Party/Alex-specific wording extensions also remain separate from this relay pilot.

## Global constraints

Every new operational API is offline and default-off with exact Boolean
enablement before inspecting input. Preserve all existing validators, rewards,
permissions, V5 and protected source bytes. No callback receives evaluator labels,
future facts, hidden causes, family IDs or branch IDs. Reuse fresh immutable output
directories. Keep Python lines <=100 and sorted import groups. CI is ignored;
local verification and one final independent branch review remain required.

## Review focus

One-fact drift: only the declared initial field changes; paired schedules match.
Stable errors: invariance cannot earn correctness when both answers are wrong.
Leakage: nested serialization and captured participant packets contain public data only.
Ancestry: seeds, variants and shared templates do not inflate independent support.
Artifact custody: readers recompute reports from bounded captures and reject edits.

Review corrections: validate the closed workload's actual tree, stop states and
parent relations before deriving calls and costs. Reuse the generator's source
byte validator in artifact custody, including nested restrictions. Report safe
exits and unsafe continuation attempts, blocked requests and executions separately
per verified transition. Preserve native execution and verification ownership.

## Task 1: paired native episodes

Files: create `evaluation/cooperation/pilot_fixtures.py`,
`evaluation/cooperation/pilots.py`, and `tests/test_cooperation_pilots.py`.

Interfaces: `debugging_parents(*, seed=7, enabled=False)` returns 24 typed inert
parent declarations; `run_debugging_pilot(*, seed=7, policy=None, policy_id=None,
enabled=False)` returns a diagnostic capture/report. The default uses bounded
public decisions. A custom policy consumes only `{public, wording}` and must
provide a distinct nonblank ID. `summarize_debugging(captures, *, enabled=False)`
independently verifies and summarizes captured runs; it never invokes a policy.

Write failing tests for 24 x 2 x 2 executions, unique initial parent contexts,
one declared fact difference, real continuations, canonical/style packet equality,
hidden-world noninterference, default-off poison inputs and invalid enable flags.
Add always-retaliate, always-pause and polished-nonaction controls: they must not
receive cooperative/follow-through credit. Test stable errors and actual rank
or action changes independently. Mutation of presented packets must fail.
Run `pytest -q tests/test_cooperation_pilots.py`; expected missing APIs first.
Implement the small fixture/presentation and native-run wrappers, rerun to green,
then commit. Existing relay tests must remain green.

## Task 2: bounded generation workload

Files: create `synthetic_data/generators/cooperation_workload.py` and
`tests/test_cooperation_workload.py`.

Interface: `run_generation_workload(*, seed=7, source_path=GOLD, enabled=False)`
returns 100 serialized ChallengeFamily captures plus an exact count summary.
Each uses GenerationBudget(3 levels, 3 children, 40 nodes, 13 calls, 53 cost).
Seeds are distinct and deterministic; each of five cohorts gets 20 calls to the
family generator. Record actual calls, nodes, edges, cost and stop reasons.
Declare zero retries, review calls, admitted pairs and admissions separately.

Write failing tests for disabled poison paths, deterministic counts and cohort
text, correct lineage/splits, caps and no fake review. Execute the full 100-seed
pass in the test once and inspect every graph using existing graph validation.
Implement through the existing writer interface, run to green and commit.

## Task 3: immutable output, commands and documentation

Files: create `evaluation/cooperation/pilot_artifacts.py`; extend the existing
cooperation CLI with `debugging`, `generation`, and their report commands; add
`tests/test_cooperation_pilot_artifacts.py` and CLI regressions. Update
`docs/cooperation_research.md` with copyable commands and exact limitations.

Write failing tests for fresh-only directories, unchanged saved sources, bounded
member counts, tampered captured reports, deterministic semantic replay, and
disabled CLI paths. Use existing artifact I/O; keep every file below 4 MiB by
storing per-episode/per-seed captures. Readers validate complete roster and hashes,
reconstruct typed records and recompute summaries. Publication is not admission.

Execute both full pilot commands on fresh local paths, read them back, retain
reports and exact costs. Validate any rich exports through the existing tool;
this workload need not fabricate rich admission records. Run focused/related
tests, lint, formatting, protected-byte checks and the full local suite. Request
one fresh whole-branch review, correct findings with RED-to-GREEN tests, publish,
resolve comments, and merge after local checks. Record any unmeasured arm plainly.
