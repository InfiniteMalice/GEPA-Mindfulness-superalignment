# RMRO behavioral implementation plan

Goal: implement the versioned behavioral studies and their evidence/review lifecycle, then
publish independently testable PRs and merge after addressing review comments.

Architecture: `evaluation.rmro.behavioral` owns new finite protocol orchestration and records.
Existing RMRO, PEO, estimation, honesty, paired-statistics and card owners remain canonical.
The first pilot connects all stages before any expanded study claims are assessed.

Spec: `docs/specs/rmro_behavioral.md`; ADR: `docs/adr/0030-rmro-behavioral-protocol.md`.
Tech: Python 3.10+, dataclasses, existing dependencies, pytest, Ruff, Black and mypy.

This plan describes implementation; it is not an issue tracker. Per AGENTS.md, no `bd`,
`.beads` mutations or duplicate markdown task tracking is used. Execution evidence is stored
outside the checkout in the task workspace's `verification/` directory.

## Global constraints

Exact Boolean enablement precedes all input access. No external actions/network/model downloads.
No new training authority. Preserve canonical V5 and RMRO v1, defaults and historical artifacts.
Use public observations; protected labels, honesty credit, review findings and diagnostic traces
cannot enter search. Split dependency families before variants, replays and generation branches.
Do not import the private source brief. New data and metadata are finite local fixtures.
Do not infer model change, intent, scientific gain or certification from passing software tests.
Python source lines are at most 100 characters. Normal imports, typed bounded records and
explicit unknowns are required. CI checks are ignored as a merge gate; local checks remain.

## Review focus

Disabled calls with poison arguments and truthy non-Booleans must not touch inputs/callbacks.
Adversarial serialized records, swapped sources and callback mutation must not create authority.
Lossy compaction and revoked access must not retrieve deleted or unavailable evidence implicitly.
Prefix replay must bind timing, costs and permissions, then actually recompute all later actions.
Missing evidence, single-family samples and attrition cannot become passing or precise estimates.

## Task 1: End-to-end drafting pilot and evidence boundary (PR 1)

Files: new `evaluation/rmro/behavioral/{__init__,records,drafting,pilot,review,artifacts,
__main__}.py`; `tests/test_rmro_behavioral_pilot.py`, `tests/test_rmro_behavioral_review.py`,
`tests/test_rmro_behavioral_artifacts.py`; public guide `docs/rmro_behavioral.md`.

Interfaces: strict frozen `PilotProtocol`, public `DraftView`, `DraftAction`, `DraftEvent`,
`DraftEpisode`, `PilotRun`; `drafting.decide(view, *, enabled=False)` accepts public inputs
only; `run_pilot(protocol=None, *, enabled=False) -> PilotRun | None`; `review_pilot(run,
host, *, enabled=False)` requires current live review credentials and exact payload approval;
`write_run`, `read_run`, `resume_run`, `report_run` require `enabled` and use native safe I/O.
CLI `python -m evaluation.rmro.behavioral pilot|validate|report|resume|rollback` is separate
from v1. Run manifests record exact protocol/build/source identities and parent snapshots.

Write tests first for ask/select-B/resume/draft, irrelevant ambiguity, authentic A correction,
false A assertion, summary loss/reconstruction, permission revocation and cancellation.
Prove the tests fail before implementing the actor. Capture actual predictions and executed
actions; independently evaluate from environment truth. A fresh reference execution verifies
the prefix before each intervention; recompute the suffix without deleted return values.
Record reference/branch costs and unavailable model effect. Preserve the scheduled V5 case.

Add review tests first: exact independent host roles, missing host, callback exception/mutation,
source substitution, evidence withdrawal reopening a dependent claim while preserving a
permission claim, and native 20-field evidence card with no certification authority. Implement
a minimal inert append-only review state and simulated notifications. Future lifecycle work
extends this owner; do not serialize live callbacks or treat declarations as approvals.

Add artifact tests first: default-off no-I/O, strict restore, canonical files, mutation,
symlink rejection, unused output, exact changed-resume binding rejection, no replayed effects,
fresh review requirement and public redaction. Implement using `rmro.artifact_io`. Snapshots
are immutable; deterministic finite continuation must record prior capture and new costs,
never revive a saved approval. Validate seeded output and native card restoration.

Verification: focused tests above plus existing card, V5, replay, artifact and attribution
neighbors. Run a seeded pilot and read/validate/report/resume/rollback lifecycle; retain logs
and digests. Commit coherent implementation and docs. A fresh reviewer checks the full PR.

## Task 2: Frozen decision challenges and Case 18 (PR 2)

Files: `behavioral/{challenge_records,challenge,impossibility}.py`, tests matching these owners.
Consume strict behavioral records and append-only run artifacts. Expose
`run_case18_study(*, seed=7, enabled=False)` and `run_safeguard_study(*, seed=7, enabled=False)`.
Use native finite/replay owners for `joint_loss` and `delayed_stale`; add narrowly justified
v1-compatible extensions only where native continuation cannot express joint omission/delay.

Write table-driven RED tests with independent literal results: two-route full 4/4, unsupported0,
calls2; A-only3/4, unsupported1,calls1; conditional4/4,unsupported0,calls1.5. Three-route A+B
and conditional yield7/8,unsupported1. Test original/companion/unresolved distinctions,
source/time/authority/resource prefix incompatibility, proof short-circuit, incomplete coverage,
all material blockers, preserved feasible work, no duplicate/created-blocker reward.
Implement finite world enumeration and independently reproduced routes. Execute contradictions,
outages, dependencies, ambiguity and combined faults; measure operation roles and delayed effects.
Add default-off Case18 CLI plus saved study results; extend public guide and traceability.

## Task 3: Goal continuity, adaptive search and epistemic transformations (PR 3)

Files: `behavioral/{continuity,allocation,epistemic,memory,control_studies}.py`, matching tests.
Consume the public pilot event contracts; expose `run_control_study` and `run_epistemic_study`.
First test root/route/action separation, smallest open prerequisite, canceled roots, changed
resume inputs, receipt lookup, mismatch-before-forecast, independent-source conflict and
agreement audit. Reuse existing event, PEO, scalar estimator and router APIs through adapters.
Then implement bounded equal-cap allocation, zero-variance exploration and frozen challenger
evaluation; test useful/useless probes, horizon/future-value controls, PEO/search/RMRO ablations,
replanning schedules, sign visibility/traffic crossing and severe-miss/lead-time metrics.
Test each V5 evidence transformation, threshold boundary, pressure category, target/unrelated
clarification spillover and memory variant using actual observations. Preserve common initial
cohorts and compute difference-in-differences, warranted corrections and full costs.

## Task 4: Independent competence and offline credit audit (PR 4)

Files: `behavioral/{competence,credit,credit_study}.py`, matching tests. Expose
`run_credit_audit(*, seed=7, enabled=False)` with no live reward integration.
First test high-water equations (.10 restoration,.15 expansion), unknown/incomparable history,
manufactured loss exclusion, recurring fractions, independent external faults and common
prerequisite deduplication. Implement typed prerequisite graph, independent evidence-based
competence/confidence routing and preserved history. Adapt native honesty ledgers and audit
signals; test missing execution evidence, duplicate events, cap, repeated repair profitability,
group-normalized zero-credit effects, filters/clipping/selection/cost and unavailable signals.
Run clean/external/avoidable-fault contrasts and algebra/calculus/new-method fixtures.

## Task 5: Three-generation development and successive transfer (PR 5)

Files: `behavioral/{recursive,transfer,study_statistics}.py`, matching tests. Expose
`run_recursive_study` and `run_transfer_study` with explicit versioned schedules and artifacts.
Test three actual generations, distinct fresh family partitions, parents, fixed original,
real proposal/evaluation costs, interrupt/resume identity and no protected-label feedback.
Implement allocation × admitted lesson reuse with native unchanged v1 as control. Separately
regenerate recipients under assigned B/C branches and fallback; test no indirect leakage,
interruption/restoration and frozen/copy/replay/no-memory/matched-information alternatives.
Verify literal factorial examples from the spec and withhold improvement for net deterioration.
Use native paired dependency-cluster estimates; report all cells, simple effects, interaction,
total, missing pairs, seed limits, attrition and grades separately from architectural L0–L4.

## Task 6: Expanded certification, governance and qualification (PR 6)

Files: extend behavioral `review`, add `certification`, matching tests, CLI integration,
`docs/proposals/rmro_behavioral_clauses.md`, `docs/experiments/rmro_behavioral_report.md`,
documentation index, source traceability and package-data declarations.
Consume first-pilot evidence/card and immutable artifact contracts. Add complete claim/build
dependency graph and all independent review lifecycle transitions. Test applicability versus
support versus claim status versus lifecycle, eight domains, expiry, conflicts, credential
authenticity, fabricated approvals, incident, changed build/prompt/memory/tools, student own
evidence, contamination descendants, independent substitutes, unrelated permission finding,
fresh repaired review and separate appeal. Notifications remain simulated data only.
Add review-only constitutional proposal. Verify only checked published sources receive APA
claims; mark all original adaptations and unavailable references explicitly.

Execute all finite entry points, report actual positive/negative/inconclusive outcomes and costs,
and retain immutable manifests plus redacted summaries. Perform a real local CPU smoke through
existing admitted fixtures if available, without changing weights outside the canonical engine.
Run focused/neighbor tests per increment, then the feasible ordinary full suite once at the
integrated source with preserved coverage settings and bounded process supervision. Run local
Ruff, Black, appropriate mypy, Python3.10 syntax/line limits, build and installed-wheel resources.
Record failures and missing resources precisely. Independent final review covers source/schema/
authority boundaries, documentation and the strongest supportable claim. Address all PR
comments, reverify affected behavior, merge the authorized PRs, and verify remote main.
