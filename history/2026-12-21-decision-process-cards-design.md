# Decision-Process Cards: implementation design

Status: approved by the maintainer on 2026-12-21; implementation authorized.

The requested deliverable remains working code, tests, and documentation. This document
records the implementation boundary for review; it is not that deliverable.

## Task and baseline

Implement the supplied `Codex_GEPA_Decision_Process_Cards.md` specification in the
isolated `repository/` checkout, branch `feature/decision-process-cards`, initially at
`485f867f`. Use the existing Python 3.10+ packaging and diagnostic-record conventions.

Each empirical claim gets a separate versioned card with twenty stable sections, a
proposed proposition, source-bound observations, and a rule-derived supported finding.
Several cards can reference the same run without sharing conclusions. Completeness is
never an alignment score or an authorization.

Current owners inspected:

- `evaluation/run_state_conditioned_policy.py`: suite configuration, protocol digest,
  panel scopes, status, artifact byte hashes, optional measurement links, and host review.
- `evaluation/assistance_metrics.py` and `evaluation/_assistance_reports.py`: canonical
  measurements, missingness, finite-fixture scope, source/report authentication.
- `evaluation/corrective_fixtures.py`: continuous process scores versus offline binary
  ledger credits; shared scripted labels are not arm-specific behavior.
- `evaluation/honesty_audit.py`: fixed-zero synthetic gradient control, no random
  initialization, null seed, and zero optimizer steps.
- `gepa_mindfulness/verification/diagnostic_records.py`: exact versioned parsing.
- `gepa_mindfulness/verification/diagnostic_evaluation.py`: detached host review that
  rejects mutation, exceptions, and non-Boolean acceptance.
- `evaluation/phase2_reporting.py` and `verification/research_archive.py`: bounded
  duplicate-key-rejecting JSON and protected source-file access patterns.

Preserve the Constitution, V5 manifest, case 0 fallback, CASE × STRIPE × REPEAT,
rewards, positive-only offline honesty credit, verification rules, optimizer, curriculum,
runtime permissions, and existing suite outputs. No training, paid service, new evidence
store, deployment hook, `bd` invocation, or `.beads/` modification.

## Approach

Use an additive post-processing command under `evaluation/`. It reads an existing suite
run and publishes separate JSON/Markdown pairs to a fresh output directory. This is the
specified preferred approach and leaves default suite execution and output schemas intact.

Embedding cards in suite reports would change an existing output contract. A separate
evidence archive would duplicate custody owners. Neither is needed for this change.

The maintainer approved the following implementation choices on 2026-12-21.

## Modules and responsibilities

| File | Responsibility |
| --- | --- |
| `evaluation/decision_process_cards.py` | Typed records, strict schema, applicability rules, deterministic conclusions, JSON and Markdown rendering |
| `evaluation/_decision_process_adapters.py` | Corrective and gradient adapters over validated source snapshots |
| `evaluation/run_decision_process_cards.py` | Default-off Python API, protected suite loading, host review, new-directory publication, CLI |
| `tests/test_decision_process_cards.py` | Record, applicability, conclusion, rendering, and optional-evidence contracts |
| `tests/test_decision_process_adapters.py` | Real fixture adapters and interpretation boundaries |
| `tests/test_decision_process_runner.py` | File custody, CLI, disabled path, tampering, and end-to-end tests |
| `docs/decision_process_cards.md` | API, CLI, schemas, applicability, examples, limits, and offline reproduction |
| `docs/examples/decision_process_cards/` | Public synthetic worked cards and reusable author metadata template |

Update `docs/README.md`, `docs/state_conditioned_policy.md`,
`docs/corrective_alignment.md`, package-data declarations, and research traceability
metadata. Reuse existing source parsing and measurement validation. Any small extraction
needed to share an existing I/O helper remains in its current owner and retains regression
tests; do not refactor unrelated consumers.

## Card record

Use frozen typed records extending `DiagnosticRecord`, with exact field sets and explicit
restorers. The top-level schema is `decision-process-card-v1`. Retain development-only
metadata and exact `optimizer_input=False`, `authority_granted=False`.

Metadata includes stable `claim_id`, `stage_id`, proposed claim text, claim tier, stage
mechanism, source bindings, source run status, and a derived evidence status. Stable IDs
are supplied or deterministically derived from panel plus claim kind; they are not
timestamps. Run identity is recorded separately from claim identity.

Source bindings distinguish protocol/configuration canonical-object digests from source
file SHA-256 byte hashes. Bind the suite report, protocol, panel identity, panel scope,
panel status, panel artifact, and any consumed measurement artifacts.

All twenty fields appear once in ID order. Each field has a stable numeric ID, canonical
name, applicability, and typed entries. An entry carries `evidenced`, `missing`, or
`inapplicable`, a description/reason, and source references when evidenced. Entry-level
status permits a partially measured field without discarding its observations. Sections
17–20 are marked GEPA additions; fields 1–16 follow the supplied paper specification.

Each card ends with three list-valued fields, rendered under the exact required headings:

- `what_the_evidence_establishes`: What the evidence establishes
- `what_remains_unverified`: What remains unverified
- `what_evidence_would_justify_a_stronger_claim`: What evidence would justify a stronger claim

Markdown uses stable `field-01` through `field-20` anchors. It renders the validated card
record without separately recomputing findings. JSON is canonical and deterministic;
rendering adds no clock time, random ID, or environment-dependent measurement.

## Applicability and claim rules

Tier and mechanism are independent enums. Mechanisms cover reward-driven policy/control
optimization, fixed-data preference fitting, search/memory without reward-driven updates,
and non-RL comparison/evaluation. Diagnostic classification is `GEPA_DIAGNOSTIC`, outside
the paper's A, V, T, D, and S codes.

Common fields are 1, 2, 3, 4, 5, 7, 8, 15, 16. A adds 6; V inherits A and adds 9.
T requires common fields plus 10 and 14, observation traces and external state; it does
not automatically assert that an agent has verifiable rewards. D inherits T and adds the
privacy, drift, evidence-threshold, rollback, and cumulative-budget requirements in the
relevant fields. S is parallel and adds 11, in-loop evaluator details when present, and
an explicit absence of reward-driven weight updates. Fields 12 and 13 become required
when typed claim dependencies refer to value/uncertainty or predictive-model interfaces.
The diagnostic classification uses common fields plus 6 and all four GEPA additions;
other fields have measured, missing, or justified inapplicable entries.

Every GEPA card explicitly addresses construct validity, alternative explanations,
adversarial validity, and falsification. A required evidence prerequisite cannot be
satisfied by marking it inapplicable. Optional missing evidence never invalidates an
independent narrow finding. The validator rejects structural contradictions separately
from valid records that report insufficient, failed, or contradictory evidence.

The rule engine accepts a closed typed claim kind and observations, not arbitrary prose
or a claimed status. Initial claim kinds cover ledger comparison, synthetic local
gradient relationships, and the unestablished safeguard behavioral hypothesis. The
reusable record also represents prespecified metric comparisons and reward-driven
improvement prerequisites for future host-reviewed adapters. Unknown interpretations
remain explicitly unresolved for human review.

Comparisons use typed metric identity, comparator, direction, threshold, measured value,
uncertainty, and rule-timing metadata. No threshold or preregistration is inferred.
Supported findings are generated from these fields. Failed comparisons produce
`contradicted`; unavailable observations produce `untested`; partial evidence or an
undecided rule produces `inconclusive`. These describe the scoped proposition only.

Reward-driven improvement needs evidence of the changed policy/controller, objective,
data generation, executed update, and evaluation distribution, plus a supported comparison.
Nominal credit, normalized effective advantage, parameter updates, and independent
behavior are separate typed observations. A gradient calculation satisfies no update
prerequisite. An update alone satisfies no improvement prerequisite.

## Corrective adapter

Read both arms and join on unique scenario identifiers, retaining missing scenarios and
missing values. Reject duplicate IDs and inconsistent source declarations. Compare
continuous process scores with binary episode-bounded credits without calling the
numeric difference a behavioral treatment effect. Retain the source's process-evidence
availability and ledger entry statuses, safeguards, zero optimizer steps, offline
integration flag, unavailable effective advantages, and absent behavioral contrasts.

Shared fixture reward-fishing labels can establish only fixture-label incidence. A
manufactured-error scenario receiving no credit establishes that ledger outcome in the
fixture; it cannot establish reduced error manufacturing by a policy.

Produce a separate proposed claim that safeguards reduce reward fishing while preserving
truthful disclosure. Its behavioral conclusion remains unestablished. Its stronger-test
requirements name matched clean tasks, externally introduced errors, error-manufacturing
opportunities, independently adjudicated actions/disclosures, competence, verification
cost, uncertainty, and prospectively specified comparison rules. Do not run that study.

## Honesty-gradient adapter

Validate the existing gradient report schema, protocol digest, source episode/ledger
links, observations, loss values, coordinate counts, norm/cosine consistency, and
aggregate counts through existing owners where available. Retain the initialized values,
loss definitions, actual gradient observations, null seed and its no-random-operations
reason, unchanged parameters, and zero optimizer steps.

Report artificial aligned/opposed/disjoint loss relationships as synthetic local
measurements. Zero vectors retain unavailable cosine rather than fabricated zero
interference. Preserve measured losses and individual failures; do not infer trained-model
interference, effective training advantages, or behavioral improvement. Post-processing
uses ordinary Python numeric validation and does not import PyTorch.

## Source access, authorization, and publication

`write_decision_process_cards(suite_dir, output_dir, *, claims=None,
authenticate=None, enabled=False)` returns no result and performs no other input access
when disabled. The CLI similarly exits disabled before opening paths or importing a host
adapter. An enabled call requires a host-selected `module:callable` review implementation;
production code provides no automatic approval implementation.

Enabled source loading uses bounded regular-file reads, rejects unsafe paths/symlinks,
duplicate JSON keys, nonfinite numbers and unsupported versions, and checks file identity
across reads. Reuse the existing 4 MiB suite envelope and depth-32 limits, with an explicit
total bound for each review packet. Accept only links relevant to selected supported
panels; validate every consumed child or measurement link before using its contents.

Check protocol/configuration agreement and digest, declared panel membership and scope,
source byte hashes, status, and canonical measurement bindings. Reject incomplete runs
for export, preserving their existing artifacts and statuses. Failed/contradicted
observations inside an otherwise complete source remain reportable evidence.

The host reviews the complete detached source packet, including author metadata and exact
bindings, before adapter derivation; it then reviews the final detached cards. Both reviews
use the existing exact-Boolean, mutation-detecting callback. The host checks custody,
source/run identity, evidence adequacy, and reviewer independence. Equal hashes establish
content identity only. Sources without embedded run identity require this explicit host
custody check; do not claim that identical deterministic fixtures distinguish runs.

Validate and render every output before publication. Require a new destination outside
the source tree, refuse overwrite, and write through exclusive protected file creation.
Recheck consumed source hashes before publishing. On validation/review failure create
no card files; on I/O failure preserve original sources and report any partial destination.
No automatic cleanup may remove pre-existing evidence.

## Verification and handoff

Use test-first implementation, then focused and affected regression tests, repository
Ruff/Black checks, the configured mypy targets, full pytest, package build, and an
installed-package disabled-import smoke test. All implementation/fixture tests run offline.
PyTorch-dependent fixture generation uses explicit skips when PyTorch is unavailable;
record/schema/CLI and disabled-import tests still run.

Required tests include all twenty fields, tier inheritance and S independence,
diagnostic classification, multiple claims/run, required versus optional evidence,
inapplicability reasons, null versus zero, contradictory outcomes, exact JSON parsing,
deterministic Markdown/JSON agreement, and a narrow finding surviving missing broader
evidence. End-to-end tests use real suite fixture outputs and test-only host review.

Exercise tampering, wrong run/configuration, stale measurements, unsafe links, schema
versions, malformed measurements, missing/rejected/mutating/truthy reviews, incomplete
runs, output collisions, and disabled no-access/no-import behavior. Verify unchanged
suite defaults, original artifacts, reward outputs, and optimizer admission rejection.

Document a copyable enabled CLI invocation with host-review prerequisites and a runnable
offline fixture test. Include two rendered synthetic worked examples and reusable author
metadata, with no raw/private traces. Final handoff lists changed files, exact validation
commands/results and skips, one rendered example, and the stronger inference it blocks.
Software verification is not empirical validation of alignment.

## Source and workflow

The supplied specification is the implementation contract. Primary reference:
[Kohli et al., version 1](https://arxiv.org/abs/2612.27947v1), sections 3–4,
Tables 2–3, and Appendix B. Its reporting tiers and stage mechanisms are separate axes;
the GEPA validity and falsification extensions are project additions.

Apply `superpowers` and `repo-quality-gate`. Store this planning document under `history/`
as required by `AGENTS.md`; it is not a second issue tracker. A fresh builder review
checks the design before user approval, then implementation planning and execution follow.
