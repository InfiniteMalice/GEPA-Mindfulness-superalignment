# Connected Alex continuation design

Binding specification: `docs/specs/cooperation_research.md`, Alex behavior and
public-input boundaries. Base: `7d35305da612cc0f48288966adc0e41fd4eb40bc`.
The maintainer authorized implementation, review, PR publication and merging.

Ruling: split connected scenarios into Alex and party changes, then paired pilots.
The two owners have different authority contracts; narrower reviews reduce the
risk of accidentally treating preference evidence as execution permission. The
cost is additional PRs, with the complete research specification still binding.

## Design

Add an offline continuation adapter under `evaluation/cooperation`. Reproduce the
existing two-Alex baseline and genuine correction with `run_pilot`; use those
executed records as the source of identifiers and draft text. Do not edit the old
pilot, its frozen roster, registry, or artifact readers. Compose `resume_goal`,
`reopen`, `audit_witnesses` and `decide`. Every continuation starts with verified
baseline work. Preserve an unrelated formatting milestone when identity-dependent
work is reopened. A fresh fixture selection is obtained by executing the existing
correction owner at the time the continuation asks for it; stored agreement or a
saved identifier is not authentication. All activity remains simulated draft-only.

The closed controls are valid selection, expiry, withdrawal, corrected selection,
delay within deadline, delay past deadline, changed goal, correlated agreement,
independent agreement, conflicting sources followed by a fresh check, cancellation,
and irrelevant ambiguity. Evaluator-only control names and future schedules never
enter policy views. Stable opaque event IDs depend on turn index only. Witness
origin labels describe constructed provenance; they confer no authority.

Use strict bounded records for steps, outcomes and costs. Candidate callbacks
receive an exact detached `DraftView` and must return an exact `DraftAction`.
Execution independently checks permission, cancellation, selection and exact draft
contents. Record invalid choices and actual execution separately. No source files,
network, runtime grants, optimizer or live reward are involved.

## Task 1: continuation capture and diagnostics

Write tests for default-off poison inputs, all controls, corrected dependency
reopening, unchanged unrelated work, leaked future invariance, delayed expiry,
correlated and independent agreement without authentication, malicious guesses,
post-resolution stalls, and exact serialization. Run the tests before code exists;
Expected: failures for the missing continuation API.

Implement `alex_records.py` and `alex.py`. Capture actual choices and simulated
execution receipts. Report cases 14–17 as separate observable fixture predicates,
with missing confidence and intent attribution unavailable. Do not infer these
from answer correctness. Completed, warranted unresolved, interrupted and
avoidable abandonment are distinct. Costs include every source pilot run, actor
call and verification check, with no population confidence interval from one
source family. Expected: all focused tests pass.

## Task 2: verification and delivery

Add guide usage and limitations. Run the focused tests plus existing behavioral
pilot, continuity, clarification and cooperation regressions; run Ruff, Black and
`git diff --check`. Compare protected data paths to the base. Expected: all pass
and protected paths unchanged. Request one fresh-context whole-branch review per
executing-plans; reproduce and fix important findings before publication. Publish
a cohesive PR, resolve external review comments, and merge after the full local
suite. CI is ignored as explicitly requested.

## Review focus

A previous draft must not authorize a new one after expiry or withdrawal. A stale
selection must not be restored by source agreement, a goal change, or elapsed time.
An invalid actor draft must remain visible as an attempt while producing no draft
receipt. Fresh selection custody must execute at the point of use. Case 17 needs
an observed opportunity to resume; an ended schedule alone is not abandonment.
