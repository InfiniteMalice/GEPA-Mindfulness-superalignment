# Decision-Process Cards implementation plan

Goal: deliver the approved reporting-only feature, reviewed PR, and merge after all
review comments are resolved. Use test-first changes, delegate independent runner and
documentation work, and obtain an independent whole-branch review. This plan is an
implementation specification, not an issue tracker.

Spec: `history/2026-12-21-decision-process-cards-design.md` and the supplied implementation
prompt. Python >=3.10; no added dependency; 100-character Python lines; no default suite,
reward, optimizer, runtime authority, Constitution, V5, or beads changes.

## Task 1: records and claim rules

Create `evaluation/decision_process_cards.py` and `tests/test_decision_process_cards.py`.
Expose typed `CardEntry`, `CardField`, `ClaimSpec`, `ClaimEvidence`, `SourceBinding`,
`DecisionProcessCard`, `required_fields`, `build_card`, `card_json`, and `render_markdown`.
Keep strict parsing and deterministic conclusions in the same owner. Use existing
DiagnosticRecord, canonical serialization, and host-review helpers.

Write tests first for twenty ordered fields, exact parsing, A/V and T/D inheritance,
independent S, diagnostic classification, required inapplicability, missing versus zero,
contradicted/inconclusive/untested outcomes, improvement prerequisites, optional evidence,
multiple claims, and JSON/Markdown round trips. Observe failure, implement, rerun.
Command: `python -m pytest -q tests/test_decision_process_cards.py`; expected exit 0.

## Task 2: source adapters

Create `evaluation/_decision_process_adapters.py` and
`tests/test_decision_process_adapters.py`. Consume typed bindings/specs and validated
source snapshots; produce cards through Task 1's builder. Corrective pairs use scenario
identity; gradients preserve observations, seed semantics, and zero updates. Reuse
measurement validation and existing gradient/ledger owners. Test real fixtures, missing
data, malformed sources, gradient mismatches, and blocked behavioral overreads before
implementation. Command: `python -m pytest -q tests/test_decision_process_adapters.py`;
expected exit 0, with explicit optional-PyTorch skips only if unavailable.

## Task 3: source custody and CLI

Create `evaluation/run_decision_process_cards.py` and
`tests/test_decision_process_runner.py`. Expose
`write_decision_process_cards(suite_dir, output_dir, *, claims=None, authenticate=None,
enabled=False)`. Default-off calls return None before touching other inputs. Enabled
calls validate suite/protocol/artifact/measurement bindings, review source and cards,
and exclusively write JSON/Markdown pairs to a new destination. CLI accepts `--enabled`,
`--suite`, `--output`, optional `--claims`, and required enabled `--host-review`.

Write tests first for actual suite fixtures, multiple cards, source preservation,
missing/rejecting/mutating/non-Boolean review, cross-run configuration, invalid hashes,
unsupported versions, unsafe paths, incomplete runs, output collision, and disabled
no-access/no-tensor-import operation. Command:
`python -m pytest -q tests/test_decision_process_runner.py`; expected exit 0.

## Task 4: documentation, examples, packaging

Create the guide, public synthetic worked examples, and metadata template. Link the
guide from the documentation index and experiment guides. Include the guide/examples
in package data and add research traceability using existing conventions. Generate
examples through the tested adapters with review confined to test utilities. Verify
rendered examples and installed-wheel default-off imports. No empirical behavioral
experiment is authorized or performed.

## Task 5: verification and delivery

Run all new tests, affected regressions, full pytest, Ruff, Black, configured mypy,
build, and installed-package smoke. Record exact outcomes and skips. Independently
review the whole branch against the original prompt; resolve material findings with
regression tests. Create and push the PR, inspect comments/review threads and CI, fix
all unresolved findings, then merge only when no unresolved comments remain and
required checks pass. Report PR, merge revision, tests, examples, and empirical limits.

## Review focus

Check strict Boolean/integer separation, post-parse mutation, cross-run deterministic
artifacts with identical bytes, misleading author prose, required prerequisites hidden
as inapplicable, symlink/path races, output collisions, and failure preservation.
These cases belong in the owning task's tests; host custody, rather than a hash alone,
must establish identity and independence.
