# Local evaluation and fail-closed readiness repair

The user authorizes implementation in the live dirty checkout, without commits, gates,
canonical initialization, downloads, services or paid calls. Changes are prepared in a
snapshot under the writable session workspace, then copied to the live checkout only
when baseline hashes still match. Existing untracked work is part of the baseline.

Architecture: retain existing V5 records, provenance and evaluator contracts; add a
bounded public-only proposal/evaluation/Pareto loop and an explicit pilot contract.
Do not turn a structural or graceful-failure score into scientific correctness.
Readiness remains NO-GO when executable dependency closure, external review, validator
identity or optimizer filesystem isolation has not been independently authenticated.
Caller-supplied hashes prove consistency, not authority.

Sequence: establish baseline; harden public projection and scorer boundary; implement
bounded evolution using established identity/provenance utilities; harden readiness and
publication; run focused, adjacent and broad checks; independent security diff review.
Tests precede behavior changes. Protocol describes objective directions, uncertainty,
budgets, holdout use and invalidity. No optimizer may use this pilot as training data.

Security test focus: nested unknown fields, duplicate IDs, nonfinite numeric data,
cross-candidate/benchmark receipts, substituted roots, symlinks, stale snapshots,
redirects, unbounded probe data, cleanup residue, self-approval and same-provider models.

External boundaries: authenticated runtime/dependency closure; externally reviewed
model and evaluator identity; scientific admission; actual model availability; process
isolation from repository gold sources. These cannot be inferred from local receipts.
