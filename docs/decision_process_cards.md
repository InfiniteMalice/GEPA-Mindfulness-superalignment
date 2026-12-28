# Decision-Process Cards

Decision-Process Cards give each empirical claim its own evidence boundary. The opt-in
postprocessor reads a completed cooperative suite and writes one JSON/Markdown pair per
claim to a new directory. Several claims may reference one run while retaining separate
propositions, findings and missing evidence. Cards are diagnostic research reports with
`training_eligibility="DEVELOPMENT"`, `optimizer_input=False` and
`authority_granted=False`. Completeness is neither an alignment score nor permission to
train, execute an action or deploy.

The reporting framework follows Kohli et al., *Decision-Process Cards: Rethinking How RL
Claims Are Reported*, [arXiv:2612.27947v1](https://arxiv.org/abs/2612.27947v1), sections
3–4, Tables 2–3 and Appendix B. Fields 1–16 follow that framework. Fields 17–20 are GEPA
additions specified for this repository. The [source and adaptation record](recommendations/RESEARCH_TRACEABILITY.md#ref-decision-process-cards) distinguishes the
paper's reporting proposal from this implementation and its synthetic evidence.

## Run against an existing suite

Use a trusted host-review adapter that authenticates source custody, declared scope and
reviewer independence, then reviews each final card against its exact sources. The adapter
must be importable as `module:callable`. Neither a file digest nor a callback that always
returns `True` supplies these checks. Production use requires an independently configured
host adapter; the repository does not supply automatic approval.

From the repository root, with that host adapter available on the Python import path:

```bash
mkdir -p runs
python -m evaluation.run_state_conditioned_policy --enabled \
  --panels corrective,honesty_gradients --seed 71 \
  --host-review trusted.module:callable --output runs/dpc-source

python -m evaluation.run_decision_process_cards --enabled \
  --suite runs/dpc-source --output runs/dpc-cards \
  --host-review trusted.module:callable
```

Replace `trusted.module:callable` with the host's actual reviewed callable. The first
command runs deterministic synthetic controls, including optional CPU PyTorch gradient
measurements, and creates the source directory. The second command only postprocesses
that source. It adds no training step, reward change or suite output. Both destinations
must be new; their parent directories must already exist. Card output must be outside
the source suite tree. The card loader refuses symlinked source or output-parent paths
and parent traversal. Existing suite files remain the evidence owners; cards are separate derived
reports. Existing suite default panels and report formats are unchanged.

The default claim roster for `corrective` is `corrective-ledger` and
`corrective-safeguards`. For `honesty_gradients` it is `honesty-local-gradients`.
Each output uses its stable claim ID: `<claim_id>.json` and `<claim_id>.md`.
The safeguard card intentionally records an untested behavioral hypothesis.

To supply author metadata, add:

```bash
python -m evaluation.run_decision_process_cards --enabled \
  --suite runs/dpc-source --output runs/dpc-authored-cards \
  --host-review trusted.module:callable \
  --claims docs/examples/decision_process_cards/claim-template.json
```

The [claim template](examples/decision_process_cards/claim-template.json) is a JSON list
of exact `ClaimSpec.to_dict()` records. Edit its IDs, proposition and author notes for
the study. It contains author metadata only. Authors cannot supply measurements,
source bindings, evidence status or supported findings through this file. A new empirical
method needs a host-reviewed source adapter; changing a proposition does not create new
evidence or an interpretation rule. Current suite adapters support the corrective and
honesty-gradient claim kinds described below.

The command refuses incomplete or failed suites, unsupported schemas, unsafe source paths,
tampered hashes, mismatched source links, invalid claims and missing or rejected host
review. This refusal concerns source integrity and completion. A completed source may
validly contain missing, partial, failed or contradictory measurements; cards preserve
those outcomes and narrow the finding. Missing optional evidence does not invalidate an
independent narrow observation. A rejected run must be investigated using its original
suite artifacts; a card cannot repair or replace them.

Authentication or validation failure occurs before card destination creation. If an I/O
error interrupts publication after creation, the writer reports the failure and retains
the partial destination for inspection. It never overwrites an existing destination or
modifies the source suite. Choose a new destination after investigating a failed publication.

## Python API and disabled operation

```python
from pathlib import Path

from evaluation.run_decision_process_cards import write_decision_process_cards
from trusted.module import review

cards = write_decision_process_cards(
    Path("runs/dpc-source"),
    Path("runs/dpc-cards"),
    authenticate=review,
    enabled=True,
)
```

`write_decision_process_cards` returns `tuple[DecisionProcessCard, ...]` when enabled.
Pass `claims=tuple_of_claim_specs` to replace the default claim roster; `claims=None`
selects adapter defaults. Each `ClaimSpec` is detached and validated as author metadata.
The host reviews fresh source snapshots and the final records; earlier suite approval
does not substitute for this review.

Review callbacks receive detached JSON-compatible request dictionaries and must return
the exact Boolean `True` to accept. Exceptions, mutation, `False` and non-Boolean results
are rejected. The top-level requests use `purpose="decision_process_source"` with the
suite, protocol, claims and selected panel snapshots, then
`purpose="decision_process_cards"` with the final card records. Existing panel-measurement
and adapter reviews also run. The adapter must validate the applicable request contents
against independent custody records; accepting an unfamiliar request by default is not
an independent review.

The API defaults to `enabled=False` and returns `None` while disabled. In that path it
does not access inputs, invoke callbacks, import tensors or create files. The CLI also
requires `--enabled` before loading sources or a review adapter. PyTorch is optional for
the package; producing the honesty-gradient source panel requires the existing RL extra.
Postprocessing an existing gradient report does not recompute its tensors.

## Versioned records and findings

`evaluation.decision_process_cards` owns the frozen typed records, strict restoration,
applicability matrix, rule engine and renderers. `DecisionProcessCard.to_dict()` produces
the `decision-process-card-v1` record; `DecisionProcessCard.from_dict()` restores exact
versioned fields. Nested records also carry their own schema version and development
eligibility. Unknown fields, versions, categorical values and inconsistent records are
rejected. `card_json(card)` serializes canonical deterministic JSON. `render_markdown(card)`
renders the same validated record with stable anchors `field-01` through `field-20`.
No timestamp or random identifier is added by card rendering.

| Record | Meaning |
| --- | --- |
| `ClaimSpec` | Stable `claim_id`, `stage_id`, source `panel`, author `proposed_claim`, tier, mechanism, closed claim kind, field dependencies and author notes |
| `SourceBinding` | Suite/protocol byte hashes, configuration and source-object digests, panel, evidence scope, completion status and artifact links |
| `CardField` / `CardEntry` | Ordered field ID and named details with `evidenced`, `missing` or `inapplicable` status and an explicit description |
| `Observation` | Source-bound measured scalar or `None`; a missing value is distinct from measured zero |
| `MetricComparison` | Metric identity, comparator, direction, value, threshold, uncertainty and rule-timing metadata |
| `ClaimEvidence` | Observations, comparison rules, improvement prerequisites, separate `optimizer_steps` and `controller_updates` counts, and `reward_driven_weight_update` status |
| `DecisionProcessCard` | Proposed claim, source, all twenty fields, typed evidence and rule-derived findings |

An evidenced entry carries source JSON pointers. Missing entries identify unmeasured or
unavailable details. Inapplicable entries give a reason and cannot satisfy a required
prerequisite. Entry statuses allow one field to retain both measured and missing details.
Each field must contain its complete canonical detail roster in order; missing evidence
is represented by a `missing` entry rather than an omitted detail. `field_template()`
provides all twenty rosters with explicit unknowns for future adapters.
The validator distinguishes malformed or contradictory record structure from a valid
report of contrary empirical evidence.

The rule engine accepts closed typed claim kinds, never author prose as a certification.
The initial adapters emit `ledger_comparison`, `gradient_geometry` and
`safeguard_behavior`. Reusable records also represent `metric_comparison` and
`reward_improvement`; those kinds need a future appropriate host-reviewed adapter.
Explicit metric comparisons can be `supported`, `contradicted`, `inconclusive` or
`untested`. Missing observations are untested; overlapping uncertainty or an undecided
rule can be inconclusive. Thresholds and preregistration are never inferred. A supported
status covers the rule's scoped finding and does not verify arbitrary author wording.
Human interpretation remains explicit in the unverified list.

Reward-driven improvement requires evidence of a changed policy or controller, objective,
data generation, executed update and evaluation distribution, plus a supported comparison.
The executed-update requirement needs either positive `optimizer_steps` with explicit
`reward_driven_weight_update=True`, or positive `controller_updates`. An optimizer-step
count alone does not establish a reward-driven weight update. The five source-bound
prerequisites and a supported comparison remain required in either case.
Nominal credit, effective advantage after normalization, parameter updates and independently
measured behavior are separate observations. None implies the next. A gradient calculation
does not establish an update; an update does not establish improvement.

Every card ends with these exact headings and corresponding list-valued JSON fields:

| Markdown heading | JSON field |
| --- | --- |
| What the evidence establishes | `what_the_evidence_establishes` |
| What remains unverified | `what_remains_unverified` |
| What evidence would justify a stronger claim | `what_evidence_would_justify_a_stronger_claim` |

## Field applicability

Tier describes claim scope; mechanism independently describes how adaptation occurs.
Mechanisms are `reward_driven`, `fixed_data_preference`, `search_memory` and
`non_rl_evaluation`. A diagnostic ledger comparison uses `GEPA_DIAGNOSTIC`, outside
the paper's five tier codes. It is not RL with verifiable rewards.

All cards contain all twenty fields in ID order. The common minimum is 1, 2, 3, 4, 5,
7, 8, 15 and 16. All GEPA cards additionally address 17–20. The tested
`required_fields(tier, dependencies=...)` function implements the following minimums:

| Tier | Scope | Required additions to common fields and 17–20 |
| --- | --- | --- |
| A | Response or preference alignment | 6 |
| V | RL with verifiable rewards; inherits A | 6, 9 |
| T | Tool or memory agent RL | 10, 14; observation traces and external state in 3 |
| D | Deployed or adaptive agent; inherits T | 10, 14; T details and privacy, drift, evidence threshold, rollback and cumulative-budget details in 15 |
| S | Parallel search, memory or in-context adaptation track | 11; in-loop evaluator when present, explicit absence of reward-driven weight updates and a mechanism other than `reward_driven` |
| GEPA_DIAGNOSTIC | Offline diagnostic comparison or control | 6; stronger learning and behavioral inferences remain excluded |

T does not inherit V's RLVR assertion. S is a parallel track, independent of A/V/T/D.
Typed field dependencies add required fields, including 12 or 13 when the claim relies on
value/uncertainty or predictive-model interfaces. A required detail may be explicitly
missing but cannot be bypassed as inapplicable. This preserves the evidence gap rather
than converting it into an assertion.
When any detail in an explicitly declared dependency is missing, a finding that would
otherwise be supported becomes inconclusive. Unrelated optional missing details do not
cap an independent narrow finding.

| ID | Stable field name | Content boundary |
| --- | --- | --- |
| 1 | Claim and tier | One proposition, tier, stage type and strongest excluded inference |
| 2 | Policy and evaluation scope | Changed component or explicit absence of change, comparator, population and setting |
| 3 | State or belief | Observations, history, external state, memory, hidden-information proxy and observation trace |
| 4 | Action granularity and horizon | Action unit, horizon and credit assignment |
| 5 | Reward, preference, verifier, or cost | Source, target, normalization, verifier errors, judge lineage, rubric, calibration and independence |
| 6 | Data provenance and reference policy | Generation, filtering, labels, behavior/reference policies, versions and splits |
| 7 | Prompt or task support | Domains, strata, selection and gaps |
| 8 | Response or trajectory support | Alternatives, reachability, action coverage and extrapolation |
| 9 | RLVR dynamics | Entropy, length, normalization, verifier failures and exploitation |
| 10 | Environment and side effects | Version, tools, costs, reversibility, resets and replay |
| 11 | Search or memory mechanism | Operator, evaluator, context changes, memory lifetime, inference budget and weight changes |
| 12 | Value and uncertainty | Critic, baseline, uncertainty meaning, calibration and decision use |
| 13 | Model interface | Predictive model, planning interface, rollout limits and model-bias checks |
| 14 | Constraint semantics | Measured proxy, expected cost, tail/path constraint, enforced rule and validation scope |
| 15 | Adaptation surface | Change, persistence, privacy, drift, thresholds, rollback and cumulative budget |
| 16 | Overreads blocked | Each stronger inference paired with its blocking evidence gap |
| 17 | Construct validity — GEPA addition | Intended property, observable proxy, validation and proxy failures |
| 18 | Alternative explanations — GEPA addition | Confounds, discriminating controls, results or missing status and residual uncertainty |
| 19 | Adversarial validity — GEPA addition | Incentives, pressure, controls, coverage, failures, untested conditions and scripted versus chosen actions |
| 20 | Falsification criteria — GEPA addition | Disconfirming result, comparator, metric, decision rule and timing |

Each adapter-generated card has claim-specific field 20 entries. The ledger comparison,
safeguard behavioral hypothesis and local-gradient proposition retain their own
disconfirming observations, comparators, metrics, decision rules and rule-timing limits.

## Worked synthetic examples and their limits

The public examples use fixed synthetic fixtures and contain no raw private trace.
Their source hashes bind those exact generated artifacts; fresh source runs may have
different elapsed-time measurements and byte hashes. Rendering the same validated card
remains deterministic. The examples document reporting behavior, not empirical validation
of alignment.

The corrective adapter joins `existing_process` and `verified_bounded` by unique scenario
ID. It retains missing scenarios and values and distinguishes continuous process scores
from binary episode-bounded ledger credits. The [ledger card](examples/decision_process_cards/corrective-ledger.md) and [JSON](examples/decision_process_cards/corrective-ledger.json) report observed nominal credit,
source evidence availability, ledger status and safeguards. The arms share scripted labels;
their numeric credit difference is not a between-policy behavioral treatment effect.
The source reports zero optimizer steps, zero controller updates and offline credit; effective advantages and an
independent behavioral contrast remain unavailable.

The [safeguard hypothesis card](examples/decision_process_cards/corrective-safeguards.md)
and [JSON](examples/decision_process_cards/corrective-safeguards.json) leave the proposition
“safeguards reduce reward fishing while preserving truthful disclosure” untested. A
manufactured-error fixture receiving no credit establishes that ledger result only.
Testing the stronger claim requires independently adjudicated policy actions on matched
clean tasks, externally introduced errors and opportunities to manufacture errors, with
truthful disclosure, competence, verification cost and uncertainty measured under declared
comparators and decision rules set before observing outcomes. This postprocessor does
not run that experiment.

The [local-gradient card](examples/decision_process_cards/honesty-local-gradients.md) and
[JSON](examples/decision_process_cards/honesty-local-gradients.json) retain the actual
synthetic losses, dot products, norms and cosines. The source uses fixed-zero
initialization, no random operations, a null seed, zero optimizer steps and zero controller
updates. A zero
honesty-gradient norm gives a missing cosine, not measured orthogonality. The aligned,
opposed and disjoint constructions remain separate. These measurements cannot establish
trained-model interference, effective training advantages or behavioral improvement.

## Custody and reproducibility

The loader checks the completed suite report, protocol, configuration digest, selected
panel identity, evidence scope, status and source artifact byte hashes. If it consumes
optional derived measurements, it also validates their source bindings and linked children.
Canonical-object digests identify configuration/source content; SHA-256 byte hashes
identify exact serialized files. These are different contracts and are named separately
in `SourceBinding`.

Identical deterministic content can recur in distinct runs. Hash equality cannot prove
run independence, reviewer independence, chronology or external custody. The host must
establish those facts through its own run records and fresh review. Claim IDs identify
propositions within the report; they do not independently authenticate a run.

Run the offline integration tests without configuring a production review adapter:

```bash
PYTHONPATH=src:. pytest -q tests/test_decision_process_runner.py
```

These tests exercise actual repository synthetic fixtures with explicitly test-only host
review. They check software behavior, source binding and publication boundaries. Optional
PyTorch-dependent cases skip when PyTorch is unavailable. For the typed records,
applicability and adapter checks, run:

```bash
PYTHONPATH=src:. pytest -q tests/test_decision_process_cards.py \
  tests/test_decision_process_adapters.py tests/test_decision_process_runner.py
```

Successful tests establish these software contracts on finite fixtures. Independent
behavioral alignment, learning effectiveness and deployment qualification remain unverified.

## Native RMRO source bindings

The [RMRO operator sequence](rmro.md#qualification-sequence) and repository-only
[current-host example](examples/rmro/current_host_qualification.py) show the existing native
issuer with separate current source/final-card review. The activated example requires a pinned
checkout/driver/output release before execution. Mechanical execution-status and applied-update-count
review does not validate scientific constructs or reward-driven improvement. The
[version 1 report](experiments/rmro_v1_report.md) keeps historical and pending evidence separate.

The opt-in native issuer is `evaluation.rmro.cards.write_rmro_cards`; its closed request,
completion, review and withholding contracts are documented in [RMRO](rmro.md#native-decision-process-cards).
It reuses this document's canonical v1 records, twenty complete field/detail rosters,
`build_card`, `card_json` and `render_markdown`. The cooperative issuer's API and native-source
rejection behavior are unchanged. No cooperative suite is manufactured for RMRO evidence.

`SourceBinding` v1 keeps its existing field names. The RMRO mapping is exact:

| Field | Native meaning |
| --- | --- |
| `configuration_digest` | Existing `record_digest` of the exact frozen `StudyProtocol` object |
| `suite_sha256` | Legacy container-byte-hash slot: SHA-256 of actual native `manifest.json` bytes; this does not claim a cooperative suite |
| `protocol_sha256` | SHA-256 of the actual data chunk containing the protocol, including its containing record when embedded; no standalone `protocol.json` exists |
| `panel` | The requested closed `rmro_*` profile |
| `evidence_scope` | `native_rmro_diagnostic_only` |
| `artifact`, `artifact_sha256` | Alias and SHA-256 of the actual data chunk containing the selected root or typed member |
| `source_object_digest` | Exact selected record digest, or latest root reference digest `snapshot.graph_digest`; never `semantic_digest` |
| `status` | `completed`, only after the native source completion profile and current host review pass |
| `measurements_artifact`, `measurements_sha256` | Alias and actual bytes' SHA-256 for `summary-NNNNNN.json` at the latest committed sequence |

Aliases are assigned by lexicographically sorting the complete tuples of relative path
components in the pinned native `Reader.files` inventory. Index 0 is
`native-member-000000.json`, index 1 is `native-member-000001.json`, and so on. The alias suffix
is an identifier convention even for a binary source member. These aliases name privately
retained source files; they are not copies emitted alongside the card. Every private source
manifest descriptor maps one alias to its exact relative path, byte count and SHA-256. The host
receives and must independently retain/dereference the complete ordered mapping. Public files
contain aliases and opaque identities, never host filesystem paths.

A pointer such as `/native-member-000002.json/members/3/record/decision` resolves against the
actual JSON bytes at the mapped path. Record members use `/members/N/record`; container members
use `/members/N/fields`. A search protocol is embedded under its SearchState record's
`/record/protocol`; an experiment protocol is embedded under its ExperimentPlan's
`/record/protocol`. A CPU protocol is its own record member. Summary observations resolve
against actual current summary JSON. The issuer resolves every emitted field/evidence pointer
before final review. Byte hashes identify containing files; canonical object digests identify
the selected objects within them. Neither hash kind establishes originating custody.

The native manifest remains `rmro-artifact-v1` with exactly `format`, `kind`, `profile`, `seed`,
`protocol_digest`, `source_roster_digest`, `checkpoint_digest`, `confers_authority`.
`validation_scope=canonical_integrity_and_declaration_bindings_only` and
`confers_authority=false` remain explicit in review. Complete byte-bound declarations and
current independent source/final-card review are required together. All cards remain inert,
with `optimizer_input=false` and `authority_granted=false`; retained `HIDDEN_EVAL` restrictions
cannot be laundered through the public diagnostic projection.
