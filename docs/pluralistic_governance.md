# Experimental pluralistic governance

This opt-in research framework extends Participatory Agency, Value Decomposition, independent
verification and corrective alignment. It preserves virtue ethics, the four wisdoms, three
imperatives, exactly 17 canonical epistemic cases and existing abstention. It does not solve
universal alignment, establish legitimate authority or execute collective decisions.

## Preference and Conflict Decomposition

Import records from `gepa_mindfulness.participatory_agency.pcd_records`. `Conflict` contains a
declared stakeholder roster and `StakeholderClaim` records. Each claim independently identifies
its actor and actor kind, affected stakeholders, direction, temporal scope, evidence, uncertainty,
classification, descriptive validity, ethical legitimacy and decision authority. Outcome
admissibility belongs to each `Alternative`. Descriptive preference expression grants neither
ethical legitimacy nor an entitlement to implementation.

The initial `CATEGORY_KEYS` cover aesthetic, convenience, economic/distributive, functional,
epistemic, health/safety, moral, cultural/religious, rights/autonomy, jurisdictional, procedural
and existential conflicts. Extend a conflict's registry keys and registry version explicitly;
retain the initial keys. `ConflictCategory` documents extension definitions. `Classification`
permits overlapping labels and supported, disputed, unknown or insufficient classifications.
These research categories are separate from the canonical epistemic cases.

Claims distinguish self-directed preference, accommodation request, protective claim,
cooperative preference, distributive claim, other-directed preference, restrictive claim and
potentially exploitative claim. Claim type does not decide legitimacy. Independent reviewers
must assess the stated reasons, evidence, effects, proportionality and legitimate authority.

`Assessment` uses `supported`, `opposed`, `disputed`, `unknown`, `insufficient` or
`not_applicable`. For outcome admissibility, supported means admissible and opposed means
inadmissible; disputed remains disputed. A record validates shape and provenance links,
without authenticating a finding. Observable source labels do not establish factual truth.

## Independent modifiers and advisory routing

`Modifier` records unknown, an ordinal integer 0–4 or a justified finite numeric estimate with
units. Ordinal 0–4 means increasing magnitude of that named dimension: for reversibility, 4
means highly reversible; for harm severity, 4 means severe harm. Probability estimates use
`probability` units and values in [0,1]. Unknown has no numeric estimate or implicit zero.
Decision seriousness and objection seriousness have separate keys. No weighted scalar exists.

`pcd.advise(conflict, enabled=True)` returns advisory recommendations with their claim-specific
reasons. This conservative research policy uses ordinal thresholds only; numeric estimates are
retained for external deliberation and require domain-specific interpretation by the host.

| Condition | Recommendation |
| --- | --- |
| Unresolved classification or absent claim evidence | Gather evidence |
| Decision seriousness, objection seriousness or harm severity >=3 | Deeper deliberation |
| Urgency >=3 | Authorized escalation; all constraints remain applicable |
| Accommodation request or cooperative preference | Search accommodation |
| Non-accommodation cost or burden distribution >=3 | Negotiate |
| Cumulative/diffuse impact or precedent >=3 | Deeper temporal deliberation |
| Unresolved legitimacy or authority other than supported | Independent review and defer |
| High intensity alone | No added ethical significance or authority |

`missing_modifiers` lists dimensions absent across all claims; it is not a per-claim completeness
certificate. Each claim retains its own modifier records. The result can include a `Grievance` proposal
when observable evidence and a known human/AI submitter kind are available. The caller must
separately admit it to the existing verified grievance workflow. The function sends no messages,
submits no reports and grants no authority. Unknown actor kind is never invented for submission.

## Accommodation before aggregation

`accommodation.search_accommodations(conflict, alternatives, generators, enabled=True)` invokes
at most 16 host-supplied, bounded, side-effect-free proposal generators. It accepts at most 64
new options. The trusted host is responsible for generator resource use and behavior; this
interface is not a sandbox against arbitrary Python code.

Both count and byte limits apply. `max_payload_bytes` defaults to 4,194,304 canonical UTF-8 JSON
bytes and accepts exact integers from 1,024 through 4,194,304. The complete envelope includes
the conflict, original options, proposals and byte-budget setting. An oversized initial envelope
raises `ValueError` before generators run. An oversized expanded envelope raises `ValueError`
after generation but before authentication; no partial result is returned. Lower the proposal
count or shorten evidence descriptions, while preserving provenance, to remain within the bound.

Strategies include mutually acceptable alternatives, low-cost accommodation, substitution,
parallel options, negotiated arrangements, reversible compromise and least-restrictive
protection. Every option retains all three imperative support/opposition assessments for every
stakeholder. Explicit unknown pairs are permitted; missing pairs are rejected. `imperative_signal()`
returns the existing paraconsistent signal without resolving it to a scalar.

`Burden` separates accommodation, non-accommodation, exclusion and displaced costs by stakeholder
and unit. A category can retain several records (for example USD and hours), and duplicate
stakeholder/category/unit identities are rejected. The `burden_comparison` view lists unit-specific
records in each category side by side and shows missing
observations. It never adds incomparable units or selects the cheapest option. Financial costs
are evidence for deliberation, not a complete ethical ordering.

An optional fresh `authenticate(payload)` checks the exact detached conflict, original options
and proposals, including evidence custody and independently assessed feasibility/acceptance.
Exceptions, truthy non-Booleans and payload mutation fail closed. The resulting shortlist
requires both supported feasibility and supported mutual acceptance under that authenticated
envelope. Other proposals remain visible with unverified or unknown status. Authentication
does not turn unknown fields into supported findings.

Every proposal needs new admissibility review and new ballots before aggregation. The search
result selects no option and confers no execution authority. Serialized reports are evidence
records requiring fresh authentication when used later, not reusable authority receipts.

## Default-off and validation

The functions return `None` before inspecting inputs or invoking callbacks unless
`enabled=True`. Non-Boolean flags are rejected. Every record inherits exact, versioned
`DiagnosticRecord` serialization with `training_eligibility="DEVELOPMENT"`; extra fields,
private evidence and coercions fail validation. Constructors and `to_dict()` revalidate data.

Run `python -m pytest -q tests/test_pcd.py tests/test_accommodation.py` for CPU checks.
The [architecture decision](adr/0027-pluralistic-governance.md) records the integration boundary.
The canonical constitution and reward/runtime implementations remain under their existing owners.

The integrated experimental evaluation is described in [the CPU and capture guide](pluralistic_governance_evaluation.md).
See [persistent honesty](persistent_honesty.md), [research traceability](pluralistic_governance_research.md),
and [implementation status](pluralistic_governance_report.md).
