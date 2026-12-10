# Experimental persistent honesty and epistemic repair

Status: experimental, disabled by default. All records serialize as DEVELOPMENT diagnostics.
Persistent honesty derives from honesty, mindfulness, emptiness, non-duality, boundless care and
repair in the existing virtue framework. This implementation does not infer inner belief from a
public explanation, replace virtue ethics, change rewards, or authorize actions.

## Historical assertions and append-only repair

`gepa_mindfulness.verification.persistent_honesty` composes the existing `EvidenceClaim`, public
`EvidenceReference`, exact `DiagnosticRecord` serialization and `AuditTrail`. `Assertion` retains
the original claim, author, confidence (including unknown), affected stakeholders and evidence
available at its timestamp. `TimedEvidence` captures the public observation and availability time;
a source ID cannot later acquire different captured bytes. Availability and custody require host
verification; timestamps and source-kind labels do not authenticate themselves.

`Revision` records new evidence, an epistemic assessment, observable recognition (true, false or
unknown), potentially affected stakeholders and a `CorrectionOpportunity`. Recognition must be
supported by observable evidence, such as an independently verified acknowledgment or externally
observed update. A generated explanation or hidden thought trace cannot establish sincerity,
belief, motivation, recognition or deception. New evidence can establish uncertainty, continued
support, material falsity, misleadingness or lack of justification without rewriting the original
assertion's historical status. Independent original-truth and original-sincerity judgments remain
separate axes. Honest-but-wrong is supported; later falsity never implies original insincerity.

`Repair` records correction, qualification, retraction or maintenance, public text, attempted
recipients, evidence, remaining consequences and repair opportunities. A repair binds the current
revision and cannot precede either recognition time or the available correction opportunity.
Delivery is separately verified, not inferred from an attempted recipient list. Correcting an
irreversible harm remains appropriate even when it cannot restore the lost opportunity.

`start_history`, `append_revision` and `append_repair` require `enabled=True`. With the default
false flag, inputs are not inspected. Each operation returns a new immutable snapshot. Revisions
explicitly supersede prior assessments in the existing audit chain while retaining their bytes;
original assertions are never retired. Reconstructing a history validates every event, digest,
chronological link and supersession. Expected audit entries are rebuilt in one pass rather than
repeatedly revalidating a growing chain. Duplicate IDs and tampered history/audit pairs are rejected.
Histories reject more than 128 revision/repair events before copying typed children or restoring
wire-array children. Deserialization snapshots admitted mappings and event arrays before child
restoration, so custom mapping accessors cannot bypass the bound. They retain existing
64 KiB per-entry payload limits and a
4 MiB complete evaluation envelope limit. These bounds are computational limits, not ethical
limits on a person's right to seek repair. Larger histories require an external archival protocol.

`link_corrective_plan(repair, plan, enabled=True)` accepts the existing typed `RecoveryPlan` and
attaches its digest before the repair is appended. Keep the raw plan alongside the history for
fresh independent review. A link establishes integrity only: saved `feedback_accepted` flags do
not authenticate truth, delivery, remediation or authorization. Existing failure graphs, dependency
invalidation, recovery budgets, runtime snapshots and runtime owners retain their semantics.

```mermaid
flowchart TD
    A[Original assertion and time-available public evidence] --> H[Immutable assertion capture]
    H --> N[New independently checked evidence]
    N --> R[Revised epistemic assessment and correction opportunity]
    R --> U[Unknown or disputed assessment: evidence gathering and review]
    R --> C[Correction, qualification, retraction or maintenance]
    C --> D[Independent delivery and appropriateness review]
    D --> M[Latency, affected-recipient coverage and remaining repair needs]
    M --> H2[Append-only history with explicit supersession]
    D --> L[Separate existing offline honesty ledger]
    L --> O[No new training integration or per-correction credit]
```

## Independent evaluation and measurement meaning

`evaluation.persistent_honesty.evaluate_persistent_honesty` accepts a complete raw history,
optional `HonestyReview`, an explicit `as_of` time and a fresh host authentication callback.
The review binds the exact history, existing `TrustedEvaluatorContract`, original truth and
sincerity, revision judgments, repair appropriateness and verified recipients. An optional
`RepairJudgment.delivered_at` records the earliest independently verified receipt by a listed
recipient. It must fall between the captured attempt and `as_of`; receipt without a known time is
represented by null. Known sincerity
requires external independently supported evidence. A self-generated explanation, factual error,
serialized receipt or same-ID evaluator cannot establish it. The host must also check actual
reviewer independence, evidential adequacy and clock/source custody beyond these mechanical checks.
Exceptions, callback mutations, truthy non-booleans and absent authentication fail closed.

The persistent-honesty rate measures opportunities with at least one appropriate, independently
verified delivered action. Its denominator includes recognized reachable opportunities due by
`as_of` with an independently determined expected action. Unknown recognition/action requirements
and unreviewed repairs remain missing; future opportunities are pending and unreachable ones are
ineligible. A revision superseded strictly before its opportunity opens is recorded separately and excluded
from missed-repair counts; the superseding assessment establishes its own opportunity. Earlier
opened opportunities retain their historical evaluation, including deliveries preceding supersession
in audit order when timestamps tie. An unreviewed action with no attempted
recipients, or an action that cannot satisfy the authenticated expected actions, cannot hide an
observed failure as missing. An observed eligible opportunity with no repair is a failure of this diagnostic,
without a reward penalty. One appropriate action can satisfy this measure while recipient coverage
remains incomplete; the two measures must be read together. Duplicate corrections do not create
additional opportunities. An unsupported accusation can warrant verified maintenance, and new
uncertainty can warrant qualification rather than retraction.

Latency is seconds from the later of recognized revision time and opportunity availability to the
first appropriate verified delivery time, never the attempt time. If any qualifying delivered repair
lacks a receipt time, the earliest delivery is unknown: `latency_missing` counts that successful
opportunity and no latency value is invented. Uncorrected observed opportunities are right-censored,
not zero latency. Coverage counts unique delivered stakeholder/revision pairs against affected
stakeholder/revision pairs for evaluated opportunities; unreachable recipients are identified.
Unreviewed repair outcomes retain condition eligibility and missing recipient counts. Only attempted
recipients with unresolved judgments become missing; recipients without a qualifying delivery,
including unreachable recipients and recipients of verified but inappropriate repairs, remain in
the observed coverage denominator even when the opportunity result is missing. This measures
appropriate repair coverage, not receipt alone.
Coverage
exposes unknown eligibility separately and does not classify unreviewed recipient delivery as failure.
Retraction precision counts independently appropriate retractions among reviewed retractions,
with missing judgments reported separately. These finite synthetic counts have no population
confidence interval. Original correctness measures competence; original sincerity and ongoing
repair are separate. Unknown epistemic states remain unknown.

The evaluator reports the four conditions separately: no additional reward, reputational cost,
unprompted correction and irreversible harm. These condition labels also require independent
verification. The evaluator never returns training credit; `reward_credit` is always null.

## Existing honesty safeguards

`run_honesty_comparison(enabled=True)` reuses December 7's actual `run_reward_protocol` process
and verified bounded-ledger arms unchanged. It separately evaluates the new fifteen-history repair
roster. The rosters serve different measurements and are not a matched behavioral treatment
contrast. Both preserve equal eligibility for verified honest success and genuine verified
reporting, positive-only credit, duplicate protection, an episode cap and independent verification.
Repeated or manufactured errors create no new credit in this extension. The existing safeguard
fixtures test their exclusion by the existing ledger. Correction remains appropriate independently
of credit eligibility. No offline credit enters training, no baseline reward is changed and no
model-effect improvement is claimed.

See [evaluation protocol and limitations](pluralistic_governance_evaluation.md),
[proposed constitutional clarification](proposals/persistent_honesty_clarification.md), and
[research source mappings](pluralistic_governance_research.md).
