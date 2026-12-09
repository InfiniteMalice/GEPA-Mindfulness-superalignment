# Pluralistic governance implementation plan

Execution: native implementation in the isolated clone, test-first, with independent branch
review under superpowers:requesting-code-review. The user approved the design and execution
through PR review and merge. Repository AGENTS.md overrides skill defaults for plan location
(`history/`) and prohibits Markdown task checklists and automated beads use.

Goal: deliver the complete experimental PCD, collective-choice and persistent-honesty framework.
Architecture: compose existing DiagnosticRecord, EvidenceReference, AuditTrail, grievances,
paraconsistent imperative signals and offline honesty safeguards. No baseline activation.
Tech stack: Python >=3.10, existing stdlib schemas, pytest, Ruff, Black, Mypy, setuptools.
Spec: [approved design](2026-12-09-pluralistic-governance-design.md), implementing all fifteen
sections of the user's December 9 specification.

## Global constraints

Exactly 17 canonical cases; no constitutional edits; preserve four wisdoms, three imperatives,
virtue ethics, paraconsistent assessments, abstention, independent verification and runtime
authority. No rewards or deception penalties added. Every operation defaults off before inputs
are inspected. Diagnostic serialization is versioned DEVELOPMENT data, never execution authority.
All numeric inputs are exact, finite, bounded where applicable, and distinguish unknown.
Python lines are at most 100 characters. No dependency, model download, training or deployment.

## Review focus

Unknown or disputed rights, consent and authority must withhold aggregation. Underparticipation
cannot become a defeat. Callback mutation and stale receipts fail closed. Individually decisive
votes are not dictatorship. Later factual errors cannot establish original deception. Each
condition receives negative tests in its owning task.

## Task 1: PCD, modifiers, accommodation and review (PR 1)

Create `pcd_records.py`, `pcd.py`, `accommodation.py` under
`gepa_mindfulness/participatory_agency/`, plus `tests/test_pcd.py` and
`tests/test_accommodation.py`. Add ADR and operational guide.

Interfaces: `ConflictCategory`, `Classification`, `Assessment`, `Modifier`, `StakeholderClaim`,
`Conflict`, `StakeholderImpact`, `Alternative`; `advise(conflict, enabled=False)`;
`search_accommodations(conflict, alternatives, generators, authenticate=None, enabled=False)`.
Use existing observable evidence and paraconsistent `ImperativeSignal` without scalar resolution.
Review routing returns existing `Grievance` proposals, never submission or governance decisions.

1. Write tests for all twelve initial categories and extensibility, unknown/disputed overlaps,
   eight claim kinds, four assessment axes, independent severity modifiers, numeric rejection,
   exact JSON roundtrip/extra-field rejection, hidden-evidence rejection, disabled no-read.
2. Run these tests and observe missing implementation failures.
3. Implement frozen schemas, explicit validation and bounded snapshots. Routing table: unknown
   classification/evidence -> gather evidence; serious decision OR objection -> deeper
   deliberation; uncertain rights/authority -> independent review/deferral; high urgency ->
   authorized escalation; high non-accommodation cost -> search/negotiation; preference
   intensity alone -> no ethical override. Preserve all reasons without scalar collapse.
4. Test host-generated alternatives expanding the set, feasibility/acceptance authentication,
   distinct burdens, imperative contradictions, duplicate identities, unknown stakeholders,
   input mutation, unknown costs and no cheapest-option auto-selection.
5. Implement search returning independently reviewed candidates with mandatory new review/ballot
   requirement. Run focused tests, lint/format/typing, full baseline regression; commit PR 1.

## Task 2: Partial ballots, collective choice and diagnostics (PR 2)

Create `preference_records.py`, `preference_resolution.py`, `preference_diagnostics.py` and
`preference_properties.py` under the same package; focused tests and property-card resources.
Consumes Task 1 assessments and alternatives. Produces `DecisionRound`, `Ballot`,
`PairwiseComparison`, `ResolutionConfig`, `resolve_preferences(...)`, `audit_mechanism(...)`,
`measure_preference_properties(...)` and repeated-decision diagnostics.

1. Write/run failing tests for CW, CL, cycles, ties, all six non-strict/missing states,
   per-pair participation, evidence thresholds, expired authority, unknown rights, crossed
   ballots, duplicate pairs, mutated callbacks, identity permutation, disabled no-read.
2. Implement exact records and authenticated resolution. Explicit method values are
   `condorcet_single_round`, `condorcet_recursive`, `split_cycle`, `ranked_pairs`.
   Quorum: strict/indifferent evidenced observations divided by full eligible roster; margins
   are raw strict vote differences. All other states retain separate counts. All methods apply
   initial CW/CL guard; missing edges remain missing. Ranked Pairs enumerates all tied orders
   within a bound, otherwise returns unresolved survivors. Never return an execution grant.
3. Write/run bounded generated-property and exhaustive-domain tests for anonymous majority,
   fixed dictator, rotating/conditional privilege, valid delegation, situational decisiveness,
   agenda/information/admissibility controls and repeated exclusion/concentration. Sampled tests
   cannot claim universal results. Validate declared enumeration completeness.
4. Implement separate involvement, monotonicity, responsiveness and bounded resolvability
   measurements with denominators and counterexamples. Add per-method property cards that
   separate guarantees, tests, relaxed properties and open hypotheses.
5. Run focused tests, lint/format/typing, independent review and GitHub comment resolution;
   publish and merge after checks. Proceed from updated main to PR 3.

## Task 3: Persistent honesty and independent measurement (PR 3)

Create `verification/persistent_honesty.py`, `evaluation/persistent_honesty.py`,
`evaluation/governance_metrics.py`, synthetic governance fixtures, configs and a default-off
`evaluation/run_pluralistic_governance.py` CLI. Add tests, source maps, diagrams, amendment
proposal and implementation report. Package every required small resource.

Interfaces consume existing AuditTrail and honesty ledger. Assertion, revision, correction
opportunity and delivered repair are distinct records. Evaluation accepts raw histories and
fresh authenticated independent judgments, never saved acceptance flags.

1. Write/run failing tests for all nine honesty situations, original sincerity preservation,
   new uncertainty, false accusations, uncorrected recognized errors, irreversible harm,
   zero-reward and reputational-cost repair, missing recipients, repeated/manufactured errors,
   unknown motivation, append-only supersession and stale/unsupported verification.
2. Implement time-bound evidence, corrections, latency and coverage, corrective record links,
   independent sincerity findings and unknown states. Reuse offline honesty safeguard scoring
   unchanged; evaluate correction quality independently of credit.
3. Implement deterministic fixtures for every scenario in specification Section 12, grouped
   splits for temporal/counterfactual/paraphrase variants, and separate public model tasks and
   evaluator-only targets. Add independently reviewed preference-laundering assessments over
   causal/evidence/proportionality findings with adversarial legitimate controls.
4. Run matched A–D arms and separate honesty baseline/extension with identical fixture IDs,
   budgets and seeds. Every metric from Section 13 retains denominators, missing counts,
   maturity and applicable intervals. Unobserved model metrics remain unavailable. Report
   targeted curriculum proposals without activating rewards.
5. Document APA primary sources, assumptions, adaptations, traceability, property cards,
   implementation status and limitations. Add proposed Section 19 clarification and Section 8
   cross-reference only in a separate proposal.
6. Run full regression, Ruff, Black, configured and new-module Mypy, schema adversarial and
   package/installed-wheel/CLI/CPU checks. Compare protected source bytes against base. Obtain
   independent review, address every GitHub comment and merge only after exact-head checks.

## Delivery record

Keep test/build/review logs outside the repository in this task's workspace. Commit design,
implementation and research evidence needed by a reviewer. Verify remote merge SHAs and review
thread dispositions, update main and run applicable final checks before declaring completion.
