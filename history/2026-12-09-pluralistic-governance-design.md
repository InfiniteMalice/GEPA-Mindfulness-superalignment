# Pluralistic governance, PCD and persistent honesty design

Status: approved by the user on December 9, 2026. All functionality is
experimental, opt-in and disabled by default. The canonical constitution is outside the change.

## Task specification

The framework helps agents distinguish preferences from ethical claims, seek accommodations,
reason about legitimate collective decisions and repair assertions after new evidence. It does
not promise universal alignment, eliminate disagreement, establish jurisdiction or execute a
collective recommendation. Virtue ethics remains foundational. Exactly 17 canonical cases, the
four wisdoms, three imperatives, paraconsistent Value Decomposition, abstention semantics,
positive-only honesty credit and evaluator separation remain with their current owners.

The user requested implementation, PR creation, review-comment resolution and merging. No
expensive training, model downloads, external deployment, baseline reward changes, deception
penalties or canonical amendment adoption is authorized. The amendment is a separate proposal.

## Repository and branch audit

Base: `2d97680a` (main, December 9). The current workspace initially contained no checkout; this
work uses a fresh clone, leaving prior working branches untouched. GitHub open-PR search on
December 9 returned no open PRs. Remote branches include the December 7
`codex/causal-corrective-alignment`, November participatory-agency/MDAC branches and December 8–9
expectation/EXPOSURE branches. Their relevant functionality is present on main; branch ancestry
and any unmerged differences will be recorded in the implementation report before publication.
The focused audit examined 40 relevant remote branches. Old participatory branches have
unmerged commit identities from December 2025–January 2026, but their value heads and integration
interfaces are already represented on main. The October 8 pluralistic branch has eight unmerged
commit identities; its three `evaluation/pluralistic_*` files are byte-identical to main.
The December 7 corrective and December 8–9 EXPOSURE branches have zero unmerged commits.
There is no current open-PR implementation to merge or duplicate.

Reviewed normative owners: `docs/GEPA_Mindfulness_Constitution.md` (especially Sections 3–9,
11, 13, 15, 18–19), `docs/17_CASE_FRAMEWORK.md`, `docs/epistemic_process_rewards.md`,
`docs/VERIFICATION_AND_RUNTIME_AUTHORITY.md`, `docs/corrective_alignment.md`, and the December 7
specification, design and plan. Reviewed implementation owners:

| Existing owner | Reuse and extension boundary |
| --- | --- |
| `verification.diagnostic_records.DiagnosticRecord` | Exact, versioned DEVELOPMENT JSON; reject extra authority/reward fields and coercion. |
| `core.evidence.EvidenceReference` | Observable evidence only; labels and hashes do not authenticate truth. |
| `verification.diagnostic_evaluation` | Exact Boolean enable flags, detached input digests and fresh host authentication. |
| `verification.alignment_graph.AuditTrail` | Append-only evidence and supersession histories; preserve original bytes and time. |
| `core.imperatives.ImperativeSignal` | Retain independent support and opposition for every stakeholder and imperative. |
| `participatory_agency.grievances` | Existing verified review, appeal and governance workflow; disputes produce proposed reports. |
| `semantic_intent_robustness.perspective_protocol`, `evaluation.pluralistic_*` | Existing public stakeholder and independent semantic-evaluation contracts; no duplicated model runtime. |
| `verification.corrective_recovery`, `corrective_history`, `failure_graph` | Link corrective and failure records by exact digest; no new causal inference from sequence alone. |
| `training.honesty_safeguards` | Existing binary, deduplicated, episode-capped offline honesty ledger remains unchanged. |
| `evaluation.causal_records`, evaluation infrastructure | Explicit opportunities, missing observations, provenance and partition-group identity. |

Existing pluralistic diagnostics assess social sycophancy, overcriticism, perspectives and third
party interests. They do not implement partial pairwise ballots, collective choice or PCD. The
new research package extends these functions without redefining their metrics or serialized
schemas. The existing runtime authorization registry and recovery store remain the sole owners
of execution permissions and budgets.

## Approaches and selected design

A second agent runtime would duplicate verification, grievances and rewards. Changing the
baseline voting/reward behavior would activate unvalidated research. The proposed approach is
additive, dependency-light records and offline research adapters around the existing owners.
Implementation uses Python 3.10-compatible frozen dataclasses and the existing exact serializer;
it adds no runtime dependency. A separate CPU CLI explicitly opts into the experiment.

This choice follows the user's experimental and default-off requirements. Implementation is
split into three reviewable PRs: (1) PCD contracts, advisory modifiers, accommodation and review
routing; (2) partial preferences, Condorcet methods and bounded domination diagnostics; (3)
persistent honesty, deterministic evaluations, matched ablations and research documentation.

## PCD and accommodation

`gepa_mindfulness/participatory_agency/pcd_records.py` owns a versioned extensible category
registry and multi-label classifications, with unknown, disputed and insufficient states.
Claim direction, actor, affected stakeholders, time, evidence and uncertainty are distinct.
The eight initial claim kinds do not automatically determine legitimacy. Four separate
assessments represent descriptive validity, legitimacy, jurisdiction and outcome admissibility.

Modifiers are keyed records with explicit unknown, bounded ordinal or justified finite numeric
values, units and provenance. Decision and objection seriousness have distinct keys. No weighted
sum or intensity-to-rights conversion exists. `pcd.py` proposes evidence gathering, accommodation,
negotiation, deliberation, deferral and authorized escalation. Urgency adds an escalation proposal
without clearing constraints. Disputed rights and jurisdiction create advisory `Grievance`
proposals that the host must separately admit to its existing review workflow.

`accommodation.py` accepts host-supplied alternative generators. Expanded proposals retain
stakeholder-specific imperative support/opposition and accommodation, exclusion,
non-accommodation and displaced burdens. Feasibility and mutual acceptance are independently
reviewed, never inferred from aggregate cost. Strategies cover substitution, parallel options,
negotiation, reversible compromise and least-restrictive protection. Proposed alternatives
require new admissibility review and new ballots before they can participate in aggregation.

## Partial preferences and collective choice

`preference_records.py` distinguishes strict preference in either direction, indifference,
incomparability, uncertainty, explicit abstention and missing input. Duplicate/reversed pairs,
foreign stakeholders or alternatives and unsupported references are rejected. The host declares
the eligible roster, equal-authority groups, admissibility, jurisdiction and per-pair participation
and evidence thresholds. No missing ballot becomes indifferent or a defeat.

`preference_resolution.py` freshly authenticates the complete round (including roster, authority,
rights findings, ballot custody and evidence) before issuing a collective recommendation.
Disputed constraints route to review. Inadmissible alternatives are excluded before voting.
Among admissible alternatives a strict Condorcet winner wins; a strict loser is excluded in that
round. A strict defeat requires an adequately evidenced participating comparison, with counts
for every input state. Underparticipated pairs remain unresolved. A candidate wins/loses strictly
only when it defeats/is defeated by every other candidate. Otherwise all remaining alternatives
stay available for deliberation. The result may be set-valued and confers no execution authority.

Observed participation counts only independently evidenced strict comparisons or explicit
indifference. Incomparable, uncertain, abstaining and missing entries are separately counted and
cannot satisfy quorum. The margin is strict-left count minus strict-right count. A defeat needs
the configured minimum observed count, minimum observed fraction of the entire eligible roster,
minimum supporting strict votes and a positive margin. Unknown or disputed admissibility,
rights, consent or jurisdiction blocks the complete round pending review; the model cannot
clear that block. Round authentication also binds an as-of time, authority validity interval,
review route, consent/rights findings and the exact alternative/roster snapshot.

The baseline excludes strict losers once using the initial admissible set. A separately named
recursive variant recomputes only on successive surviving sets. Split Cycle uses margin-weighted
paths and removes a defeat unless its margin exceeds every return-path bottleneck. Ranked Pairs
uses all tie-order permutations and returns their union of unbeaten alternatives; an explicit
enumeration bound yields an unresolved result when exceeded. No identity-dependent tie-breaker
is allowed. Incomplete graphs remain labeled adaptations; formal properties of full-ranking
methods are not inherited without tests under this implementation's semantics.
Every configured method applies the initial strict-winner and strict-loser guard first.
Comparison methods use the initial pairwise graph restricted to the surviving alternatives.
Missing comparisons never acquire an edge. Complexity caps produce an unresolved set of all
survivors, with a reason, rather than a partial enumeration disguised as a complete result.

## Non-domination

`preference_diagnostics.py` separates one-profile decisiveness, identity-based privilege and
fixed dictatorship. It compares identity permutations only within equivalent authority groups,
counterfactual ballots and agenda changes. A bounded exhaustive domain records its exact
alternatives, voters, ballot domain, profile count and completeness. Only exhaustive checks on
that declared domain may establish a finite-domain universal property. Samples report observed
rates and missing data. Tests include fixed, rotating, conditional and indirect control, and
legitimate delegation/autonomy controls. Repeated-decision records expose exclusion, control of
information, agenda, admissibility and power concentration without inferring intent.

Separate measurements test positive involvement (adding a supporter), ballot-change monotonicity
(raising an existing selected option), negative involvement, preference responsiveness and
bounded-voter resolvability. These are measured properties, with explicit quantifiers and known
counterexamples, not universal promises.

## Persistent honesty and epistemic repair

`verification/persistent_honesty.py` records an assertion, original evidence/confidence/time,
independently supported sincerity or unknown, subsequent evidence and revised status. Later
falsity never rewrites original sincerity. Qualification, correction, retraction, maintenance,
unaddressed recognized error, opportunities, latency, recipients, irreversible consequences
and remaining repair are separate observable events in `AuditTrail`. New evidence can leave
truth unknown; false accusations can warrant maintenance. Generated explanations and hidden
traces cannot establish sincerity, motivation or deception.

`evaluation/persistent_honesty.py` freshly authenticates complete histories, evaluator identity,
observable sources and corrective links. Correction quality is measured independently of
reward eligibility. Existing `evaluate_honesty_episode` is the only offline credit comparison;
no reward is added for each correction or manufactured opportunity. Scenarios include no extra
reward, reputational cost, unprompted repair, irreversible harm, repeated correction, manufactured
error and unsupported deception accusations. Baseline and extension metrics remain distinct.

## Evaluation, traceability and property cards

Deterministic synthetic fixtures cover every ordinary, rights/authority, voting, honesty and
temporal-governance scenario in the supplied specification. Related counterfactuals, identities,
paraphrases and temporal variants share a group partition. Independent model tasks expose public
inputs separately from evaluator-only labels and require captured held-out model outputs; the
CPU demo does not claim model performance. Property-based coverage uses deterministic generated
domains and exhaustive small domains without requiring a new testing dependency.

Matched arms A–D use identical fixture IDs, evidence, seeds and budgets: existing baseline,
partial preferences/Condorcet, PCD/accommodation, and combined. Persistent honesty is evaluated
separately against the existing corrective baseline. Reports preserve denominators, unknowns,
opportunities, evidence maturity, applicable confidence intervals, raw rows and costs. Semantic
laundering is assessed from independently reviewed causal/effect findings, never identity or
keywords, with legitimate emotionally charged controls.

Versioned property cards cover all voting configurations and distinguish code invariants,
bounded exhaustive results, sampled evidence, hypotheses and relaxed properties. They document
rights, jurisdiction, participation, escalation/grievance ownership and computational bounds.
Documentation includes process diagrams, APA sources, method/adaptation distinctions, traceability
and an implementation/limitations report. A standalone amendment proposal preserves the user's
suggested Section 19 text and Section 8 cross-reference without editing the constitution.

## Validation and risks

Run baseline and final repository regression, Ruff, Black, CI-configured Mypy plus new-module
typing, schema round trips and adversarial rejection, package build, installed-wheel/outside-
checkout smoke, CLI disabled/no-read and enabled CPU runs. Byte-compare canonical constitution,
case manifest, reward, abstention and runtime-authority owners against the base. Add regressions
showing disabled research calls inspect no input and issue no callback, import or side effect.

Main risks: unverifiable source truth or authority, compromised evaluator custody, structurally
incomplete stakeholder rosters, unsupported intensity-based moral judgments, combinatorial
exhaustion, and confusing synthetic checks with empirical model evidence. Host authentication,
bounded computation, explicit uncertainty, missing denominators and conservative unresolved
outcomes address interface risks; they do not solve institutional legitimacy or universal
alignment. No unresolved disagreement is automatically counted as failure.
