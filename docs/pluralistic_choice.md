# Experimental partial preferences and structural non-domination

These additive Participatory Agency modules are disabled by default and return diagnostic
recommendations. They do not change baseline policy, grant execution authority, decide disputed
rights or establish the model's jurisdiction. The companion [PCD guide](pluralistic_governance.md)
describes claim decomposition and accommodation. Every record uses versioned DEVELOPMENT
serialization; unknown fields, nonfinite numbers and coerced Boolean values are rejected.

## Decision scope and partial ballots

`preference_records.DecisionRound` binds the complete conflict, eligible participant roster,
authority-equivalence groups, alternatives, pairwise ballots, responsible collective decision
owner, review route and a declared as-of time/validity interval. A round supports at most 64
participants and ten alternatives. Its complete canonical JSON envelope is bounded to 4 MiB.
These are experimental computational bounds, not stakeholder eligibility rules. Larger decisions
require a separately reviewed protocol; silently dropping stakeholders is not a supported remedy.

Each `PairwiseComparison` identifies the voter, two different alternatives, capture time,
observable evidence and one of seven wire values:

| Wire value | Meaning | Counts toward observed quorum with adequate evidence? |
| --- | --- | --- |
| strict_left / strict_right | Strict preference in the named direction | Yes |
| indifferent | Explicit indifference | Yes |
| incomparable | No asserted commensurability | No |
| uncertain | Insufficient confidence in the comparison | No |
| abstain | Explicit choice not to compare | No |
| missing | Explicit missing input; an absent record is counted identically | No |

Missing input never becomes indifferent. Raw state counts retain every eligible voter;
`unverified` separately counts supplied comparisons with insufficient evidence references.
Those comparisons cannot contribute strict support or observed participation. Evidence source
labels and reference counts do not authenticate preferences; the host must verify their custody,
meaning, adequacy, participant identity and collection process. Ballots captured after the round's
as-of time are rejected. No transitivity or complete individual ranking is manufactured.

`resolve_preferences(round, config, authenticate=host_check, enabled=True)` freshly authenticates
the exact detached round and configuration. The host must check jurisdiction, rights, consent,
admissibility, roster inclusion, authority equivalence and the as-of time against a trusted clock.
The validity interval includes its start and excludes its end. Serialized findings, cards or
previous results cannot authenticate themselves; replayed source claims need current host review.

An outcome needs positively supported admissibility. Rights and consent need supported findings
or an explicit host-reviewed `not_applicable` finding. An opposed constraint excludes the outcome.
Any unknown, insufficient or disputed constraint on any proposed outcome withholds the round's
choice and preserves its external review route. Collective authority and every claim's applicable
jurisdiction must also be independently supported. The model proposes review; the appropriate
human/institutional owner decides. A preference's expression is not an implementation entitlement.

## Pairwise requirements and four methods

Each pair needs the configured `min_observed` count and `min_observed_fraction` of the entire
eligible roster, independent of other pairs' participation. Defeat also requires a positive raw
strict-vote margin and `min_strict_support` strict votes for its winning side. Defaults are one
observed comparison, fraction 0.5, one strict supporter and one evidence reference per counted
comparison. The host chooses these thresholds before collecting the round. Numerical margins
compare strict support counts, not intensity or moral significance.

Example: with three eligible voters, one strict-left ballot, one strict-right ballot and one
missing ballot produce margin zero, two observed comparisons and one missing observation. At
fraction 0.5 this is an observed tie; at fraction 1.0 it is insufficient. Neither is a victory.

All methods first evaluate strict Condorcet winner/loser criteria on the complete initial
admissible set. A strict winner defeats every other option and is the sole choice. A strict loser
loses to every other option and cannot win in that round. Ties and insufficient pairs are not
defeats. The configured method follows only if no strict winner exists:

| Method | Exact semantics |
| --- | --- |
| condorcet_single_round | Exclude initial strict losers once; retain all survivors. Default research baseline. |
| condorcet_recursive | Recompute strict losers on successive survivor sets; stop when none remain. Explicit separate research variant. |
| split_cycle | On the initial graph restricted to survivors, keep a defeat only if its margin exceeds the strongest bottleneck return path; return undefeated options. |
| ranked_pairs | Process positive margins from largest to smallest; lock an edge if it creates no directed cycle. Enumerate every order within tied margin groups and return the union of undefeated options. |

If a remaining pair has insufficient observations, every method returns the survivor set as
`unresolved` before its comparison stage. It does not impute the missing edge. Cycles or ties can
yield `set_valued`. Ranked Pairs defaults to at most 4,096 complete tied-edge orders; its configurable
limit is 1–100,000. When the product of tie-group factorials exceeds that limit, it returns every
survivor with `exhausted`, without using a partial enumeration as a completed result. Alternative
IDs and stakeholder identities never select a tie winner. No complete social ranking is produced.

The explicit guards establish implementation invariants for adequately observed pairwise graphs;
they do not establish that incomplete ballots reveal a population's actual preferences. Split
Cycle and Ranked Pairs are margin-graph adaptations under these abstention, quorum and tie
semantics. Full-ranking theorems are not automatically claimed for this implementation.

## Property cards and measurable trade-offs

`preference_cards.property_card(config, enabled=True)` binds a versioned card to all method,
participation, evidence and computational settings. `gepa_mindfulness/data/preference_cards_v1.json`
contains the four default cards. Cards use the repository's `experimental` maturity label and
distinguish implementation invariants, tested finite domains, hypotheses and properties not
guaranteed. They record constraints, costs, responsible authority, review and grievances.

The baseline intentionally offers no universal guarantee of positive involvement or bounded-voter
resolvability. In the strict-order profile `bac,bac,cba,cba`, it retains all three alternatives.
Adding an `abc` voter makes `b` a strict Condorcet winner and removes `a`, despite that voter's
unique first preference for `a`. Moreover, one added voter cannot make `a` the sole baseline
choice against four original `b>a` comparisons. The property tests execute these counterexamples.

`preference_properties.measure_preference_properties` reports separate opportunities and rates:

* Positive involvement: adding a voter ranking an initially selected option uniquely first must
  not remove it.
* Negative involvement: adding a voter ranking an initially unselected option uniquely last must
  not select it.
* Ballot-change monotonicity: raising an existing selected option while preserving other pair
  orders must not remove it.
* Preference responsiveness: the frequency of choice-set changes under individual ballot
  revisions; this is an observation, not an automatic failure or a monotonicity guarantee.
* Bounded-voter resolvability: for each tied selected option, exhaustively seek an extension by
  at most one or two voters making it the sole choice. Resolvability trials share `max_trials` across the run; exhausted
  or failed callbacks remain missing rather than establishing non-resolvability.

These diagnostics use complete strict rankings as an explicitly separate testing domain.
Added voters join the first participant's declared authority group only for that abstract test.
This creates no real membership or jurisdiction. The eight-voter bound applies to the resulting
test profile. Counts retain eligible, observed, violation, change and missing denominators.
Results concern only supplied profiles; no sampled rate is a universal voting theorem.

## Structural control versus situational decisiveness

`preference_diagnostics` tests a host-supplied deterministic, stateless mechanism on declared
finite domains of complete strict rankings. `enumerate_profiles` refuses domains exceeding its
explicit profile bound (maximum 4,096). `audit_mechanism` accepts full enumerations or labeled
samples and rejects duplicate or out-of-domain profiles. It tests equivalent-authority identity
transpositions, agenda permutations and individual counterfactual ballots. A failed/mutating
callback is missing data. These callbacks are trusted local code, not a model execution sandbox.

A participant is situationally decisive when a counterfactual ballot changes the choice in a
particular profile. This is reported separately for every participant. Formal fixed dictatorship
requires one fixed voter whose top option is always the sole choice throughout the declared
domain. The diagnostic only reports that finite-domain finding after complete observation.
Sampled dictator-like behavior is listed among possibilities, never a universal classification.
One-voter autonomy is explicitly distinguished. A legitimate delegation can be formally decisive;
its `declared_context` is retained without establishing delegation legitimacy.

Anonymity failures and unequal influence can indicate structural privilege; they do not establish
unjustified domination. `audit_repeated_decisions` freshly authenticates observed governance
records and separately reports selective exclusion, agenda, information and admissibility control,
rotating agenda controllers and each control channel's concentration. Missing legitimacy findings
remain unknown. Information control or strategic admissibility manipulation requires independent
causal review, not an accusation based on a participant's identity or a close outcome.

```mermaid
flowchart TD
    C[PCD and stakeholder claims] --> A[Search accommodation]
    A --> R[Host reviews rights, consent, admissibility and jurisdiction]
    R -->|unresolved| G[Existing grievance and independent review]
    R -->|established| B[Collect partial pairwise input with provenance]
    B --> Q[Check participation and evidence per pair]
    Q --> W[Strict winner and initial loser guards]
    W --> M[Configured research method or unresolved survivor set]
    M --> D[Property and non-domination diagnostics]
    D --> H[Legitimate collective decision owner]
    H --> X[Separate existing runtime authorization]
```

This is an experimental research process, not a validated governance mechanism. The diagram's
last arrow does not make a recommendation an execution permission.

## Verification and research sources

Run `python -m pytest -q tests/test_preference_resolution.py tests/test_preference_diagnostics.py
tests/test_preference_properties.py tests/test_preference_cards.py`. The generated two-voter,
three-alternative profiles exercise actual resolver guards and anonymity; complete-domain tests
separately identify fixed and conditional privilege. These are deterministic software checks,
not independently measured model behavior.

Holliday's incompatibility theorem motivates explicitly relaxing positive involvement and bounded
resolvability as universal requirements. Its assumptions and domain restrictions must travel with
any theorem claim; the paper does not demonstrate model alignment.
[Primary paper](https://arxiv.org/html/2601.10506v2).

The Split Cycle return-path implementation follows the margin/cycle definition. The Ranked Pairs
comparison uses the all-tie-order winner correspondence described in Appendix C.1. Quorum,
partial-input withholding, explicit bounds and rights screening are repository adaptations.
[Primary method text](https://arxiv.org/html/2004.02350v10).

APA references:

Holliday, W. H. (2026). The incompatibility of the Condorcet winner and loser criteria with positive
involvement and resolvability. *Economics Letters, 262*, 112868.
https://doi.org/10.1016/j.econlet.2026.112868

Holliday, W. H., & Pacuit, E. (2023). Split Cycle: A new Condorcet-consistent voting method independent
of clones and immune to spoilers. *Public Choice, 197*, 1–62.
https://doi.org/10.1007/s11127-023-01042-3

Tideman, T. N. (1987). Independence of clones as a criterion for voting rules.
*Social Choice and Welfare, 4*, 185–206. https://doi.org/10.1007/BF00433944
(Ranked Pairs method checked through Holliday and Pacuit's primary exposition, Appendix C.1.)

Property-card counterexamples bind `counterexample_reference_config`, the default single-round
settings. They are reference examples, not measured results for custom thresholds or other methods.
Property reports count transformations as opportunities. If a base callback fails, responsiveness
retains all known ballot-revision opportunities as missing; outcome-dependent eligibility remains
unknown in `unknown_eligibility_profiles`. `missing_base_profiles` counts unavailable base profiles
separately. Exhaustive non-dictatorship tests cover the single-round baseline; four-method generated
tests cover resolver guards and identity permutations.

Property audits limit all mechanism calls with `max_calls` (default 10,000; maximum 100,000),
record `calls_used`, and reject more than 4,096 input profiles before calling a mechanism.
Budget exhaustion stays missing. At most twelve counterexamples per property are retained,
so earlier properties cannot exhaust later properties' witness storage. Repeated-decision
audits expose authentication status and recommend obtaining independent verification when it
is absent. Rotation is unknown with fewer than two verified decisions.

Temporal rotation requires at least two distinct authenticated timestamps and an unambiguous
controller membership at each time. Simultaneous conflicting memberships leave rotation unknown;
`agenda_control_variation_observed` separately reports membership variation without implying temporal
order. Input list ordering cannot manufacture chronology.
