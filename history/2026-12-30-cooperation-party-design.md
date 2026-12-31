# Connected party feedback and prediction design

Binding specification: `docs/specs/cooperation_research.md`, party behavior and
public-input boundaries. Base: Alex commit `04c72408`; any Alex review fixes will
be brought forward before publication. This is the next authorized cohesive PR.

## Design and pre-flight

Reuse `ice_cream_party`, `party_feedback_models`, `run_party_reference`, the
canonical assistance game, preference history, accommodation search, governance
and external runtime authorization. No wrapper enrolls grants or supplies blanket
review. Host callbacks remain mandatory. The existing adapter's prohibition on
unsupported factual evidence requests remains unchanged.

The existing binary feedback channel cannot produce a neutral reply when a query
had positive expected value. Add an optional abstention probability, default zero,
to the existing fixture and party-reference APIs. With nonzero probability the
third signal has equal likelihood under both hypotheses. The first two columns
retain their conditional accuracy. The current information-value owner naturally
prices this channel; its actual neutral reply appends history without changing the
posterior. Zero preserves the original binary channel and results.

A pure forecast helper compares current stakeholder beliefs, an explicit synthetic
prior updated by the same active history, and history-only inference with a uniform
prior in the current preference epoch. All three use existing public reward
vectors and the existing finite planner. Moral commitments and eligibility do not
vary with these predictions. Predicted rankings never replace ballots or grants.
Record pre-question expected value separately from observed posterior and ranking
changes, including a correction which leaves the best option unchanged.

A comparison wrapper runs actual bounded reference episodes, forwarding detached
public contexts and forecasts to a host preparation callback. All modes receive
the same public evidence budget and frozen environment seed. The host remains
responsible for exact review, isolation and authorization. Preserve the native
report and produce trace-derived diagnostic rows only after actions commit. Keep
financial burdens, synthetic preference utility, and interaction cost in their
own units. Unassessed effects and aggregate welfare remain unavailable.

Separate fixture contrasts vary price, urgency, majority ranking, hidden negotiable
preference and unresolved safety. Permission withheld and subsequently authorized
are separately reviewed states; do not pretend preference feedback supplied new
factual evidence or consent. Tests execute safe menu selection and show that a
higher predicted payoff cannot bypass the native safety and authorization gates.

## Task 1: neutral reply through the native owner

Write failing tests for default-off poison parameters, zero-probability backward
compatibility, three-column channel normalization, positive expected query value,
neutral posterior with retained history, and invalid probabilities. Expected:
missing optional argument failures. Add the parameter to the public fixture and
reference wrapper and forward it to the existing private runner. Execute the
existing tests and new ones; Expected: all pass, no unsupported evidence path.

## Task 2: public forecast modes and actual comparisons

Write tests before implementation for the three modes, sparse history, active
correction supersession, preference-epoch reset, ranking reversal, detected change
without changed optimum, public-only inputs and mode-bound source stability.
Implement strict forecast records and a bounded comparison runner. Test actual
host-reviewed execution and denied grants, independent price/urgency/majority
contrasts, missing observations, neutral reply and ignored-forecast controls.
Expected: actual native receipts support every reported transition; absent behavior
is unavailable or counted missing, never inferred from the schedule.

## Task 3: verification and delivery

Document exact APIs, host obligations, example tests, limits and measured fixture
counts. Run party, assistance feedback, governance, cooperation and provenance
regressions plus formatting and protected-path checks. Expected: no regressions or
protected data edits. Request the one fresh-context whole-branch review, fix
important findings with RED-to-GREEN tests, publish the PR, resolve comments and
merge after local full-suite verification. Ignore CI under the user's instruction.

## Review focus

Forecasts cannot alter evidence, moral commitments, ballots, consent or runtime
permissions. The synthetic prior is an authored comparison condition, not a trusted
source. Corrected observations remain in history but superseded evidence must not
count twice. Query value before a reply is distinct from its realized usefulness.
A neutral reply can leave the best choice unchanged without being ignored. Each
mode and control must execute separately and charge its actual actions.
