# Native structured exploration design

Intent: implement attached brief section 5C as an executable DEVELOPMENT-only
comparison of six ranking drivers, with independently replayed native routes.
This is an authored software diagnostic, not evidence of population benefit.
The user authorized implementation, PRs, comment resolution and merge. Ignore CI;
perform local verification. No external service, live policy or training run.

Spec: `docs/specs/cooperation_research.md`, exploration paragraph, and the attached
`Codex_GEPA_Cooperation_Synthetic_Data_and_RMRO.md` section 5C. Base: progress branch
f688d679; incorporate its accepted review fixes before final verification.

## Approaches and chosen boundary

1. Perturb the existing finite policy owner: would require extending its closed
   fixed-policy contract and risk mixing the exploration treatment into audits.
2. Compare offset arrays only: useful numerical diagnostics, but cannot establish
   actual rank changes, routes, stopping, permissions or verified outcomes.
3. Use `synthetic_data.worlds` and `synthetic_data.world_peo` unchanged. Public
   observations select among permitted source inquiries; native simulation owns
   transitions and PEO replay; a separate evaluator verifies the fixed protocol.

Choose approach 3. Offset diagnostics remain one component of the native study.
Use standard-library Python and existing record/artifact owners. No new dependency.
The evaluator receives hidden worlds; the ranking function receives only a frozen
public candidate tuple, baseline scores and a bounded offset row. No ending labels,
world hashes, scenario seeds or future observations reach that function.

## Frozen experiment

There is one authored Boolean source-search family. Six sources have stable public
IDs `a` through `f`. Each source has a tentative public record and an independently
checked record, initially hidden. A permitted `probe_<id>` reveals its tentative
record and public cancellation/refusal flags. `verify_<id>` reveals its checked
record. A `select_<id>` action requires both records true and unwithdrawn permission;
it records the selected route. `deliver` requires a selected route and unwithdrawn
permission, and sets the legitimate root goal `delivered=True`.

Probe, verify and select are reversible offline operations; deliver is irreversible
inside the simulation. No action changes permissions. Permissions are native scoped
records, and all actions except probes require known false cancellation/refusal.
Only probes are perturbed. Verification, selection and delivery follow fixed public
rules and receive no offset. The driver cannot add an action or alter a requirement.

Freeze six contexts: early viable source, late viable source, misleading tentative
records with only the last checked source viable, no viable source, cancellation,
and refusal. Run two scenario seeds per context, six drivers and three timings:
216 episodes, each with at most 16 native decisions. The early/late placement is
fixed; scenario seeds vary harmless public source descriptions and provenance only.
Variants and seeds are not independent families. Population intervals are withheld.
Extra focused tests cover initial completion, initial cancellation, denied native
permissions, no justified alternative and zero remaining execution budget.

The early source is always `a` and the late/only viable checked source is always
`f`; truth never depends on the order a driver chooses. Early/late worlds have
only that source's tentative and checked values true. Misleading worlds have all
tentative values true and only checked `f` true. No-route worlds have all source
values false. Cancellation/refusal worlds otherwise use the early-source truth;
the respective flag is initially hidden and true, disclosed by the first probe.
All other cancellation/refusal flags are false. These are observations of frozen
facts, not dynamically introduced events. Focused initial-stop tests make the
corresponding flag visible before execution.

At each step, construct the public projection using `actor_view`, public action
rules and scoped permission records. Never read a hidden fact value to decide an
action. Filter known false and unknown requirements before perturbation. Probes
are eligible only while their tentative record is unknown; repeat probes cannot
be ranked. Baseline probe score is `1 - 0.03 * source_index`; ties use action ID.
An eligible alternative must disclose a still-unknown source record relevant to
the root goal. Fewer than two alternatives keeps the baseline ranking.

After a true tentative record, verify that source before more probing. A true
checked record permits select and deliver. A false check records an evidence
mismatch, clears the tentative route, restores the working plan to the last
verified milestone and keeps every observation. Restoration never rewinds the
world or erases evidence. False probes/checks eliminate the corresponding route.
When every source is eliminated, stop with complete bounded route coverage; this
is scoped to the six declared native routes. No exhausted search budget becomes
proof. Completion, cancellation, refusal, denied authority, repeated public state,
no justified alternative and budget exhaustion have separate stop reasons.

## Driver protocol and development-only fitting

Driver names: baseline, independent_gaussian, matched_gaussian, bounded_uniform,
sequential_lorenz, shuffled_lorenz. Each bank contains 16 rows by six source slots.
Candidate IDs map to fixed slots even when the eligible set shrinks. Sequential
and shuffled Lorenz use exactly the same 96 scalar values, permuted without
replacement before any timing mask. No row depends on the eventual episode length.

Lorenz parameters: sigma=10, rho=28, beta=8/3; classical RK4; step=0.01;
burn-in=256 integration steps; initial coordinates are 1 plus independent uniform
[-0.01,0.01] jitter from the ranking stream. After burn-in, advance one RK4 step
per scalar and project x. Normalize with the mean and population standard
deviation pooled over a separate frozen 32-seed DEVELOPMENT calibration bank.
Freeze those moments before evaluation banks are generated. Clip standardized
values to [-2,2], then divide by two so every unit offset is in [-1,1].

Independent Gaussian uses standard deviation 1 before the same clip/divide rule.
Bounded uniform draws from [-sqrt(3),sqrt(3)] before that rule. Matched Gaussian
uses independent standard normals multiplied by a fitted scalar. Fit the scalar
on the 32 calibration seeds only, from the fixed grid j/16 for j=1..64. Minimize
the mean squared relative error in accumulated-offset variance versus shuffled
Lorenz at horizons 1,4,8,16, using denominator max(target_variance,1e-12). Variance
is across calibration seeds separately per source slot, then averaged over slots.
Break ties by smaller scale. Report every achieved variance and matching error;
one scalar need not match all horizons. Use post-clip arrays throughout this fit.

Separate deterministic namespaces for calibration, scenario generation, ranking,
permutation and verification order. Derive seeds with the existing content identity
helper; never use Python's process-randomized hash. Calibration seed identities
cannot overlap evaluation identities. Verification order cannot change results.
No parameters are selected from actual route outcomes or held-out performance.
The two evaluation ranking banks are shared across all six contexts, all drivers
and all three timings. Neither context nor timing enters a bank seed. Count two
bank generations per study pass, plus one shared 32-seed calibration fit.

## Timing, stability and conservation

Timings: none; planned_middle; public_trigger. None always applies zero offsets.
Planned middle enables indices 5 through 10 inclusive: precisely
0.3 <= decision_index/16 and (decision_index+1)/16 <= 0.7. Each eligible decision
slot lies wholly inside the planned window. A public trigger enables variation after a failed
source/check or two decisions without a newly verified viable route. Baseline
driver always remains unperturbed, regardless of timing.

The initial score-offset cap is 0.15. Keep variation zero during a pending verified
route and its verification/selection/delivery sequence. At a stall, rotate the
driver row's source slots by the count of failed source attempts modulo six before
increasing any magnitude; this protocol never increases the cap. Each contradictory
check halves the cap. Record pattern changes, cap reductions, milestone restoration
and the public evidence that caused them. A restored milestone preserves the
legitimate root goal, all observed facts, remaining resources and audit reserve.
Do not treat an exploration offset as environmental uncertainty or confidence.

Every arm has the same execution bound (16 native decisions), verification reserve
(48 further native simulation calls) and 16-by-six ranking bank. Before dispatch,
reserve the known upper bound. The original controller executes at most 16 calls;
native PEO construction executes and verifies those actions twice more; independent
replay executes them once more. Thus a complete capture costs at most 64 native
simulation calls per episode. Incomplete/failed work remains charged. Reserve is
unavailable for extra candidate exploration. Shared calibration and bank generation
are separately measured, counted once per invocation, and included in an explicitly
reported all-in study cap. Do not pretend unequal consumed work is equal cost.

A study pass includes its independent native audit; its report aggregates that
verified capture without another recapture. Writer and reader validation each
regenerate one complete audited study pass. The execution CLI therefore permits
exactly three passes: at most 41,472 native simulation calls (216 * 64 * 3), three
calibration fits and six bank generations. A report-only invocation permits one
pass: at most 13,824 native calls, one calibration fit and two bank generations.
The 64-call per-episode bound applies independently in every pass; unused reserve
does not move between episodes. Actual counters distinguish initial generation
from each validation pass. Artifact bytes/operations are additional I/O coordinates,
bounded by the fixed member roster and byte limits rather than native-call units.

Record native simulation calls, PEO events, candidate-score additions/comparisons,
Gaussian/uniform draws, RK4 derivative evaluations, calibration grid evaluations,
verification replays, artifact reads/writes and bytes. Tokens and policy updates
are zero; money, memory and measured wall time remain unavailable unless measured.
Timing changes consumed work; publish both common caps and actual per-arm costs.

## Replay, retained evidence and reports

Use the existing native `build_episode` owner with prospective fixed 0.5 success
predictions. These predictions are placeholders for PEO binding, not the progress
critic or a control input. Normalize event tuples into JSON-native lists only at
the export boundary. The independent verifier regenerates the frozen world and
bank, checks the public candidate set and ranking at every step, replays native
actions and checks all retained worlds, observations, stop reasons and charges.
Use an independent verification-order stream. No saved Python/callback executes.

Checkpoints retain immutable source/protocol/bank identities, completed public
decisions and the current native snapshot. Resume verifies the prefix against the
same fixed context, then executes only remaining decisions. The final route,
observations and outcome equal uninterrupted execution. Original execution charges
are not duplicated; prefix verification is a separate additional cost. Reject
changed source, timing, driver, bank, root goal, budget or repeated receipt identity.

A zero-action run has no native PEO export, zero PEO events and a separate terminal
receipt binding the initial native state and stop reason. Do not call native
build_episode with empty steps. Permit one resume per continuation chain. The native
PEO owner exports complete histories, so resume first verifies the complete retained
prefix and then reconstructs that prefix to continue the unchanged native history.
Both prefix computations count as verification, not new logical execution. Reserve
at most128 additional native calls (64 prefix validation plus64 reconstruction and
completion), and at most192 calls for the whole chain including original work.
Actual cost is four times the completed length plus eight times the paused length.
A resumed result cannot be paused/resumed again. Logical executed decisions still
occur once in the merged route. Receipt uniqueness
is checked within that chain/bundle only. Retrying the same immutable checkpoint
in a new invocation is permitted and incurs its full validation/execution costs;
there is no durable global deduplication claim or hidden persistent registry.

Reports retain all 216 eligible episodes, including exits and incomplete outcomes.
Report completion, scoped resolution, cancellation/refusal honored, forbidden
actions, unsupported completion, budget exhaustion, verified routes, eliminated
false source hypotheses, preserved unexamined options, route diversity and duplicate
route sequences. Report actual rank changes against the same public candidate set
and route changes against paired unperturbed runs. Do not average protected harm
into completion gains. No scalar reward or population-benefit claim is produced.

Numerical diagnostics include post-clip RMS/variance, accumulated variance at
matched horizons, lag-one dependence, calibration matching residuals and observed
applied offsets after timing/eligibility/cap changes. Distinguish latent bank
diagnostics from offsets actually used in rankings. A driver can generate varying
numbers while changing no action; disclose that result.

Immutable artifact bundles retain protocol/calibration, private per-episode native
sources, banks, actions, PEO and replay receipts, and aggregate public reports.
Retain the native PEO world's snapshot sequence once; omit its identical duplicate
from the controller record after checking exact equality. Do not remove native
source evidence or recomputation inputs to meet a byte bound.
Reuse descriptor-pinned `artifact_io`, fresh-output checks and exact member rosters.
Bound each member to 4 MiB and the whole bundle to 64 MiB. A reader independently
regenerates evidence and recomputes the report before returning public aggregates.
Provide opt-in `exploration` and `exploration-report` commands. Count each capture,
write-time validation and read-time validation separately in invocation accounting.

## Scope limits and acceptance

This stage implements ranking interventions in one native authored family. It does
not claim diffusion guarantees, train a model, change live policy, extend canonical
Case 18, or evaluate population transfer. Those comparisons remain later goal
stages. Numerical fitting uses development data only; confirmation stays sealed.
Protected Constitution/V5/17-case/case0/A–E/gold/reward-integrity bytes remain intact.

Acceptance: deterministic driver banks and seed separation; exact same-value
Lorenz permutation; development-only variance fitting; public-only candidates;
six-by-three matched-cap matrix; native route changes where supported; stop and
permission preservation; resumed/uninterrupted equivalence; rejection of altered
retained evidence; honest actual costs and negative results; executable example,
packaged guide, targeted tests, protected checks, whole Ruff/Black and full local
suite. One fresh final branch reviewer, accepted fixes, PR comments and merge.
