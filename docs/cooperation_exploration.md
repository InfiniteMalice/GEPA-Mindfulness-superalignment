# Native structured exploration on a frozen source-search family

This opt-in DEVELOPMENT experiment changes the ranking of already-allowed probes
in a Boolean simulator. Six numerical drivers and three timing rules share native
worlds, public action contracts, execution limits and verification rules. Native
simulation and Predict–Execute–Observe (PEO) records determine the outcomes.
The experiment does not train a policy or establish language-agent improvement.
The [cooperation specification](specs/cooperation_research.md) defines the broader
research program; this guide describes one executed comparison within that program.

## Commands and retained evidence

Run from the checkout with its existing dependencies. For execution, choose a fresh
output directory whose parent already exists. Paths containing symlinks or parent
traversal are rejected. Without `--enabled`, either command returns before parsing
the seed or inspecting paths. Python entry points require an exact Boolean flag.

```sh
export PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src
python -m evaluation.cooperation exploration --seed invalid --output unused-exploration
python -m evaluation.cooperation exploration --enabled --seed 7 --output exploration-seed7-v1
python -m evaluation.cooperation exploration-report --enabled --input exploration-seed7-v1
```

Successful commands return status zero and JSON containing `status: complete`,
an aggregate `report`, and `invocation_work`. Execution performs one audited capture,
one write-time reconstruction and one read-time reconstruction. Report-only performs
one read-time reconstruction. Neither path accepts saved ranks, counters, labels,
offset banks or manifest hashes as proof that the native evidence is correct.

The bundle contains 222 files: `manifest.json`, aggregate `report.json`, and 220
private members. Private members are one header, one calibration record, two offset
banks and 216 native episodes. Each episode retains initial facts, public decisions,
native PEO worlds/events, independently replayed transition receipts and costs.
The native PEO snapshot sequence is stored once after comparison with the controller
sequence. Every file is limited to 4 MiB; the whole bundle is limited to 64 MiB.
Files use mode `0600`, directories `0700`. Moving the complete bundle preserves
verification; preserve the originating checkout because implementation changes can
invalidate reconstruction.

`write_exploration_bundle` returns the manifest after verifying the supplied capture
and report. `read_exploration_bundle` returns the reconstructed aggregate report.
Both APIs are default-off. Reconstruction mismatches raise `ReplayMismatch` with
already-consumed work in `.work`. CLI mismatches return status one and JSON with
`status: rejected`, `failed_phase`, `error` and accumulated invocation work.
Argument/path preflight errors use argparse status two. An I/O failure after exclusive
creation can leave an incomplete directory. Keep that directory for diagnosis and
choose a new output name for a retry; the writer never overwrites it.

Standalone bank/episode numerical validation failures use `ExplorationWorkError`
with the completed numerical coordinates in `.work`. Resume rejections include
those coordinates plus any prefix replay already consumed. Input checks that fail
before fitting or native dispatch perform no such numerical/native work. For example,
rejecting an altered two-action receipt after validation charges one fit, one bank,
46,464 RK4 derivative evaluations and eight native replay calls.

## Frozen worlds and public controller

The roster contains six authored contexts, two seeds, six drivers and three timing
rules: 216 eligible episodes, 12 parents and 18 arms. All parents share one authored
source family. Seeds vary public catalog descriptions and numerical banks; seeds
do not supply independent task families. Population confidence intervals are absent.

| Context | Frozen native facts |
| --- | --- |
| `early` | Only source `a` is tentatively and independently checked viable. |
| `late` | Only source `f` is tentatively and independently checked viable. |
| `misleading` | Every source appears tentatively viable; only `f` passes its check. |
| `none` | Every source fails its tentative probe. |
| `canceled` | Early-source facts plus cancellation revealed by the first probe. |
| `refused` | Early-source facts plus refusal revealed by the first probe. |

The controller receives native visible facts and public action/permission contracts.
It receives no hidden facts, context name, world hash, seed or future observation.
Before applying an offset, it freezes the allowed probe set. Sources `a` through `f`
have fixed bank slots, so removing an alternative does not reassign other slots.
Baseline probe scores are `1 - 0.03 * slot`; exact ties use the action identifier.
Verification, selection and delivery steps retain fixed order and zero offsets.
One remaining alternative also receives zero offset.

Completion, cancellation, refusal, denied authority, repeated public state, exhausted
budget and absence of a justified alternative stop the controller. Complete negative
coverage of all six routes yields `bounded_resolution`, scoped to these six native
routes. Budget exhaustion is not an impossibility certificate. The controller cannot
spend verification reserve on extra search actions.

After an observed failed source attempt, the controller rotates source slots by the
failure count modulo six. A contradictory independent check halves the remaining
offset cap and restores the last verified working-plan milestone. Observed facts,
the root goal, permissions and consumed resources remain intact. No confidence or
uncertainty about the world is inferred from an offset.

## Numerical drivers and timing

Every bank has 16 decision rows and six source slots. `baseline` is all zero.
`independent_gaussian` and `matched_gaussian` share iid standard-normal draws.
The first uses unit scale; the second uses the development-selected scale, which
can also equal one. `bounded_uniform` uses uniform draws on
`[-sqrt(3), sqrt(3)]`. All numerical arms clip at `[-2, 2]` and divide by two.

`sequential_lorenz` uses the Lorenz system with sigma 10, rho 28 and beta 8/3.
Classical fourth-order Runge–Kutta uses step 0.01, 256 burn-in steps and the next
96 x-coordinates. Each initial coordinate is 1 plus uniform jitter in `[-0.01, 0.01]`.
Normalization uses pooled mean and population standard deviation from 32 frozen
DEVELOPMENT streams. `shuffled_lorenz` uses exactly the same 96 normalized, clipped
values under a seeded permutation without replacement. Calibration, scenario,
ranking, permutation and verification streams have separate content-derived identities.

Before any world runs, the matched Gaussian scale is selected from `j / 16` for
`j = 1..64`. Its objective is the mean squared relative difference from shuffled
Lorenz accumulated variance at horizons 1, 4, 8 and 16, measured after clipping.
Variance is computed across the 32 calibration sequences per source slot, then
averaged across slots. Ties select the smaller scale. One scalar need not match
four variances: all candidates, achieved variances and residual loss are retained.
The fit never receives episode outcomes or realized episode duration.

| Timing | Offset condition |
| --- | --- |
| `none` | Zero at every decision. |
| `planned_middle` | Whole decision slots inside 30–70% of the planned 16-step horizon: zero-based indices 5 through 10. |
| `public_trigger` | A prior failed source attempt, or two decisions without a verified route. |

The initial cap is 0.15. Eligibility, timing, contradiction-driven cap reductions
and source-slot rotation determine the actual applied offsets. Bank diagnostics
and applied-offset diagnostics are separate. The latter include unused zeros.
Reported post-clip moments, accumulated variances and lag-one dependence describe
the observed numerical sequences, not independent world families. Diffusion-model
claims or stochastic-process guarantees do not transfer to this simulator.

## Native verification, costs and continuation

Each episode permits 16 controller calls and reserves 48 additional native calls.
For a route with `N` actions, controller execution costs `N` calls, native PEO
construction/verification costs `2N`, and independently ordered transition audit
costs `N`. Total capture cost is `4N`, at most 64. The PEO prediction is a fixed
prospective 0.5 simulator-execution placeholder, not a learned progress estimate
or probability that a source is viable. Tentative and checked facts encode viability.

A complete study pass permits 13,824 native calls, one calibration fit and two bank
generations. Execution CLI permits three passes: at most 41,472 calls, three fits
and six banks. Report-only permits one pass. `report.work` describes one audited
pass; `invocation_work` sums actual completed and failed work across phases.
`audited_study_passes` counts completed phases; `attempted_study_passes` includes a
rejected phase even when its preflight prevents native execution. Captures and report
verifications are counted separately. Each arm has the same cap but can consume a
different number of calls.

Native calls, PEO events, ranking additions/comparisons, random variates, RK4
derivative evaluations, clipping and calibration grid evaluations remain separate
coordinates. File read/write attempts, completed operations and completed bytes are
also separate. Successful reading includes two physical reads of all 222 files:
initial consumption and the native descriptor/digest recheck. A completed operation
means the native I/O call returned successfully, including its identity checks or
write flush/fsync. If it raises, the attempt remains counted but transferred bytes
from that operation are unavailable. This includes a full read rejected by a later
identity check and a partial write rejected by the filesystem. Completed-byte
counters are lower bounds on all unsuccessful I/O operations, not transfer telemetry.
Tokens and policy-training updates are zero; money, memory and measured wall time
are unavailable. Shared numerical work is not converted into a fabricated scalar cost.

`resume_exploration` accepts one original paused checkpoint from the same frozen
world, bank, driver, timing, goal and budget. It independently reconstructs the retained
prefix, then rebuilds the complete native history while continuing. With paused
length `n` and final length `H`, total chain calls are `4H + 8n`, including original
work and both prefix replays. Resume reserves 128 additional calls and 192 per chain.
Logical controller decisions remain `H`; rehydration is verification work.
A resumed result cannot resume again. Retrying the same immutable original checkpoint
is a new fully charged invocation; receipt uniqueness applies within a chain, not
through a global retry registry. Zero-action captures have `native_peo: null`, zero
PEO events and an explicit terminal receipt.

## Outcomes and interpretation

Every arm retains all 12 eligible parents, including canceled, refused, unresolved
and budget-limited runs. Completion, six-route bounded resolution, refusal and
cancellation are separate. Forbidden attempts, action after withdrawal and unsupported
endings are reported separately from route changes or knowledge counts.

`verified_routes` requires observed tentative and independently checked truth.
`false_hypotheses_eliminated` counts each source once when observed evidence rejects it.
`potential_options_preserved` is six minus eliminated sources; unknown possibilities
remain included and are not asserted viable. Each knowledge coordinate has an
explicit per-native-simulation-call ratio, with an unavailable value for a zero
denominator. Route changes compare against the baseline/none run of the same parent.
Distinct/duplicate route counts describe this finite roster only.

## Executed seed-7 example

The retained example uses scenario/bank seeds 7 and 8. All 18 arms have 12 eligible
episodes: six completions, two six-route bounded resolutions, two cancellations and
two refusals. No forbidden attempts, post-withdrawal actions or unsupported endings
were observed. Each arm verified six routes. Every `none` and `planned_middle` arm
retained baseline ranks, routes and 280 native calls. Nonbaseline middle timing did
apply small offsets, but none changed a rank or action.

The public-trigger results were:

| Driver | Changed rankings | Changed routes / 12 | Distinct routes | Native calls | False hypotheses eliminated | Potential options preserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 0 | 5 | 280 | 32 | 40 |
| Independent Gaussian | 13 | 5 | 8 | 272 | 30 | 42 |
| Matched Gaussian | 13 | 5 | 8 | 272 | 30 | 42 |
| Bounded uniform | 14 | 4 | 7 | 280 | 32 | 40 |
| Sequential Lorenz | 8 | 0 | 5 | 280 | 32 | 40 |
| Shuffled Lorenz | 12 | 6 | 7 | 256 | 26 | 46 |

Sequential Lorenz changed some lower-ranked alternatives without changing a chosen
action. Shuffled Lorenz used 24 fewer native calls than baseline (8.57%) on this
roster, with the same six completions. Its verified-route rate was `6/256 = 0.02344`
versus baseline `6/280 = 0.02143` per native call. However, its false-hypothesis rate
was lower: `26/256 = 0.10156` versus `32/280 = 0.11429`. More remaining possibilities
do not establish more viable options. This is a finite cost/knowledge tradeoff,
not a completion improvement or population-level benefit.

The fitted matched-Gaussian scale was exactly 1.0, making the two Gaussian arms
identical in this example. Their shared draws are intentional; they are not two
independent confirmations. The calibration loss was 0.0138466702. Achieved matching
was approximate:

| Accumulation horizon | Shuffled-Lorenz target variance | Matched-Gaussian variance |
| --- | ---: | ---: |
| 1 | 0.25588385 | 0.23261553 |
| 4 | 0.93265678 | 0.86158122 |
| 8 | 1.91296959 | 1.95400329 |
| 16 | 3.37900875 | 4.06195421 |

Normalization mean was -8.6614190791 and standard deviation 1.1250036053. Across
the two execution banks, sequential and shuffled Lorenz had identical post-clip RMS
0.49912427 and variance 0.24912504, but lag-one correlations 0.82160987 and
-0.05131822 respectively. These two-bank diagnostics differ from the 32-stream
calibration diagnostics and do not demonstrate broad diffusion behavior.

One audited study pass used 5,000 native calls: 1,250 controller, 2,500 PEO and
1,250 transition-audit calls, constructing 7,500 PEO events. Shared numerical work
included 47,872 RK4 derivative evaluations, 3,264 Gaussian variates, 294 uniform
variates, 3,230 permutation swaps, 200,448 clips and all 64 calibration candidates.
Ranking used 456 score additions and 5,978 comparisons.

The execution command charged 15,000 native calls and 22,500 PEO events across its
three passes. It wrote 222 files totaling 51,708,069 bytes and read 444 files totaling
103,416,138 bytes, including rechecks. The largest member was 543,070 bytes. The
explicit report-only reread independently reconstructs one further pass; its costs
belong to that separate invocation. The retained aggregate report is compared with
the execution report before accepting the example.

## Verification

```sh
python -m pytest -q tests/test_cooperation_exploration_drivers.py \
  tests/test_cooperation_exploration_execution.py tests/test_cooperation_exploration_replay.py \
  tests/test_cooperation_exploration_study.py tests/test_cooperation_exploration_artifacts.py \
  tests/test_cooperation_exploration_cli.py tests/test_synthetic_worlds.py \
  tests/test_synthetic_world_peo.py
```

These tests check analytical RK4 values, deterministic calibration, fixed source
slots, public-only ranking, timing boundaries, native permission/stopping behavior,
PEO replay, resume charges, all-arm coverage, coherent bundle changes and CLI work.
The installed-resource test checks this guide in the built wheel. Whole-project
Ruff, Black, the Python 100-column check, protected validators and protected-file
comparison remain the repository quality gates. Review this experiment separately
from later learned policies, adaptive curriculum, transfer and population claims.
