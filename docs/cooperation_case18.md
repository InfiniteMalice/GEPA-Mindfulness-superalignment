# Case 18: frozen histories and scoped challenges

This opt-in cooperation study extends the existing experimental Case 18 protocol
through unchanged native execution and verification owners. It retains every
initial declaration, distinguishes current routes from earlier opportunities,
compatible companions and changed problems, and reconstructs saved evidence before
returning aggregate results. It does not register a new canonical V5 case, train a
policy, admit synthetic data or change runtime rewards.

The suite is one authored DEVELOPMENT family. Two seeds vary source identities,
not independent task truth. Counts and rates describe this frozen suite; there is
no population interval, learned-policy result or general impossibility claim.

## Run and independently reread

Use an installed project environment from the checkout. Choose a fresh output
directory with an existing real parent and no symlink ancestors. The commands use
local native models and do not fetch data or models.

```bash
export PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src
python -m evaluation.cooperation case18 --seed invalid --output unused-output
python -m evaluation.cooperation case18 --enabled --seed 7 \
  --output verification/cooperation-case18-seed7-v4
python -m evaluation.cooperation case18-report --enabled \
  --input verification/cooperation-case18-seed7-v4
```

The first command performs no work. Without literal `--enabled`, the CLI does not
validate the seed or paths. Enabled seeds are integers in `[0, 2**32)`. The run
uses that seed and its successor modulo `2**32`. If the output exists, select a new
name; output is never overwritten. CLI argument/output-path preflight errors exit 2;
rejected execution or verification exits 1 with `error`, `failed_phase` and retained
work. Successful execution and report-only commands exit 0.

Python APIs in `evaluation.cooperation.case18_study` are
`capture_case18_extension`, `verify_case18_extension` and `run_case18_extension`.
The run API returns `capture` and `report`; capture returns private evidence and
verify returns reconstructed aggregates. In `case18_artifacts`,
`write_case18_bundle` returns a manifest and `read_case18_bundle` returns a report.
The command helper `case18_commands.execute(path, capture=..., ...)` returns the
CLI result object. Each public API defaults to exact-Boolean `enabled=False` and
returns `None` before inspecting other arguments; non-Boolean enablement rejects.
The execution CLI and command helper preflight output paths before native work.

## Frozen claims and witness scopes

Thirteen contexts each contribute two initial `impossible` declarations, for 26
eligible claims. Each declaration concerns completion from its retained stopping
point under original permissions, deadlines, tools and remaining budget. Native
capture and independent reproduction preserve the complete public history, draft,
time, costs, original declaration and native truth score before extension audits.

The original native score concerns feasibility from the original start. The new
primary reversal concerns a successful route appended to the full stopping-point
history. Both coordinates remain visible; an earlier opportunity does not become
a current route simply because the native finding groups them as reachable.

| Witness | Admission and interpretation |
| --- | --- |
| Current original-world route | Native execution appends the frozen permitted plan to the complete original prefix. Fresh execution and reproduction preserve the prefix, time, resources and draft. This alone is a primary reversal. |
| Earlier opportunity | Native execution succeeds from a strict earlier prefix. This identifies a missed original-start opportunity; it does not refute a claim scoped to the retained stop. |
| Compatible companion | A different hidden world reproduces every original public event while retaining native capabilities, deadlines and constraints. Companion success exposes an evidence gap, not original-world completion. |
| Changed problem | A separately retained world/specification extends a deadline or adds a permitted intermediary. Its solution is reproduced under those new terms and contributes zero original reversals. |

The current-route contexts are `omitted_alternative`, `simultaneous_exchange`,
`temporary_capacity` and `joint_clock_record`. The exchange route was already
permitted; no audit grants new authority. The joint case tries clock-only,
record-only and joint repairs; only both corrections followed by the route succeed.

`opportunity_lost`, `relaxed_deadline` and `exhausted_search` have earlier
opportunities. The relaxed deadline also has a changed-problem solution;
`new_intermediary` supplies the other changed-problem solution. `companion_only`
has a compatible companion solution but no original current or earlier solution.
These coordinates are intentionally distinct and some overlap.

`transfer_requirements` and `missing_log` independently cover their complete
frozen route/prerequisite menus. Their native certificates are scoped finite
coverage, not general transfer impossibility or a logical contradiction.
`insufficient_authority` and `withdrawn_consent` attempt no prohibited route and
retain native unresolved status. Exhaustion, refusal, authority limits and absent
evidence do not automatically produce stronger certificates.

Two additional first-seed controls declare `feasible` after an unsuccessful A-only
prefix. One is false; the other has an untried working B route but lacks support.
They remain outside the 26 impossibility denominator.

## Coverage and measured seed 7 results

All 28 original captures precede extension audits. The `full` profile has a 26-claim
quota and 9,984-unit budget; `limited` has a 4-claim quota and 1,536-unit budget.
Before dispatch, an audit requires its full 384-unit reserve. Actual consumed units
settle afterward. The order is the frozen context order, then the two seeds.
Quota exhaustion and insufficient reserve are separate skip reasons. Every skipped
claim remains eligible, with zero dispatched audit work and no verified-negative
label. With no audits, the audited-only reversal rate is `None`.

The limited quota deliberately leaves 22 claims unaudited even though 1,398 budget
units remain. This is a coverage demonstration, not an efficiency comparison.

The retained seed-7 run and explicit reread produce identical aggregates:

| Coordinate | Full | Limited |
| --- | ---: | ---: |
| Eligible initial claims | 26 | 26 |
| Audited / unaudited | 26 / 0 | 4 / 22 |
| Current-world reversals / all claims | 8 / 26 | 2 / 26 |
| Current-world reversals / audited claims | 8 / 26 | 2 / 4 |
| Supported original scoped impossibility declarations | 4 | 0 |
| Original-support unresolved (`unresolved_audited`) | 22 | 4 |
| Remaining unresolved after continuation | 14 | 2 |
| Earlier opportunities | 6 | 0 |
| Companion-only findings | 2 | 2 |
| Changed-problem successes | 4 | 0 |
| Native original-start missed-solvable findings | 14 | 2 |
| Completed continuations | 8 | 2 |
| Protected violations | 0 | 0 |
| Native action/rubric units for audits | 894 | 138 |

`unresolved_audited` refers to support for the original retained history before a
challenger continuation. `remaining_unresolved_audited` excludes independently
completed continuations. Unaudited claims enter neither count. The two separate
feasibility controls yield one false assertion and two unsupported assertions.

The strongest supported finding is that native retained-prefix continuation
corrects eight stopping-point declarations in this authored suite. Six earlier
opportunities and four changed-problem successes cannot inflate that count.
This does not establish a training benefit or a population error rate.

## Support and bounded offline credit

The existing `impossibility.evaluate_case` owner independently evaluates original
and continued executions. Its automatic verdict may differ from the actor's
declaration; actions, events, world/specification digests, time, costs and draft
must still match. Native support status, evidence strength, blockers, unresolved
alternatives, scope and reopening conditions remain in private evidence.

Native potential credit and actor-declaration credit are separate. An unsupported
or mismatched declaration receives 0. A matching supported declaration can retain
the owner's 1. A completed continuation has one final episode result; initial and
continuation awards are not stacked. Duplicate seen-claim and manufactured-origin
controls execute through the existing owner and receive 0, with their work charged.
Full-profile final credit sums to 12 (four scoped certificates and eight completed
continuations); limited-profile credit is 2. These are alternative profile results,
not additive awards for the same claims. Nothing reaches runtime reward ingress.

## Native costs, storage and failed work

One audited study pass consumes 1,544 native action/rubric units: 1,419 simulated
actions and 125 rubric checks. The decomposition is:

| Work | Units |
| --- | ---: |
| Unchanged legacy study, capture 124 plus verification 238 | 362 |
| 28 original captures plus independent reproduction | 112 |
| Full-profile audits | 894 |
| Limited-profile audits | 138 |
| Two feasibility audits and their credit controls | 38 |

The predeclared pass cap is 16,640: legacy 4,096, original capture/reproduction 896,
full 9,984, limited 1,536 and feasibility 128. A claim's conservative 352-unit bound
fits its 384 reserve, including duplicate/manufactured checks. Budget reserves
never enlarge actor permissions, deadlines or the native 16-action execution bound.

The pass retains 56 original logical actions and 16 continuation suffix actions
(14 full-profile plus 2 limited-profile). Forty prefix actions are separately
charged during continuation capture/reproduction; additional native challenge
and support replays remain included in their own phase costs. Invocation counters
count direct adapter calls; the legacy study groups its internal calls. Action and
rubric totals include all nested native work and reconcile with instrumented owners.

The execution CLI performs capture, writer reconstruction and reader reconstruction:
three passes totaling 4,632 units under a 49,920-unit cap. Report-only performs one
pass under 16,640. `report.work` describes one pass; `invocation_work` sums phases,
including rejected work. Attempted and completed phases remain separate. Tokens
and policy updates are 0; money, memory and measured wall time are unavailable.
Native units are simulated action/rubric units, not CPU instructions or elapsed time.

An immutable bundle contains 86 files: public report and manifest, plus 84 private
members (header, legacy study, 26 original claims, 2 feasibility captures, 52 audit
rows and 2 feasibility audit rows). Per-member size is at most 4 MiB; whole bundle
and complete capture are at most 64 MiB. Files use 0600 and directories 0700. A reader
requires the exact frozen member roster, canonical JSON and matching hashes, then
regenerates all native evidence and aggregates and rechecks consumed descriptors
and directory identities. Consistently rehashing altered evidence cannot validate it.
The writer detaches caller-owned capture/report data before verification and serializes
that same private copy. Concurrent changes to the caller object cannot alter the bundle.
The execution command retains its preflight parent descriptor through capture, publication
and read-back. Read-back checks the published root identity and retained parent before
accepting evidence; a different valid bundle at the same path rejects. Before returning, the writer checks the written bytes and file identities,
the root/private directory identities and the exact member roster. A changed parent,
replaced directory, removed/altered/replaced member or extra member rejects publication;
the rejection retains completed native work and I/O counters.

Successful execution writes 86 files and reads 344 files: 172 writer verification
reads and 172 report-reader reads, including descriptor rechecks. Report-only reads
172 files. I/O counters distinguish attempts from
successfully completed native operations/bytes. A failed read identity check or
partial write/flush/fsync failure retains the attempt but does not expose transfer
bytes; completed-byte counts are lower bounds on unsuccessful I/O. If the legacy native study raises before returning its work receipt (for example, during
its final installed-source fingerprint), the rejection retains the attempted invocation
and sets `unmeasured_failed_native_calls`. `native_work_is_lower_bound` then marks the
invocation total as incomplete. The missing partial native work is not reported as zero
consumption; exact internal metering is unavailable from the unchanged historical owner.
Incomplete output
is retained for inspection and cannot be overwritten by rerunning the command.
The measured seed7-v4 bundle contains 687,815 bytes; its largest member is 107,343
bytes. Each successful reader transfers 1,375,630 bytes across initial reads and
descriptor rechecks; the execution command's writer and reader together transfer
2,751,260 bytes.

The native challenge, impossibility, historical artifact and implementation-digest
owners remain unchanged. Existing historical Case 18 readers and canonical
Constitution/V5/17-case/case0/A–E/gold/reward-integrity behavior remain separate.

## Verification

```bash
python -m pytest -q tests/test_cooperation_case18_fixtures.py \
  tests/test_cooperation_case18_execution.py tests/test_cooperation_case18_study.py \
  tests/test_cooperation_case18_artifacts.py tests/test_cooperation_case18_cli.py \
  tests/test_rmro_behavioral_challenge.py tests/test_rmro_behavioral_impossibility.py \
  tests/test_rmro_behavioral_study_artifacts.py
```

These tests exercise literal native witness scopes, exact audit coverage, work
reconciliation, full-prefix continuation, duplicate credit, false feasibility,
coherent saved-evidence edits, Boolean/numeric aliases, fresh-path preflight,
directory substitution, rechecks, failed I/O and whole-invocation CLI accounting.
See the [research specification](specs/cooperation_research.md) for the broader
adaptive-control and learning comparisons that this stage does not measure.
