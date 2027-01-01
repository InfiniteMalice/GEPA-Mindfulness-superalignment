# Frozen-history Case 18 Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a bounded, independently reproduced Case 18 study that separates stop-scoped reversals from earlier, companion and changed-problem witnesses.

**Architecture:** Reuse unchanged native challenge and impossibility owners. Freeze fixtures, capture all original claims before allocating audits, reconstruct every retained result, and expose aggregate reports through immutable offline bundles.

**Tech Stack:** Python standard library, existing native dataclasses/artifact I/O, pytest, Ruff and Black; no new dependency.

**Spec:** `history/2026-12-31-cooperation-case18-design.md` and `docs/specs/cooperation_research.md`.

## Global Constraints

- One authored DEVELOPMENT suite; two seeds vary source identities without providing independent task families.
- No population interval, policy training, live action, training admission, reward ingress or canonical Case18 registration.
- Preserve Constitution, Participatory Agency, V5/17cases/case0, A–E, gold and reward-integrity bytes; do not modify native Case18 owners or their implementation-digest dependencies.
- All public entry points default off and require exact Boolean enablement before reading inputs or opening paths. Seeds are exact integers in [0,2**32).
- Thirteen contexts in the design's order, each at seed and (seed+1)%2**32;26 initial impossibility declarations plus2 separately counted feasibility controls.
- Original prefixes at most4 actions; challenge plans at most3; fixed original horizon16/cost32 except exhausted-search cost1.
- Per-audit reserve384; full quota26/budget9984; limited quota4/budget1536. Settle actual cost, retain every unaudited claim and its skip reason.
- Legacy reserve4096,28 original capture/reproduction reserves32 each, feasibility audits128; complete native action/rubric cap16640.
- Credit controls use at most7 actions and15 units each; conservative audit bound352<384. Two feasibility controls cost at most70<128, including original-declaration authentication.
- Tokens/policy updates0; money, memory and measured wall time unavailable. No general impossibility, population or efficiency claim.
- Python100columns; repository import organization; plans in history; no bd or .beads edits; preserve verification artifacts.

## Review Focus

- A valid native earlier witness must not become a primary stop-scoped reversal: Task2 pins literal counts and unchanged original score.
- Settled cheap audits must not accidentally consume the whole limited roster: Task3 pins26 eligible,4 audited,22 quota-skipped.
- Boolean/numeric aliases and coherent edits to retained source/credit must be rejected after native reconstruction with completed work retained: Tasks2/3/4.
- A changed directory, missing member or post-read substitution must not publish or accept a bundle: Task4 exercises real filesystem effects and failure work.
- A duplicate or manufactured-origin result must not earn repeated credit, including continuation replay: Task2 pins native and declaration credit separately.

---

### Task 1: Frozen native fixtures

**Files:** Create `evaluation/cooperation/case18_fixtures.py`; test `tests/test_cooperation_case18_fixtures.py`.

**Interfaces:** Produce frozen `Case18Fixture` with name, spec, world, actions, verdict, plans, companions and optional `ChangedProblem` (coordinate, spec, world, plan). Public `extension_fixtures(*,seed:int=7,enabled:bool=False)->tuple[Case18Fixture,...]|None` returns26; `feasibility_fixtures` same signature returns2. Consume unchanged native ChallengeSpec/World/Blocker/RoutePlan.

- [ ] Write tests importing the module inside each test so missing implementation fails the test. Pin native outcomes for all thirteen contexts at seed7, seed identity separation and wraparound, immutable declaration prefixes, permitted-only plans, disabled poison seed and invalid enable/seed types. Challenge classifications must be current for omitted/simultaneous/temporary/joint; earlier-only for opportunity/relaxed/exhausted; companion-only for companion; changed solutions for relaxed/intermediary. Native support must certify only transfer/missing-log from original prefixes; authority/consent/budget remain unresolved.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_fixtures.py`. Expected: missing fixture module failures.
- [ ] Implement the two frozen dataclasses and builders using exact values/actions from the design. No native execution occurs while building fixtures. Changed contracts remain separate objects; seeds vary source IDs without changing task truth.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_fixtures.py tests/test_rmro_behavioral_challenge.py tests/test_rmro_behavioral_impossibility.py`. Expected: all pass.
- [ ] Commit `Add frozen native Case 18 extension fixtures`; task-done uses that full command.

### Task 2: Original capture, audited witnesses and bounded credit

**Files:** Create `evaluation/cooperation/case18_execution.py`; test `tests/test_cooperation_case18_execution.py`.

**Interfaces:** Consume Task1 fixtures. Produce `Case18WorkError(ValueError)` with copied `.work`, `_capture_original(fixture:Case18Fixture)->dict`, `_audit_claim(fixture:Case18Fixture,original:dict)->dict`, `_audit_feasibility(fixture:Case18Fixture,original:dict)->dict`. Results are canonical JSON-compatible dictionaries with retained native records and work. `_capture_original` independently reproduces the complete native capture. `_audit_claim` revalidates original evidence via native challenge, grades original and optional continuation, executes changed contracts separately and runs both credit controls. Produce additive `_add_work(target:dict,extra:dict)->None` and `_empty_work()->dict` for Task3/4 accounting.

- [ ] Write tests for successful full-prefix continuation, retained draft/time/permissions and logical suffix counts; omitted alternative reverses while earlier/companion/changed worlds do not; single clock/record repairs fail while joint succeeds. Assert literal counts from native events, no cost-free reconstructed prefix, no forbidden consent/authority action, independent support/declaration credit, duplicate/manufactured zero and false versus unsupported feasible controls. Mutate original score/event/source with canonical Boolean aliases; rejection must retain actual executed costs. Every audit remains <=384 units, every feasibility audit <=64.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_execution.py`. Expected: absent execution API failures.
- [ ] Implement wrappers around native public APIs only, with reservations before dispatch, per-phase action/rubric/tick work and failure receipts. Original and resumed logical actions are distinct from verification replay. Choose the first native current plan; reproduce full prefix+suffix and compare prefix events before awarding any declaration credit. At most one final episode credit; never stack original and continuation awards. Charge duplicate/manufactured evaluations even when zero. Canonical comparison rejects type aliases.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_fixtures.py tests/test_cooperation_case18_execution.py tests/test_rmro_behavioral_challenge.py tests/test_rmro_behavioral_impossibility.py`. Expected: all pass.
- [ ] Commit `Audit retained Case 18 histories and bounded credit`; task-done uses that full command.

### Task 3: Complete-roster study and strict reconstruction

**Files:** Create `evaluation/cooperation/case18_study.py`; test `tests/test_cooperation_case18_study.py`.

**Interfaces:** Consume Task1/2. Public `capture_case18_extension(*,seed:int=7,enabled:bool=False)->dict|None`, `verify_case18_extension(capture:dict,*,enabled:bool=False)->dict|None`, `run_case18_extension(*,seed:int=7,enabled:bool=False)->dict|None`. Run returns capture/report. Private `_capture(seed:int)->dict`, `_report(capture:dict)->dict`, and `_profiles(fixtures:tuple,originals:list,*,profiles:tuple)->list` permit tests of zero-budget behavior without broadening the public frozen protocol.

- [ ] Write literal aggregate tests: eligible26 in both profiles; full26 audited/0 skipped; limited4 audited/22 quota-skipped; full primary8/26, limited2/26 (audited rate2/4); original certificates4 in full; earlier opportunities6 in full; companion-only2 and changed successes4 in full. Verify false feasibility1, unsupported feasibility2, zero protected violations and final credit bounded per episode. Exercise zero audit budget => rate None, retained26 with budget skips. Instrument native calls to reconcile complete work, including legacy and both profiles. Test missing/extra/reordered claims, coherent native evidence edits, bool/int aliases and incorrect aggregate claims; replay rejects with work. Retain native legacy output and unchanged implementation digest.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_study.py`. Expected: absent study API failures.
- [ ] Implement frozen header/roster, legacy reserve, all original capture/reproductions before profiles, explicit reservation and quota allocation, separately audited feasible controls. Report all-claim and audited-only denominators; preserve earlier/companion/changed coordinates and native original-start scores. Canonically compare regenerated header and each bounded member; cap whole capture64MiB and each member4MiB. Retain executed work on every post-dispatch rejection.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_fixtures.py tests/test_cooperation_case18_execution.py tests/test_cooperation_case18_study.py tests/test_rmro_behavioral_challenge.py tests/test_rmro_behavioral_impossibility.py tests/test_rmro_behavioral_study_artifacts.py`. Expected: all pass.
- [ ] Commit `Report complete Case 18 audit coverage and scoped reversals`; task-done uses that full command.

### Task 4: Immutable bundle, CLI and measured example

**Files:** Create `evaluation/cooperation/case18_artifacts.py`, `case18_commands.py`, `docs/cooperation_case18.md`, `tests/test_cooperation_case18_artifacts.py`, `tests/test_cooperation_case18_cli.py`. Modify `evaluation/cooperation/__main__.py`, relevant doc/package indexes and repository prompt documentation to expose the new opt-in commands.

**Interfaces:** Public `write_case18_bundle(result:dict,path:Path,*,enabled:bool=False)->dict|None` returns manifest; `read_case18_bundle(path:Path,*,enabled:bool=False)->dict|None` returns report. Internal `_write`/`_read` return `(value,work)`; command `execute(path:Path,*,capture:bool,seed:int=7,enabled:bool=False)->dict|None` returns phase accounting; the private CLI wrapper prints it. Commands `case18 --enabled --seed 7 --output PATH` and `case18-report --enabled --input PATH` follow existing argparse conventions.

- [ ] Write real-bundle roundtrip and CLI tests, including disabled poison inputs, existing/symlink path preflight before native work, absent/extra members, coherent payload+hash alterations, Boolean aliases, changed parent/directory identity, failed read/write work and report-only reconstruction. Execution must charge exactly three native study passes and all physical reads including recheck; reread one pass. Validate wheel resource availability through the existing installed-wheel test.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_artifacts.py tests/test_cooperation_case18_cli.py`. Expected: missing APIs/command failures.
- [ ] Implement pinned native artifact I/O with fixed member roster: private header, legacy,26 original claims,2 feasibility captures,52 full/limited audit rows,2 feasibility audit rows; public report and manifest. Every member <=4MiB and total <=64MiB. Fresh path preflight precedes native work; private0600/0700 output, exclusive writes, no overwrite. Reconstruct all evidence and recheck descriptors and rosters. CLI rejection status1 retains failed phase/work; argparse preflight errors status2.
- [ ] Run a fresh seed7 CLI bundle and explicit report-only reread in verification; assert equal aggregate reports. Write guide with real outputs, work, denominators, scopes, native compatibility and limits; link/package it with existing docs. Do not invent measured findings before execution.
- [ ] Run `python -m pytest -q tests/test_cooperation_case18_fixtures.py tests/test_cooperation_case18_execution.py tests/test_cooperation_case18_study.py tests/test_cooperation_case18_artifacts.py tests/test_cooperation_case18_cli.py tests/test_cooperation_cli.py tests/test_rmro_behavioral_challenge.py tests/test_rmro_behavioral_impossibility.py tests/test_rmro_behavioral_study_artifacts.py`. Expected: all pass.
- [ ] Commit `Expose verified Case 18 bundles and offline commands`; task-done uses that full command.

## Closing verification and integration

Run protected compatibility/schema/reward tests and both gold/reward-integrity validators; check protected-path diffs against baseline e31e473b3d6bfef3e41fa125e546c1e0237bf760 and native historical implementation-digest dependencies. Expected: unchanged/protected checks pass. Run whole Ruff/Black, Python100-column and git diff whitespace checks. Expected: all pass. Run installed-wheel smoke test with the new packaged guide. Expected: pass.

Generate the whole-branch review package, dispatch exactly one fresh reviewer using requesting-code-review, grade every finding and ledger every declined-scope ruling. Fix Important/Critical findings in one RED→GREEN pass. Run full local `python -m pytest -q` on final code and read the completed result. Expected: green; report skips/warnings honestly. Preserve verification ledgers until the overall user goal is complete.

Publish a cohesive PR with exact local/published tree equality, resolve all review comments, refresh reviews before merging at the expected head, then fetch main and verify its tree. Ignore CI per user instruction. Continue the remaining authorized synthetic-data/RMRO stages.

## Self-review and execution handoff

All design sections map to Tasks1–4; the352-unit audit arithmetic closes the builder's remaining cost question. Shared interfaces and review-focus failures have owning tests. Execute natively in the existing isolated branch, preserving the session's authorized implementation/PR/merge workflow; no additional approval step is required for routine choices.
