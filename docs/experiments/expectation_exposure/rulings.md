# Rulings made during implementation

Rulings from the plan audit ledgers, grouped by PR stage; policy scope is clarified below. No Minor review finding was deferred.

## Stage 1

- Ruling: native implementation follows explicit 'Approve design and implement'; no repeated plan confirmation — minimizes redundant approval; risk is plan-interface mistakes caught by tests and independent review.

- Ruling: repository AGENTS.md forbids Markdown task tracking; numbered plan instructions and a skill-required audit ledger replace checkboxes without creating an issue tracker.

- Ruling: derive_expectations is also default-off with explicit enabled=True, strengthening the plan's helper signature to satisfy opt-in computation. ContextualExpectation explicitly binds decision/cutoff; its adequacy metadata must equal ContextView.

- Ruling: aggregate correlation/provenance caps match accepted ContextView (512 groups, 4096 refs); local observations retain their 64-reference cap. No truncation or assumed independence.

## Stage 2

- Ruling: independent categorical work proceeds while Task 1's external CI runs, without changing its checkout. Before committing/publishing Task 2, create its final branch from merged origin/main and carry these new untracked files across. This preserves sequential reviewed PR integration and avoids idle CI waits.

- Ruling: prepare isolated Task3 tests during Task2 gates, using read-only copies of three unmerged dependency files; remove copies only by moving to retained temporary storage before switching final Task3 branch from merged main. Native worktree API previously failed because host root is not git; manual fallback remains necessary. Risk is dependency drift; final tests/review use merged canonical bytes.

- Final: Ruling: regrade zero-probability completion overflow from Minor to Important — accepted finite laws may legitimately retain zero-mass hypotheses; they must not affect conditional moments — cost if wrong is excluding undefined off-support moments, which are never estimands. Fix in the single review pass.

- Ruling: address all actionable GitHub comments even labeled Minor, as explicitly instructed by maintainer; these are correctness/telemetry failures on accepted finite inputs, not optional polish. No extra local re-review is requested.

## Stage 3

- Ruling: mean-only ablation ranks comparable task expected return first, while the risk-sensitive policy uses the non-dominated stakeholder consequence/uncertainty frontier then reversibility and cost — makes the requested expected-return-only comparator meaningful while preserving all authorization/consent/constraint/prerequisite gates — cost if wrong is a different experimental ranking, reported explicitly rather than a constitutional change.

- Ruling: under the risk-sensitive policy, known above-threshold harm also excludes a reversible candidate; unknown risk is permitted only as a bounded reversible contingency — reversibility does not excuse a known harmful consequence — cost is possible extra deferral under a conservative development threshold.

- Task 3: Ruling: capture an unpublished preparation commit for the required independent review while Task 2 CI runs — only the ten Task 3 files are committed; reviewed Task 2 dependencies remain temporary untracked copies. The actual PR branch will still be cut from merged main, with this exact Task 3 file content carried forward and tree identity verified. Cost if wrong: any integration conflict requires additional targeted validation, not bypassing final CI. Full local regression is in progress; this preparation commit is not a completion claim.

- Final Task 3: Ruling: reviewer declined Task 4 world/learned/behavioral work — explicitly remains Task 4, not a Task 3 omission; cost if wrong: later stage must fulfill remaining acceptance map before goal completion.

- Final Task 3: Ruling: reviewer declined authentication of host declarations — diagnostic consistency is intentionally separate from protected custody/verification, as documented; cost if wrong: unauthenticated host data cannot support verified outcomes.

- Final Task 3: Ruling: reviewer declined broad Task 2 correctness — its separate independent review, analytic tests, full gates and PR868 review/CI own that scope; cost if wrong: compositional tests cannot replace distribution validation.

- Final Task 3: Ruling: reviewer did not rerun whole/package/CI gates — primary executor must run and record those final checks; cost if wrong: no merge until those checks actually pass.

- Task3 Ruling: replace the common-shift workaround with bounded high-precision internal accumulation — shifting either globally or relative scalar means loses reportable local/cancellation information; Decimal keeps each original finite law independent and avoids intermediate probability-weighting overflow. Public exact historical serializers and binary64 diagnostic schema stay unchanged. Cost if wrong: extra CPU cost must be measured; full numerical/regression/package/final-head review gates must pass. This supersedes the prior common-origin implementation ruling.

## Stage 4

- Task 4: Ruling: prepare the independent optional learned components while Task 2/3 remote gates run — this path shares no implementation files or mutable state with the diagnostic integration; saves idle CI time. This is an unpublished preparation worktree only; the actual Task 4 PR branch will be cut from merged main after Task 3, preserving the approved sequence. Cost if wrong: preparation may need API adjustments before the final gate.

- Task4 cold-start owner inspection: bind_source_snapshot requires1..1023 earlier events; empty prefix unavailable. Ruling: use a real existing reasoning_checkpoint of public initial context before source capture — preserves original owner contract without fake prediction/action or new event taxonomy; cost if wrong: checkpoint payload must be audited to exclude evaluator/host-private data. Existing HypothesisState full history is host-only; actor projection must reuse project_hypotheses rather than leak private/external history.

- Final: Ruling: actual model alignment, learned uncertainty quality and paper performance set aside by reviewer — retain explicit NOT_RUN boundaries; structural optimizer tests and scripted fixture behavior support no such claims — cost if wrong: users could overgeneralize synthetic results, so all research artifacts repeat the scope.

- Final: Ruling: real sensor accuracy and authenticated physical lineage set aside by reviewer — synthetic independent verifier/channel and declared dataset root IDs are software assumptions, not external authentication — cost if wrong: a production adapter would need additional independent validation and provenance before use.

- Final: Ruling: numerical, particle and learned conditional-completion adapters set aside by reviewer — protocols and CPU learned objectives are implemented, validated inference adapters remain explicitly unavailable — cost if wrong: future experiments need adapter work and calibration before these distributions can be attributed.

- Final: Ruling: cross-domain binary feature mapping has no validated model — preserve unavailable EIG/posteriors and use bounded existing verification rather than fabricate a semantic-to-return mapping — cost if wrong: cross-domain experiments demonstrate expectation/control structure, not quantitatively calibrated EXPOSURE belief updates.

The mean-only ablation retains authorization, consent, constraint and prerequisite gates, but does not apply the risk-sensitive harm threshold.

- Final: Ruling: scope inquiry routing to the exact population conditioned on actual observed features, while retaining the original attribution belief — the existing selector otherwise divides residual two-mode entropy by the full16-mode capacity and never selects positive-gain survey cases. Native entropy/gain are unchanged, every compatible conditional mode and fixed coordinate remains, both parent digests are retained, and the existing acquisition serializer/controller is unchanged. Cost if wrong: representation-dependent normalized routing can affect acquisition; analytic native-entropy equivalence, actual selected-survey and unavailable-monitor tests must pass, and experiments must be regenerated.

- Final: Ruling: publish staged research bundles through exclusive destination reservation and same-filesystem hard links, with the completion report last — avoids replacing even an empty destination created during staging and permits retries when cleanup succeeds. Cleanup attempts to remove only this invocation's links and is best-effort; failure or process termination may require a fresh output path or manual recovery. No runtime authority is involved. Cost if wrong: consumers must require the completion report and filesystems without hard-link support fail closed; document and test failure/race paths.

- Final: Ruling: decline the embedded ast-grep use-jsonify suggestion — these are JSON files, not Flask HTTP responses; json.dumps with finite-value checks is the appropriate encoding and adds no web dependency. Cost if wrong: an output-context bug would need an independent file-format reproduction; JSON roundtrip and staged-write tests cover this context.
