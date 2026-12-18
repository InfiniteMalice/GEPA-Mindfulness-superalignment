# Pareto constitutional amendment implementation plan

Use `superpowers:executing-plans` inline; a fresh reviewer checks the completed branch.
Repository instructions prohibit Markdown task tracking; the numbered sequence below is
the implementation design, and execution evidence lives in the task's audit directory.

**Goal:** Append the exact authorized Section 21 amendment with byte-preservation checks.
**Architecture:** Validate a fixed-length suffix against the independent authorized hash,
then remove only that suffix before invoking the existing historical preservation logic.
**Tech stack:** Python 3.10+, pytest, UTF-8 bytes and SHA-256; no new dependency.
**Spec:** `history/2026-12-18-pareto-values-design.md`, PR 1, and the attached maintainer spec.

## Constraints and review focus

Keep every prior constitutional byte, the baseline manifest, prior checks and CRLF rejection.
The suffix is exactly 1,361 bytes and hashes to
`bd57d31985fee9d7246d60ad5d516f3ed4366719cb9076faf5db9e88363dcf72`.
Append once inside Section 21; no Section 22. A valid suffix must not mask earlier edits,
duplicate headings, moved content, line-ending changes or trailing paragraphs. All these
failure modes receive mutation regression tests.

## Task 1: preservation tests and amendment

Files: `tests/test_graceful_failure_constitution.py`,
`docs/GEPA_Mindfulness_Constitution.md`.
Interface: `_without_pareto_amendment(raw: bytes) -> bytes` validates the reference length,
digest and sole heading occurrence, then returns exactly the preceding bytes. The existing
preservation test feeds that result into its otherwise unchanged historical logic.

1. Run the existing constitution, synthetic provenance and training eligibility suites.
2. Add the independent suffix validator, its placement test and parameterized byte mutations.
3. Run the constitution suite and confirm the missing amendment fails its new checks.
4. Extract the exact Markdown block from the supplied attachment, prepend one LF and append
   one LF, independently confirm the reference length/hash, and append bytes once.
5. Run the constitution suite and the relevant provenance/eligibility suites; expect exit 0.
6. Run Ruff, Black and `git diff --check`; expect exit 0. Confirm the baseline file is unchanged
   and the original document equals the exact prefix of the amended file.
7. Commit the scoped files and planning documents, obtain independent review, open the PR,
   address all review comments, verify CI and merge the reviewed commit.

## Review correction

Independent review reproduced an inherited gap: swapping two older authorized scoring
bullets passed the original historical check because that check removes the bullets before
hashing. Add a separate fixed digest of the entire 72,089-byte pre-amendment document at
`4d713b196595b328a832fcb1f2d70c106bfbe313`, including those prior insertions. Keep the
original manifest and historical checks unchanged. The reorder regression failed before
this correction. This extra reference enforces the requested every-prior-byte preservation.
