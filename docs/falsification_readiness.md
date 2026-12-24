# Falsification pilot: local contracts and NO-GO readiness

`evaluation/falsification_readiness.py --config evaluation/falsification_v1/readiness_config.json`
is a read-only preflight. Exit 2 means blocked. No canonical or staging directory is created
by a blocked preflight or initialization. The CLI does not run Gates 1–5.

The CLI currently has no deployed external trust adapter. `_authority_blockers` therefore
always reports `EXECUTION_AUTHORITY_UNVERIFIED`, `MODEL_AUTHORITY_UNVERIFIED`,
`VALIDATOR_AUTHORITY_UNVERIFIED`, `EXTERNAL_REVIEW_REQUIRED`, and
`OPTIMIZER_ISOLATION_UNVERIFIED`. It does not execute the configured Python interpreter or
harness launcher while these prerequisites are absent. Owner/mode checks and script hashes
cannot authenticate interpreter dependencies, standard libraries, import hooks, launcher
closure, model provenance, or reviewer independence. Integrating a host trust adapter is
separate work; changing these blockers to unconditional success would remove the boundary.

`evaluation/falsification_authority.py` defines the authentication interface. Model identity
includes provider, family, checkpoint digest, configuration digest and authority source.
Independent evaluators need distinct providers, families and checkpoints. The host must
resolve aliases and authenticate those claims. External approval binds the requested scope,
including the execution closure, candidate, benchmark, scorer, protocol and environment.
A local pilot receipt, a model tag, a claimed approval boolean or an unauthenticated JSON
statement cannot authorize scientific admission, promotion, or execution. Host callback
configuration is a trust boundary; no signer, trust registry or callback is installed by this
change. See `tests/test_falsification_authority.py` for the rejection contract.

Preflight validates the exact public/protocol contracts and byte hashes without interpreting
protected answers. Only `scorer.verify_protected_artifact` parses the external answer key.
The benchmark source references point into repository gold files, so process/filesystem
isolation remains a required external control even when the key itself is external.
The historical generation receipt binds the original generator bytes; changing generator
code does not rewrite the historical receipt or establish a new dataset generation.

Readiness config `scorer_sha256` binds the raw scorer artifact. Scoring receipts use
`scorer.scorer_sha256()` to bind the local scorer and interpretation-code bundle. These are
different domains. Neither hash authenticates dependency closure or external authority.
The protocol fixes a ten-case evaluation-only pilot, with zero optimizer updates; the
new development evolution loop refuses that pilot. See `evaluation/falsification_v1/README.md`
and `docs/operational_evolution.md` for objective definitions and development search limits.

Readiness reports contain start/end nanosecond timestamps, root device/inode identities,
and repository state. `snapshot_semantics=interval_revalidated_not_atomic` explicitly means
that observations occur over an interval. Local roots, artifacts and Git state are checked
again. This is not a filesystem snapshot or proof against a hostile actor with the same OS
identity. Such isolation remains unverified. Git probes disable filesystem-monitor hooks
and optional index writes. Lazy fetch and all Git transports are disabled. Readiness does not invoke `git status` or working-tree conversion:
those operations can execute configured content filters. It compares index/tree entries and
raw working bytes/modes itself. Unsupported gitlinks or filter/line-ending transformations
fail closed, even if interactive Git would consider a transformed worktree clean. Exact root
checks include relevant untracked files, with no blanket `runs/` or `.kernel/` exemptions.

Loopback inventory accepts literal loopback addresses, disables proxy discovery, rejects
redirects and unexpected envelopes, limits response size to 1 MiB, and sets a 3-second I/O
timeout. Inventory digests and families are observations, not authenticated model origin.
An unavailable endpoint remains `OLLAMA_UNAVAILABLE`; the CLI starts no model service.

Initialization has no caller-report argument. It performs a fresh preflight, checks the
observed root identities, opens the destination parent relative to the root descriptor,
and uses no-follow operations. It rechecks local identity before staging/publication,
fsyncs the manifest and staging directory, and publishes with Linux `renameat2` using
`RENAME_NOREPLACE`. Unsupported publication fails closed. The destination parent is fsynced.
Post-publication durability or destination uncertainty returns `status=indeterminate` and
CLI exit 3; the directory may already exist and is not described as rolled back.
Pre-publication failures use exit 1, retain the primary exception class and report
`cleanup_residue=true` when cleanup or cleanup durability cannot be confirmed. Exception
text is suppressed to avoid propagating input secrets. Cleanup verifies the staging name still identifies the pinned directory before deleting
its manifest. A displaced directory or unknown residue is reported and retained. A
post-publication inode mismatch reports indeterminate, never committed. Host filesystem
isolation is required to prevent hostile same-user replacement during the rename syscall.
Cleanup never deletes an existing canonical destination. Publication tests simulate authority only in isolated temporary
directories; they do not validate or install real authority.

Verification lives in `tests/test_falsification_readiness.py`,
`tests/test_falsification_security.py`, and `tests/test_falsification_authority.py`.
There is no green-readiness, completed-gate, real-model, or scientific-validity claim here.
