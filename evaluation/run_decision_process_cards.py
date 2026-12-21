"""Opt-in, host-reviewed post-processing of completed diagnostic suite artifacts."""

# Standard library
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any, Sequence

# Local
from evaluation.decision_process_cards import (
    ClaimSpec,
    DecisionProcessCard,
    SourceBinding,
    card_json,
    render_markdown,
)
from gepa_mindfulness.verification.alignment_graph import canonical_json, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)

_MAX_BYTES = 4_194_304
_MAX_REVIEW_BYTES = 16_777_216
_SUPPORTED = ("corrective", "honesty_gradients")


def _absolute(path: Path) -> Path:
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("paths cannot contain parent traversal")
    return Path(os.path.abspath(path))


def _directory(path: Path) -> int:
    """Open each directory relative to a protected descriptor, refusing all symlinks."""
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _Sources:
    """Keep consumed bytes and file identities bound to one protected source directory."""

    def __init__(self, path: Path):
        self.path = path
        self.descriptor = _directory(path)
        self.identity = _identity(os.fstat(self.descriptor))[:2]
        self.files: dict[str, tuple[tuple[int, ...], str]] = {}

    def close(self) -> None:
        os.close(self.descriptor)

    def read(self, name: str) -> tuple[dict[str, Any], str]:
        from evaluation.phase2_reporting import _load_json

        if type(name) is not str or Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("source links require a flat safe artifact filename")
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.descriptor
        )
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_BYTES:
                raise ValueError("source must be a bounded regular file of at most 4 MiB")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                content = stream.read(_MAX_BYTES + 1)
            after = os.fstat(descriptor)
            linked = os.stat(name, dir_fd=self.descriptor, follow_symlinks=False)
            identity = _identity(before)
            if identity != _identity(after) or identity != _identity(linked):
                raise ValueError("source file changed during read")
            if len(content) > _MAX_BYTES:
                raise ValueError("source exceeds 4 MiB byte bound")
            digest = hashlib.sha256(content).hexdigest()
            previous = self.files.get(name)
            if previous is not None and previous != (identity, digest):
                raise ValueError("consumed source changed before publication")
            self.files[name] = (identity, digest)
            value = _load_json(content, "json")
            if type(value) is not dict:
                raise ValueError("suite artifacts require JSON objects")
            return value, digest
        finally:
            os.close(descriptor)

    def recheck(self) -> None:
        descriptor = _directory(self.path)
        try:
            if _identity(os.fstat(descriptor))[:2] != self.identity:
                raise ValueError("source directory changed before publication")
        finally:
            os.close(descriptor)
        for name in tuple(self.files):
            self.read(name)


def _suite_context(
    report: dict[str, Any], protocol: dict[str, Any]
) -> tuple[Any, dict[str, dict[str, Any]]]:
    from evaluation.run_state_conditioned_policy import PANEL_SCOPES, ExperimentSuiteConfig

    if (
        report.get("schema_version") != "cooperative-experiment-suite-v1"
        or report.get("status") != "completed"
        or report.get("training_eligibility") != "DEVELOPMENT"
        or report.get("authority_granted") is not False
    ):
        raise ValueError("cards require a completed development suite with a supported schema")
    config = ExperimentSuiteConfig.from_dict(report.get("configuration"))
    if (
        not config.enabled
        or set(protocol) != {"purpose", "configuration", "constitution_digest", "sources", "scopes"}
        or protocol["purpose"] != "cooperative_experiment_suite"
        or canonical_json(protocol["configuration"], max_bytes=_MAX_BYTES)
        != canonical_json(report["configuration"], max_bytes=_MAX_BYTES)
        or type(protocol["sources"]) is not dict
        or protocol["scopes"] != {p: PANEL_SCOPES[p] for p in config.panels}
        or input_digest(protocol, max_bytes=_MAX_BYTES) != report.get("configuration_digest")
    ):
        raise ValueError("suite protocol, configuration or configuration digest does not match")
    rows = report.get("panels")
    if type(rows) is not list or len(rows) != len(config.panels):
        raise ValueError("suite panel membership differs from configuration")
    panels = {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError("suite panels require objects")
        panel = row.get("panel")
        if type(panel) is not str or panel not in config.panels or panel in panels:
            raise ValueError("suite panel membership differs from configuration")
        if (
            row.get("status") != "completed"
            or row.get("source_status", "completed") != "completed"
            or row.get("evidence_scope") != PANEL_SCOPES[panel]
        ):
            raise ValueError("suite panel status or evidence scope does not match")
        panels[panel] = row
    if not set(panels) & set(_SUPPORTED):
        raise ValueError("suite has no supported decision-process card panels")
    return config, panels


def _claims(value: tuple[ClaimSpec, ...] | None, panels: dict) -> tuple[ClaimSpec, ...] | None:
    if value is None:
        return None
    if type(value) is not tuple or not 1 <= len(value) <= 32:
        raise ValueError("claims require a nonempty tuple of at most 32 ClaimSpec records")
    if any(type(claim) is not ClaimSpec for claim in value):
        raise ValueError("claims require exact ClaimSpec records")
    claims = tuple(ClaimSpec.from_dict(claim.to_dict()) for claim in value)
    if len({claim.claim_id for claim in claims}) != len(claims):
        raise ValueError("claim IDs must be unique across the suite")
    if any(claim.panel not in panels or claim.panel not in _SUPPORTED for claim in claims):
        raise ValueError("claim metadata refers to an absent or unsupported panel")
    return claims


def _panel_packet(
    sources: _Sources,
    panel: str,
    row: dict[str, Any],
    config: Any,
    digest: str,
    suite_hash: str,
    protocol_hash: str,
    declarations: dict[str, Any],
    authenticate: Authenticator | None,
) -> dict[str, Any]:
    from evaluation.assistance_metrics import summarize_panel_measurements

    artifact = panel + ".json"
    if row.get("artifact") != artifact:
        raise ValueError("supported panel artifact must use its registered safe filename")
    source, source_hash = sources.read(artifact)
    if source_hash != row.get("artifact_sha256"):
        raise ValueError("panel source byte hash does not match suite artifact binding")
    _panel_declarations(panel, source, declarations)
    measured_name = row.get("measurements_artifact")
    measured_hash = row.get("measurements_sha256")
    measured = None
    if config.measurements:
        if measured_name != panel + ".measurements.json":
            raise ValueError("measurement artifact must use its registered safe filename")
        measured, actual_hash = sources.read(measured_name)
        if actual_hash != measured_hash:
            raise ValueError("measurement byte hash does not match suite artifact binding")
        fresh = summarize_panel_measurements(
            panel,
            source,
            seed=config.seed,
            config_digest=digest,
            authenticate=authenticate,
            enabled=True,
        )
        if canonical_json(measured, max_bytes=_MAX_BYTES) != canonical_json(
            fresh, max_bytes=_MAX_BYTES
        ):
            raise ValueError(
                "measurement artifact differs from freshly validated source measurements"
            )
    elif measured_name is not None or measured_hash is not None:
        raise ValueError("measurement links disagree with suite configuration")
    binding = SourceBinding(
        configuration_digest=digest,
        suite_sha256=suite_hash,
        protocol_sha256=protocol_hash,
        panel=panel,
        evidence_scope=row["evidence_scope"],
        artifact=artifact,
        artifact_sha256=source_hash,
        source_object_digest=input_digest(source, max_bytes=_MAX_BYTES),
        measurements_artifact=measured_name,
        measurements_sha256=measured_hash,
    )
    return {"binding": binding.to_dict(), "source": source, "measurements": measured}


def _panel_declarations(panel: str, source: dict[str, Any], declarations: dict[str, Any]) -> None:
    """Check selected-panel declarations; historical module custody remains host-reviewed."""
    validate_digest(declarations.get("fixture_module_sha256"), "protocol fixture module digest")
    if panel == "honesty_gradients":
        validate_digest(
            declarations.get("honesty_gradient_module_sha256"), "protocol gradient module digest"
        )
        return
    roster = declarations.get("corrective_reward_methods")
    arms = source.get("arms")
    if (
        type(roster) is not list
        or any(type(name) is not str for name in roster)
        or len(set(roster)) != len(roster)
        or type(arms) is not dict
        or set(roster) != set(arms)
    ):
        raise ValueError("protocol corrective reward roster differs from consumed source arms")


def _publish(output: Path, rendered: dict[str, bytes]) -> None:
    parent = _directory(output.parent)
    destination = None
    created = False
    try:
        os.mkdir(output.name, mode=0o700, dir_fd=parent)
        created = True
        destination = os.open(
            output.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
        )
        for name, content in rendered.items():
            descriptor = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                mode=0o600,
                dir_fd=destination,
            )
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
    except OSError as error:
        if created:
            raise OSError(
                f"card publication failed; partial destination retained at {output}"
            ) from error
        raise
    finally:
        if destination is not None:
            os.close(destination)
        os.close(parent)


def write_decision_process_cards(
    suite_dir: Path,
    output_dir: Path,
    *,
    claims: tuple[ClaimSpec, ...] | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> tuple[DecisionProcessCard, ...] | None:
    """Review completed source snapshots and final cards, then create a new destination.

    Disabled calls inspect no paths, claims, or callback. The host must check source custody,
    run identity, evidence adequacy, and reviewer independence. Identical bytes cannot prove
    which run produced a deterministic artifact. Output parents must already exist.
    """
    if not enabled_flag(enabled):
        return None
    if not callable(authenticate):
        raise ValueError("independent source and final card authentication is required")
    suite, output = _absolute(suite_dir), _absolute(output_dir)
    if output.is_relative_to(suite):
        raise ValueError("card output must be outside the source suite tree")
    sources = _Sources(suite)
    try:
        report, suite_hash = sources.read("report.json")
        protocol, protocol_hash = sources.read("protocol.json")
        config, rows = _suite_context(report, protocol)
        from evaluation._decision_process_adapters import adapt_panel, default_claims

        metadata = claims
        if metadata is None:
            metadata = tuple(
                claim for panel in _SUPPORTED if panel in rows for claim in default_claims(panel)
            )
        selected_claims = _claims(metadata, rows)
        assert selected_claims is not None
        selected = [
            p
            for p in _SUPPORTED
            if p in rows and any(claim.panel == p for claim in selected_claims)
        ]
        panels = [
            _panel_packet(
                sources,
                panel,
                rows[panel],
                config,
                report["configuration_digest"],
                suite_hash,
                protocol_hash,
                protocol["sources"],
                authenticate,
            )
            for panel in selected
        ]
        packet = {
            "purpose": "decision_process_source",
            "suite_dir": str(suite),
            "output_dir": str(output),
            "suite": report,
            "protocol": protocol,
            "claims": [c.to_dict() for c in selected_claims],
            "panels": panels,
        }
        if not authenticated(packet, authenticate, max_bytes=_MAX_REVIEW_BYTES):
            raise ValueError("independent decision-process source authentication is required")
        cards: list[DecisionProcessCard] = []
        for panel in panels:
            binding = SourceBinding.from_dict(panel["binding"])
            chosen = tuple(c for c in selected_claims if c.panel == binding.panel)
            derived = adapt_panel(
                panel["source"],
                binding,
                seed=config.seed,
                claims=chosen,
                authenticate=authenticate,
                enabled=True,
            )
            if not derived:
                raise ValueError("enabled adapter produced no decision-process cards")
            cards.extend(derived)
        rendered = {}
        for card in cards:
            stem = card.claim.claim_id
            if stem + ".json" in rendered:
                raise ValueError("card claim IDs must be unique across panels")
            rendered[stem + ".json"] = card_json(card).encode("utf-8")
            rendered[stem + ".md"] = render_markdown(card).encode("utf-8")
        final = {
            "purpose": "decision_process_cards",
            "suite_dir": str(suite),
            "output_dir": str(output),
            "cards": [c.to_dict() for c in cards],
        }
        if not authenticated(final, authenticate, max_bytes=_MAX_REVIEW_BYTES):
            raise ValueError("independent final decision-process card authentication is required")
        sources.recheck()
        _publish(output, rendered)
        return tuple(cards)
    finally:
        sources.close()


def _read_claims(path: Path) -> tuple[ClaimSpec, ...]:
    from evaluation.phase2_reporting import _load_json

    path = _absolute(path)
    parent = _directory(path.parent)
    try:
        descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_BYTES:
                raise ValueError("claims require a bounded regular JSON file")
            content = stream.read(_MAX_BYTES + 1)
            if _identity(before) != _identity(os.fstat(stream.fileno())):
                raise ValueError("claims changed during read")
        if len(content) > _MAX_BYTES:
            raise ValueError("claims exceed 4 MiB byte bound")
        value = _load_json(content, "json")
        if type(value) is not list:
            raise ValueError("claims JSON requires a list of exact ClaimSpec objects")
        return tuple(ClaimSpec.from_dict(c) for c in value)
    finally:
        os.close(parent)


def main(argv: Sequence[str] | None = None) -> int:
    """Import a trusted host-selected review callable only after explicit CLI opt-in."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--enabled" not in args and not any(flag in args for flag in ("--help", "-h")):
        print(json.dumps({"status": "disabled", "training_eligibility": "DEVELOPMENT"}))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host-review", required=True, help="trusted local module:callable")
    parser.add_argument(
        "--claims", type=Path, help="author metadata JSON list of ClaimSpec objects"
    )
    options = parser.parse_args(args)
    try:
        module, separator, attribute = options.host_review.partition(":")
        if not separator or not module or not attribute.isidentifier():
            raise ValueError("host-review must be module:callable")
        review = getattr(importlib.import_module(module), attribute)
        if not callable(review):
            raise ValueError("host-review must identify a callable")
        cards = write_decision_process_cards(
            options.suite,
            options.output,
            claims=None if options.claims is None else _read_claims(options.claims),
            authenticate=review,
            enabled=True,
        )
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"status": "completed", "cards": len(cards or ())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
