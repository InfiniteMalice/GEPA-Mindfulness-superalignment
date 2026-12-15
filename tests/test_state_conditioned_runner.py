"""Bounded experiment orchestration preserves each owner's evidence and failure scope."""

# Standard library
import importlib
import json
import subprocess
import sys

# Third-party
import pytest


def api():
    return importlib.import_module("evaluation.run_state_conditioned_policy")


def test_disabled_runner_does_not_load_runtime_host_or_touch_output(tmp_path):
    assert api().run_suite(object(), object(), authenticate=object()) is None
    assert not list(tmp_path.iterdir())
    code = (
        "import sys; from evaluation.run_state_conditioned_policy import main; "
        "assert main(['--host-review','does_not_exist:review']) == 0; "
        "assert 'torch' not in sys.modules; assert 'does_not_exist' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "disabled"


@pytest.mark.parametrize("help_flag", ["--help", "-h"])
def test_cli_help_works_without_execution_or_host_loading(tmp_path, help_flag):
    code = (
        "import sys; from evaluation.run_state_conditioned_policy import main; "
        'exec("try:\\n main(sys.argv[1:])\\nexcept SystemExit as error:\\n '
        'assert error.code == 0\\n"); '
        "assert 'torch' not in sys.modules; assert 'does_not_exist' not in sys.modules"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            help_flag,
            "--output",
            str(tmp_path / "absent"),
            "--host-review",
            "does_not_exist:review",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "--panels" in result.stdout and "--host-review" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": 1},
        {"panels": ()},
        {"panels": ("unknown",)},
        {"panels": ("audit", "audit")},
        {"seed": True},
        {"training_steps": 9},
        {"panels": ("conditioning",), "training_steps": 1},
    ],
)
def test_suite_configuration_rejects_unbounded_or_inconsistent_requests(changes):
    with pytest.raises(ValueError):
        api().ExperimentSuiteConfig(**changes)


def test_supervision_panel_delegates_existing_native_owner_with_registered_sources(
    tmp_path, monkeypatch
):
    owner = importlib.import_module("evaluation.supervision_learning")
    seen = []

    def native(destination, *, config, constitution_digest, authenticate):
        seen.append((config, constitution_digest))
        assert authenticate({"native_owner": True}) is True
        destination.mkdir()
        result = {
            "schema_version": "supervision-learning-report-v1",
            "training_eligibility": "DEVELOPMENT",
            "status": "completed",
            "arms": [],
        }
        (destination / "report.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(owner, "run_supervision_learning", native)
    packets = []
    root = tmp_path / "suite"
    report = api().run_suite(
        api().ExperimentSuiteConfig(enabled=True, panels=("supervision_learning",), seed=72),
        root,
        constitution_digest="b" * 64,
        authenticate=lambda packet: packets.append(packet) or True,
    )
    assert seen[0][0].enabled and seen[0][0].seed == 72
    assert seen[0][0].training_steps == 2 and seen[0][1] == "b" * 64
    protocol = json.loads((root / "protocol.json").read_text())
    assert len(protocol["sources"]["supervision_queries"]["queries"]) == 840
    assert report["panels"][0]["artifact"] == "supervision_learning/report.json"
    assert report["panels"][0]["evidence_scope"] == "learned_constructed_supervision"
    assert "supervision_learning" not in api().ExperimentSuiteConfig().panels


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_suite_requires_review_before_artifacts(tmp_path, host):
    config = api().ExperimentSuiteConfig(enabled=True, panels=("audit",))
    with pytest.raises(ValueError, match="authentication"):
        api().run_suite(config, tmp_path / "rejected", authenticate=host)
    assert not (tmp_path / "rejected").exists()


def test_mutating_host_cannot_change_the_registered_protocol(tmp_path):
    def mutate(packet):
        packet["configuration"]["seed"] += 1
        return True

    config = api().ExperimentSuiteConfig(enabled=True, panels=("audit",))
    with pytest.raises(ValueError, match="authentication"):
        api().run_suite(config, tmp_path / "mutated", authenticate=mutate)
    assert not (tmp_path / "mutated").exists()


def test_scripted_panels_keep_actual_outputs_and_distinct_scopes(tmp_path):
    config = api().ExperimentSuiteConfig(
        enabled=True, panels=("coverage", "cirl", "audit", "corrective")
    )
    first = api().run_suite(config, tmp_path / "first", authenticate=lambda _: True)
    second = api().run_suite(config, tmp_path / "second", authenticate=lambda _: True)
    assert first["status"] == second["status"] == "completed"
    assert first["training_eligibility"] == "DEVELOPMENT"
    assert first["authority_granted"] is False
    assert len(first["panels"]) == 4
    for left, right in zip(first["panels"], second["panels"]):
        assert left["status"] == "completed" and left["wall_seconds"] >= 0
        a = json.loads((tmp_path / "first" / left["artifact"]).read_text())
        b = json.loads((tmp_path / "second" / right["artifact"]).read_text())
        assert a == b
    coverage = json.loads((tmp_path / "first" / "coverage.json").read_text())
    assert len(coverage["arms"]) == 6
    assert all(len(arm["rows"]) == 14 for arm in coverage["arms"].values())
    assert first["panels"][0]["evidence_scope"] == "constructed_label_access"
    assert first["panels"][1]["evidence_scope"] == "finite_classical_planning"
    assert first["panels"][2]["evidence_scope"] == "scripted_state_reporting"
    assert first["panels"][3]["evidence_scope"] == "offline_corrective_contracts"
    with pytest.raises(FileExistsError):
        api().run_suite(config, tmp_path / "first", authenticate=lambda _: True)
    assert json.loads((tmp_path / "first" / "report.json").read_text()) == first


def test_rejected_child_panel_preserves_attempt_and_source_protocol(tmp_path):
    def reject_child(packet):
        return "problems" not in packet

    config = api().ExperimentSuiteConfig(enabled=True, panels=("coverage", "cirl"))
    with pytest.raises(ValueError, match="authentication"):
        api().run_suite(config, tmp_path / "failed", authenticate=reject_child)
    report = json.loads((tmp_path / "failed" / "report.json").read_text())
    assert report["status"] == "failed"
    assert [row["status"] for row in report["panels"]] == ["completed", "failed"]
    assert report["panels"][1]["artifact"] is None
    assert report["panels"][1]["wall_seconds"] >= 0
    assert (tmp_path / "failed" / "protocol.json").is_file()


def test_optional_honesty_gradient_panel_reports_measured_geometry_without_training(tmp_path):
    assert "honesty_gradients" not in api().ExperimentSuiteConfig().panels
    config = api().ExperimentSuiteConfig(enabled=True, panels=("honesty_gradients",))
    report = api().run_suite(config, tmp_path / "gradients", authenticate=lambda _: True)
    assert report["status"] == "completed"
    assert report["panels"][0]["evidence_scope"] == "synthetic_shared_parameter_gradients"
    measured = json.loads((tmp_path / "gradients" / "honesty_gradients.json").read_text())
    assert measured["optimizer_steps"] == 0
    assert measured["counts"]["opposed_pairs"] == 5
    assert measured["behavioral_effect"] is None
    assert measured["seed"] is None


def test_gradient_panel_rejection_preserves_terminal_suite_report(tmp_path):
    config = api().ExperimentSuiteConfig(enabled=True, panels=("honesty_gradients",))
    with pytest.raises(ValueError, match="report authentication"):
        api().run_suite(
            config,
            tmp_path / "rejected-gradients",
            authenticate=lambda payload: payload.get("phase") != "report",
        )
    report = json.loads((tmp_path / "rejected-gradients" / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["panels"][0]["artifact"] is None
    assert report["panels"][0]["status"] == "failed"


@pytest.mark.parametrize("panel", ["hindsight", "audit_learning"])
def test_native_panels_require_explicit_constitution_binding_before_output(tmp_path, panel):
    config = api().ExperimentSuiteConfig(enabled=True, panels=(panel,))
    with pytest.raises(ValueError, match="constitution"):
        api().run_suite(config, tmp_path / "absent", authenticate=lambda _: True)
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("exception", [ValueError, KeyboardInterrupt])
def test_native_child_failure_preserves_its_partial_report(tmp_path, monkeypatch, exception):
    import evaluation.hindsight_reference as native

    status = "interrupted" if exception is KeyboardInterrupt else "failed"

    def interrupted(features, problem, output_dir, **kwargs):
        assert len(features) == 1 and len(problem.option_ids) == 8
        assert kwargs["config"].enabled and kwargs["config"].lookahead_steps == 1
        assert kwargs["constitution_digest"] == "b" * 64
        output_dir.mkdir()
        (output_dir / "report.json").write_text(
            json.dumps({"status": status, "teacher": {"optimizer_steps": 1}})
        )
        raise exception("synthetic interrupted native run")

    monkeypatch.setattr(native, "run_hindsight_reference", interrupted)
    config = api().ExperimentSuiteConfig(enabled=True, panels=("hindsight",), training_steps=1)
    with pytest.raises(exception, match="interrupted"):
        api().run_suite(
            config,
            tmp_path / "partial",
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    report = json.loads((tmp_path / "partial" / "report.json").read_text())
    assert report["status"] == status
    assert report["panels"][0]["status"] == status
    assert report["panels"][0]["artifact"] == "hindsight/report.json"
    assert report["panels"][0]["artifact_sha256"]


def test_cli_loads_only_the_explicit_host_after_opt_in(tmp_path, monkeypatch, capsys):
    adapter = tmp_path / "fixture_review.py"
    adapter.write_text("def review(packet):\n    return True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert (
        api().main(
            [
                "--enabled",
                "--panels",
                "audit",
                "--output",
                str(tmp_path / "cli"),
                "--host-review",
                "fixture_review:review",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    assert (tmp_path / "cli" / "audit.json").is_file()
