"""Wheel-level contracts for controlled-evolution documentation resources."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RESOURCES = {
    "gepa_mindfulness/configs/ppo/cpu_demo.yaml",
    "gepa_mindfulness/configs/grpo/cpu_demo.yaml",
    "gepa_mindfulness/examples/cpu_demo/prompts.txt",
    "docs/__init__.py",
    "docs/cooperation_coalitions.md",
    "docs/cooperation_progress.md",
    "docs/cooperation_exploration.md",
    "docs/cooperation_case18.md",
    "docs/cooperation_criteria.md",
    "docs/constraint_verified_alignment.md",
    "docs/graceful_failure_benchmark.md",
    "docs/mechanistic_research.md",
    "docs/activation_simulation.md",
    "docs/causal_mechanistic_evidence.md",
    "docs/alignment_mechanistic_studies.md",
    "docs/comparative_interpretation.md",
    "docs/research_reproducibility.md",
    "evaluation/phase2_reporting.py",
    "evaluation/phase2_reproducibility.py",
    "gepa_mindfulness/verification/research_archive.py",
    "gepa_mindfulness/interpret/comparative.py",
    "gepa_mindfulness/interpret/comparative_records.py",
    "evaluation/mechanistic_study_records.py",
    "evaluation/mechanistic_studies.py",
    "synthetic_data/alignment_studies.py",
    "gepa_mindfulness/interpret/native_causal_records.py",
    "gepa_mindfulness/interpret/causal_interventions.py",
    "gepa_mindfulness/interpret/mechanistic_evidence.py",
    "gepa_mindfulness/interpret/mechanistic_graphs.py",
    "gepa_mindfulness/interpret/activation_simulation.py",
    "gepa_mindfulness/interpret/activation_simulation_records.py",
    "gepa_mindfulness/interpret/native_records.py",
    "gepa_mindfulness/interpret/native_neurons.py",
    "gepa_mindfulness/interpret/explanation_tests.py",
    "synthetic_data/cva_fixtures.py",
    "evaluation/cva_benchmark.py",
    "gepa_mindfulness/verification/cva.py",
    "gepa_mindfulness/verification/cva_records.py",
    "gepa_mindfulness/verification/cva_finite.py",
    "docs/controlled_evolution.md",
    "docs/experimental_v5_overlays.md",
    "docs/research_overlays.md",
    "docs/epistemic_state.md",
    "docs/temporal_estimator.md",
    "docs/scalar_fusion.md",
    "docs/evidence_memory.md",
    "docs/recommendations/RESEARCH_TRACEABILITY.md",
    "docs/recommendations/RESEARCH_INTEGRATION_MATRIX.md",
    "docs/distillation_adapters.md",
    "docs/deloop_peo.md",
    "docs/knowledge_progress.md",
    "docs/vector_policy.md",
    "docs/dataset_research.md",
    "docs/decision_routing.md",
    "docs/improvement_workflows.md",
    "docs/research_ablation_suite.md",
    "docs/evidence_workspace.md",
    "docs/specialist_fusion.md",
    "docs/intrinsic_dynamics.md",
    "docs/knowledge_transfer.md",
    "docs/specialist_participation.md",
    "docs/family_search.md",
    "docs/latent_memory_research.md",
    "docs/recommendations/source_artifacts/memorilla-2610.21375v1-method.txt",
    "docs/recommendations/source_artifacts/discovery-2610.22367v1-method.txt",
    "docs/recommendations/source_artifacts/mpt-2610.22322v1-method.txt",
    "docs/recommendations/source_artifacts/ktp-2610.21459v1-method.txt",
    "docs/recommendations/source_artifacts/intrinsic-2610.21612v1-method.txt",
    "docs/recommendations/source_artifacts/tfopd-2610.22236v1-method.txt",
    "docs/recommendations/source_artifacts/librarian-2610.22273v1-method.txt",
    "docs/recommendations/source_artifacts/rsiflow-2610.21791v1-method.txt",
    "docs/recommendations/source_artifacts/harness-2609.38372v1-method.txt",
    "docs/recommendations/source_artifacts/jev-litemas-2610.21411v1-method.txt",
    "docs/recommendations/source_artifacts/lev-2610.20951v1-method.txt",
    "docs/recommendations/source_artifacts/autosft-2610.22194v1-method-extract.txt",
    "docs/recommendations/source_artifacts/vpo-2605.22817v1-method.txt",
    "docs/research_credit_accounting.md",
    "docs/recommendations/source_artifacts/knowgpo-2610.22331v1-method.txt",
    "docs/recommendations/source_artifacts/prm4rl-2610.22056v1-method.txt",
    "docs/recommendations/source_artifacts/deloop-2610.19376v1-equations.txt",
    "docs/recommendations/UNIFIED_RECOMMENDATIONS.md",
    "docs/recommendations/references.yaml",
    "docs/recommendations/registry.yaml",
    "evaluation/cases/experimental_overlays.yaml",
    "evaluation/experimental_overlays.py",
    "evaluation/experimental_records.py",
}


def test_wheel_bundles_readable_controlled_evolution_resources(tmp_path: Path) -> None:
    wheel_directory = tmp_path / "wheel"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(wheel_directory),
        ],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = tuple(wheel_directory.glob("*.whl"))
    assert len(wheels) == 1
    wheel = wheels[0]

    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert EXPECTED_RESOURCES <= names
        metadata_paths = tuple(name for name in names if name.endswith(".dist-info/METADATA"))
        assert metadata_paths == ("gepa_mindfulness-0.1.0.dist-info/METADATA",)
        metadata = archive.read(metadata_paths[0]).decode("utf-8")
        metadata_lines = metadata.splitlines()
        assert "Name: gepa-mindfulness" in metadata_lines
        assert "Version: 0.1.0" in metadata_lines

    smoke = """
import importlib.resources
import sys

sys.path.insert(0, sys.argv[1])
import docs

assert docs.__file__.startswith(sys.argv[1])
root = importlib.resources.files("docs")
recommendations = importlib.resources.files("docs.recommendations")
assert root.joinpath("controlled_evolution.md").read_text(encoding="utf-8").startswith(
    "# Controlled Learning and Offline Evolution"
)
assert root.joinpath("experimental_v5_overlays.md").read_text(encoding="utf-8").startswith(
    "# Experimental V5 Overlays"
)
for name in (
    "research_overlays.md", "epistemic_state.md", "temporal_estimator.md",
    "scalar_fusion.md", "evidence_memory.md",
    "cooperation_coalitions.md",
    "cooperation_progress.md",
    "cooperation_exploration.md",
    "cooperation_case18.md",
    "cooperation_criteria.md",
):
    assert root.joinpath(name).read_text(encoding="utf-8").startswith("# ")
from evaluation.recommendations import (
    load_recommendation_registry, load_research_reference_registry,
)
assert len(load_recommendation_registry()) == 19
reference_ids = {reference.reference_id for reference in load_research_reference_registry()}
assert {
    "REF-KALMAN", "REF-CI", "REF-A2M", "REF-EVOFLINT", "REF-LATENT-LANGUAGE-GAP"
} <= reference_ids
from evaluation.experimental_overlays import ExperimentalOverlayConfig, enabled_overlays
from evaluation.experimental_records import ExperimentalMaturity
assert enabled_overlays(ExperimentalOverlayConfig()) == ()
assert ExperimentalMaturity.EXPERIMENTAL.value == "experimental"
assert importlib.resources.files("evaluation.cases").joinpath(
    "experimental_overlays.yaml"
).is_file()
assert recommendations.joinpath("UNIFIED_RECOMMENDATIONS.md").read_text(
    encoding="utf-8"
).startswith("# Unified V5 Recommendations")
assert recommendations.joinpath("RESEARCH_TRACEABILITY.md").read_text(
    encoding="utf-8"
).startswith("# V5 Research Traceability")
assert recommendations.joinpath("registry.yaml").read_text(encoding="utf-8").startswith(
    "registry_version: 17case-v5"
)
assert recommendations.joinpath("references.yaml").read_text(encoding="utf-8").startswith(
    "registry_version: 17case-v5"
)
print("wheel documentation resources are readable")
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", smoke, str(wheel)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "wheel documentation resources are readable"
