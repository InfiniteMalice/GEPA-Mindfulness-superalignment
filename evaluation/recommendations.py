"""Strict package-resource loaders for V5 recommendation and research registries."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

import yaml

REGISTRY_VERSION = "17case-v5"
RECOMMENDATION_IDS = tuple(f"REC-{number:03d}" for number in range(1, 20))
RECOMMENDATION_PRIORITIES = ("P0",) * 5 + ("P1",) * 5 + ("P2",) * 9
ALLOWED_PRIORITIES = frozenset({"P0", "P1", "P2"})
ALLOWED_STATUSES = frozenset(
    {"proposed", "experimental", "accepted", "implemented", "rejected", "superseded"}
)
REFERENCE_IDS = (
    "REF-HEART",
    "REF-PEARL",
    "REF-SEGOS",
    "REF-COEVOLVE",
    "REF-CONSISTENCY",
    "REF-DSR",
    "REF-EDGEMEM",
    "REF-GRAPHMEM",
    "REF-SHEAVES",
    "REF-HERO",
    "REF-SAE",
    "REF-BIOMETRIC-MEM",
    "REF-HOH",
    "REF-AGENTSCOPE",
    "REF-REPOTOSKILL",
    "REF-SKILLGLOW",
    "REF-MASKILLS",
    "REF-WMLLM",
    "REF-DWM",
    "REF-LEXICAL-PERTURB",
    "REF-TOKENIZER-BETRAYAL",
    "REF-SOT",
    "REF-KALMAN",
    "REF-FTA",
    "REF-PINNFORGE",
    "REF-C3-JEPA",
    "REF-AI-NEUROSCIENTIST",
    "REF-GRUET",
    "REF-DUAL-FRONTIER",
    "REF-DEEPO",
    "REF-CI",
    "REF-UNANIMITY",
    "REF-WSQEM",
    "REF-MEMCALIB",
    "REF-JITMEM",
    "REF-COMPKV",
    "REF-QWEN-PLANNER",
    "REF-SHARE-BORNE",
    "REF-A2M",
    "REF-EVOFLINT",
    "REF-COMM-BOTTLENECK",
    "REF-LOGICTRACK",
    "REF-LATENT-LANGUAGE-GAP",
    "REF-CDR",
    "REF-TTSE",
    "REF-JEV-MEM",
    "REF-CLM",
    "REF-TOOLLERY",
    "REF-SEEK",
    "REF-LADDER",
    "REF-REASONING-TOPOLOGY",
    "REF-ARISE",
    "REF-TABPFN-35",
    "REF-VGCOMPILER",
    "REF-PHYSICAL-LANGUAGES",
    "REF-GENERALIZED-TAMP",
    "REF-CHART",
    "REF-SPECTRAL-GROKKING",
    "REF-LOW-BIT-OPD",
    "REF-P-TTT",
    "REF-MECHBENCH",
    "REF-QUANTUM-THINK",
    "REF-CAT-SEARCH",
    "REF-PAWS",
    "REF-4BIT-QUANTIZERS",
    "REF-SRHARNESS",
    "REF-DOATLAS-2",
    "REF-ABGAZE",
    "REF-NIGHT-SCIENCE",
    "REF-RRSI",
    "REF-MEDRSI",
    "REF-SELF-HEALING",
    "REF-EVOIN",
    "REF-HELIX",
    "REF-CARE",
    "REF-AIDE2",
    "REF-RSI-MASTER",
    "REF-SENSITIVE-DEBATE",
    "REF-PLURPO",
    "REF-RECAST",
    "REF-TOPOGRAPHRAG",
    "REF-EXPERIENCEINDEX",
    "REF-MEMORY-VALIDITY",
    "REF-WINNERS-CURSE",
    "REF-KNOWLEDGE-WEAVER",
    "REF-WORLD-POTENTIAL",
    "REF-STATION",
    "REF-SIFT",
    "REF-PERSON-TTS",
    "REF-CONVEX-CONCAVE-RL",
    "REF-WEATHER-CLIMATE",
    "REF-TALKING-LMS",
    "REF-ACTIONOPD",
    "REF-LOCD",
    "REF-SST",
    "REF-DELOOP",
    "REF-KNOWGPO",
    "REF-PRM4RL",
    "REF-VPO",
    "REF-AUTOSFT",
    "REF-JEV-LITEMAS",
    "REF-LEV",
    "REF-RSIFLOW",
    "REF-HARNESS-SELF-EVOLUTION",
    "REF-LIBRARIAN-AGENTS",
    "REF-TF-OPD",
    "REF-INTRINSIC-DYNAMICS",
    "REF-KTP",
    "REF-MPT",
    "REF-MULTI-FAMILY-DISCOVERY",
    "REF-MEMORILLA",
    "REF-STATE-TOKENS",
    "REF-OPHD",
    "REF-CIRL",
    "REF-DECISION-PROCESS-CARDS",
    "REF-CREDITBENCH",
    "REF-TACO",
    "REF-RETHINKING-ABSTRACTION",
    "REF-REASONING-CONFIDENCE",
    "REF-THOUGHT-CALIBRATION",
    "REF-LENGTH-PENALTIES-MONITORABILITY",
    "REF-METACOGNITIVE-HARNESS",
)
REFERENCE_ARXIV_IDS = (
    "2609.01736",
    "2609.02216",
    "2609.08228",
    "2609.09134",
    "2609.08832",
    "2609.05824",
    "2609.05553",
    "2609.08599",
    "2609.09056",
    "2609.08189",
    "2609.09113",
    "2609.08558",
    "2609.01481",
    "2609.02371",
    "2609.02749",
    "2609.02217",
    "2609.02094",
    "2609.01608",
    "2609.02885",
    "2608.22140",
    "2601.14658",
    "2609.16055",
    None,
    "2609.35732",
    "2609.23023",
    "2609.30214",
    "2609.25254",
    "2609.24831",
    "2609.26293",
    "2609.28570",
    None,
    "2609.26145",
    "2609.25555",
    "2609.24259",
    "2609.27334",
    "2609.26300",
    "2609.29892",
    "2609.35576",
    "2609.26761",
    "2609.00487",
    "2609.21509",
    "2609.21492",
    "2609.21662",
    "2609.22239",
    "2609.24289",
    "2609.23986",
    None,
    "2609.22218",
    "2609.29803",
    "2609.24346",
    "2609.24710",
    "2609.35532",
    "2609.17895",
    "2609.22327",
    "2609.23381",
    "2609.30233",
    "2609.22247",
    "2609.26679",
    "2609.26708",
    "2609.35109",
    "2609.35515",
    "2609.23016",
    "2609.25575",
    "2609.28547",
    "2609.25014",
    "2609.35501",
    "2609.35107",
    "2609.35296",
    "2609.35706",
    "2609.24972",
    "2609.24838",
    "2609.24130",
    "2609.35290",
    "2608.13951",
    "2606.19927",
    "2609.26457",
    "2609.35561",
    "2610.02557",
    "2610.02568",
    "2610.10507",
    "2610.09360",
    "2610.10091",
    "2610.10265",
    "2610.09239",
    "2610.10042",
    "2610.09560",
    "2610.08927",
    "2609.19526",
    "2610.09684",
    "2610.09108",
    "2610.09770",
    "2610.09064",
    "2610.19820",
    "2610.21427",
    "2610.22293",
    "2610.19376",
    "2610.22331",
    "2610.22056",
    "2605.22817",
    "2610.22194",
    "2610.21411",
    "2610.20951",
    "2610.21791",
    "2609.38372",
    "2610.22273",
    "2610.22236",
    "2610.21612",
    "2610.21459",
    "2610.22322",
    "2610.22367",
    "2610.21375",
    "2612.08012",
    "2612.08251",
    "1606.03137",
    "2612.27947",
    "2612.35807",
    "2612.35844",
    "2612.37879",
    None,
    None,
    "2607.09786",
    "2605.14186",
)
ALLOWED_METADATA_STATUSES = frozenset({"resolved", "unresolved"})

_REGISTRY_FIELDS = {"registry_version", "recommendations"}
_RECOMMENDATION_FIELDS = {
    "id",
    "title",
    "priority",
    "status",
    "rationale",
    "targets",
    "supersedes",
    "dependencies",
    "research_refs",
    "repo_refs",
    "acceptance_tests",
    "implementation_refs",
}
_RESEARCH_REGISTRY_FIELDS = {"registry_version", "references"}
_RESEARCH_REFERENCE_FIELDS = {
    "reference_id",
    "metadata_status",
    "supplied_title",
    "title",
    "authors",
    "year",
    "arxiv_id",
    "doi",
    "venue_status",
    "canonical_url",
    "recommendation_ids",
    "source_demonstrates",
    "repository_inference",
    "maturity",
    "local_repo_notes",
}
_ARXIV_ID_PATTERN = re.compile(r"\d{4}\.\d{4,5}\Z")
_DOI_PATTERN = re.compile(r"10\.\d{4,9}/\S+\Z")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects repeated keys before values are overwritten."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
            seen.add(key)
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable YAML mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate YAML mapping key {key!r}",
                key_node.start_mark,
            )
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True, slots=True)
class Recommendation:
    """One traceable V5 architectural recommendation."""

    recommendation_id: str
    title: str
    priority: str
    status: str
    rationale: str
    targets: tuple[str, ...]
    supersedes: tuple[str, ...]
    dependencies: tuple[str, ...]
    research_refs: tuple[str, ...]
    repo_refs: tuple[str, ...]
    acceptance_tests: tuple[str, ...]
    implementation_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResearchReference:
    """One primary-source research record and its restrained repository connection."""

    reference_id: str
    metadata_status: str
    supplied_title: str
    title: str | None
    authors: tuple[str, ...]
    year: int | None
    arxiv_id: str | None
    doi: str | None
    venue_status: str | None
    canonical_url: str
    recommendation_ids: tuple[str, ...]
    source_demonstrates: str
    repository_inference: str
    maturity: str
    local_repo_notes: tuple[str, ...]


def load_recommendation_registry() -> tuple[Recommendation, ...]:
    """Load both bundled V5 registries and return validated recommendations."""

    recommendations, _ = _load_registry_pair()
    return recommendations


def load_research_reference_registry() -> tuple[ResearchReference, ...]:
    """Load both bundled V5 registries and return validated research references."""

    _, references = _load_registry_pair()
    return references


def _load_registry_pair() -> tuple[tuple[Recommendation, ...], tuple[ResearchReference, ...]]:
    """Load and jointly validate the canonical recommendation and reference resources."""

    recommendation_payload = _load_registry_resource(
        "registry.yaml",
        "recommendation registry",
    )
    reference_payload = _load_registry_resource(
        "references.yaml",
        "research reference registry",
    )
    return _parse_registry_pair(recommendation_payload, reference_payload)


def _load_registry_resource(filename: str, description: str) -> Any:
    resource = resources.files("docs.recommendations").joinpath(filename)
    try:
        with resource.open("r", encoding="utf-8") as stream:
            return yaml.load(stream, Loader=_UniqueKeySafeLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"could not load bundled {description}: {exc}") from exc


def _parse_registry_pair(
    recommendation_payload: Any,
    reference_payload: Any,
) -> tuple[tuple[Recommendation, ...], tuple[ResearchReference, ...]]:
    """Parse both documents and enforce their shared relationship contract."""

    recommendations = _parse_recommendation_registry(recommendation_payload)
    references = _parse_research_reference_registry(reference_payload)
    _validate_cross_registry_relationships(recommendations, references)
    return recommendations, references


def _parse_recommendation_registry(payload: Any) -> tuple[Recommendation, ...]:
    """Validate one document without cross-registry checks.

    This private function is the explicit low-level boundary for isolated parser tests. Canonical
    callers must use :func:`load_recommendation_registry` or :func:`_parse_registry_pair` so REF
    endpoints and reciprocal edges are also validated.
    """

    registry = _require_mapping(payload, "recommendation registry")
    _validate_exact_fields(registry, _REGISTRY_FIELDS, "recommendation registry fields")
    _require_literal(registry["registry_version"], REGISTRY_VERSION, "registry_version")

    raw_recommendations = _require_list(registry["recommendations"], "recommendations")
    recommendations = tuple(
        _parse_recommendation(value, position)
        for position, value in enumerate(raw_recommendations, start=1)
    )
    _validate_registry_sequence(recommendations)
    _validate_relationships(recommendations)
    return recommendations


def _parse_research_reference_registry(payload: Any) -> tuple[ResearchReference, ...]:
    """Validate one reference document without cross-registry checks.

    This private function is the explicit low-level boundary for isolated parser tests. Canonical
    callers must use :func:`load_research_reference_registry` or :func:`_parse_registry_pair` so
    REC endpoints and reciprocal edges are also validated.
    """

    registry = _require_mapping(payload, "research reference registry")
    _validate_exact_fields(
        registry,
        _RESEARCH_REGISTRY_FIELDS,
        "research reference registry fields",
    )
    _require_literal(registry["registry_version"], REGISTRY_VERSION, "registry_version")

    raw_references = _require_list(registry["references"], "references")
    references = tuple(
        _parse_research_reference(value, position)
        for position, value in enumerate(raw_references, start=1)
    )
    _validate_reference_sequence(references)
    return references


def _parse_recommendation(value: Any, position: int) -> Recommendation:
    record = _require_mapping(value, f"recommendation at position {position}")
    recommendation_id = record.get("id", f"position {position}")
    context = f"{recommendation_id}"
    _validate_exact_fields(record, _RECOMMENDATION_FIELDS, f"{context} fields")
    parsed_id = _require_nonempty_string(record["id"], f"{context} id")
    status = _require_choice(record["status"], ALLOWED_STATUSES, f"{context} status")
    implementation_refs = _require_string_tuple(
        record["implementation_refs"],
        f"{context} implementation_refs",
    )
    for implementation_ref in implementation_refs:
        _validate_repo_relative_path(
            implementation_ref,
            f"{context} implementation_refs item",
        )
    if status == "implemented" and not implementation_refs:
        raise ValueError(f"{context} implemented status requires non-empty implementation_refs")
    return Recommendation(
        recommendation_id=parsed_id,
        title=_require_nonempty_string(record["title"], f"{context} title"),
        priority=_require_choice(record["priority"], ALLOWED_PRIORITIES, f"{context} priority"),
        status=status,
        rationale=_require_nonempty_string(record["rationale"], f"{context} rationale"),
        targets=_require_string_tuple(record["targets"], f"{context} targets", required=True),
        supersedes=_require_string_tuple(record["supersedes"], f"{context} supersedes"),
        dependencies=_require_string_tuple(record["dependencies"], f"{context} dependencies"),
        research_refs=_require_string_tuple(record["research_refs"], f"{context} research_refs"),
        repo_refs=_require_string_tuple(record["repo_refs"], f"{context} repo_refs", required=True),
        acceptance_tests=_require_string_tuple(
            record["acceptance_tests"],
            f"{context} acceptance_tests",
            required=True,
        ),
        implementation_refs=implementation_refs,
    )


def _parse_research_reference(value: Any, position: int) -> ResearchReference:
    record = _require_mapping(value, f"research reference at position {position}")
    reference_id = record.get("reference_id", f"position {position}")
    context = f"{reference_id}"
    _validate_exact_fields(record, _RESEARCH_REFERENCE_FIELDS, f"{context} fields")

    parsed_id = _require_nonempty_string(record["reference_id"], f"{context} reference_id")
    metadata_status = _require_choice(
        record["metadata_status"],
        ALLOWED_METADATA_STATUSES,
        f"{context} metadata_status",
    )
    arxiv_id = (
        None
        if record["arxiv_id"] is None
        else _require_arxiv_id(record["arxiv_id"], f"{context} arxiv_id")
    )
    title = _require_optional_string(record["title"], f"{context} title")
    authors = _require_string_tuple(record["authors"], f"{context} authors")
    year = _require_optional_year(record["year"], f"{context} year")
    doi = _require_optional_doi(record["doi"], f"{context} doi")
    venue_status = _require_optional_string(
        record["venue_status"],
        f"{context} venue_status",
    )
    source_demonstrates = _require_nonempty_string(
        record["source_demonstrates"],
        f"{context} source_demonstrates",
    )
    _validate_metadata_by_status(
        reference_id=parsed_id,
        metadata_status=metadata_status,
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        venue_status=venue_status,
        source_demonstrates=source_demonstrates,
    )

    if arxiv_id is None and doi is None:
        # CLM's official citation names a project/blog, without a paper identifier.
        if parsed_id != "REF-CLM":
            raise ValueError(f"{context} requires an arxiv_id or doi")
        expected_url = "https://github.com/Contrastive-LM/CLM"
    else:
        expected_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else f"https://doi.org/{doi}"
    canonical_url = _require_nonempty_string(
        record["canonical_url"],
        f"{context} canonical_url",
    )
    _require_literal(canonical_url, expected_url, f"{context} canonical_url")
    local_repo_notes = _require_string_tuple(
        record["local_repo_notes"],
        f"{context} local_repo_notes",
        required=True,
    )
    for note in local_repo_notes:
        _validate_repo_relative_path(note, f"{context} local_repo_notes item")

    return ResearchReference(
        reference_id=parsed_id,
        metadata_status=metadata_status,
        supplied_title=_require_nonempty_string(
            record["supplied_title"],
            f"{context} supplied_title",
        ),
        title=title,
        authors=authors,
        year=year,
        arxiv_id=arxiv_id,
        doi=doi,
        venue_status=venue_status,
        canonical_url=canonical_url,
        recommendation_ids=_require_string_tuple(
            record["recommendation_ids"],
            f"{context} recommendation_ids",
            required=True,
        ),
        source_demonstrates=source_demonstrates,
        repository_inference=_require_nonempty_string(
            record["repository_inference"],
            f"{context} repository_inference",
        ),
        maturity=_require_nonempty_string(record["maturity"], f"{context} maturity"),
        local_repo_notes=local_repo_notes,
    )


def _validate_registry_sequence(recommendations: tuple[Recommendation, ...]) -> None:
    identifiers = tuple(record.recommendation_id for record in recommendations)
    duplicate_ids = _duplicates(identifiers)
    if duplicate_ids:
        raise ValueError(f"recommendation registry contains duplicate IDs: {duplicate_ids}")
    if identifiers != RECOMMENDATION_IDS:
        raise ValueError(
            "recommendation IDs must be the ordered REC-001 through REC-019 sequence; "
            f"received {identifiers}"
        )

    priorities = tuple(record.priority for record in recommendations)
    if priorities != RECOMMENDATION_PRIORITIES:
        raise ValueError(
            "recommendation priority sequence must be five P0, five P1, then nine P2; "
            f"received {priorities}"
        )


def _validate_reference_sequence(references: tuple[ResearchReference, ...]) -> None:
    identifiers = tuple(record.reference_id for record in references)
    duplicate_ids = _duplicates(identifiers)
    if duplicate_ids:
        raise ValueError(f"research reference registry contains duplicate IDs: {duplicate_ids}")
    if identifiers != REFERENCE_IDS:
        raise ValueError(
            "research reference IDs must be the ordered requested sequence; "
            f"received {identifiers}"
        )

    arxiv_ids = tuple(record.arxiv_id for record in references)
    duplicate_arxiv_ids = _duplicates(value for value in arxiv_ids if value is not None)
    if duplicate_arxiv_ids:
        raise ValueError(
            "research reference registry contains duplicate arXiv IDs: " f"{duplicate_arxiv_ids}"
        )
    if arxiv_ids != REFERENCE_ARXIV_IDS:
        raise ValueError(
            "research reference arXiv IDs must be the ordered supplied arXiv sequence; "
            f"received {arxiv_ids}"
        )


def _validate_relationships(recommendations: tuple[Recommendation, ...]) -> None:
    known_ids = {record.recommendation_id for record in recommendations}
    for record in recommendations:
        for field_name, references in (
            ("dependencies", record.dependencies),
            ("supersedes", record.supersedes),
        ):
            if record.recommendation_id in references:
                raise ValueError(f"{record.recommendation_id} {field_name} must not self-reference")
            unknown = sorted(set(references) - known_ids)
            if unknown:
                raise ValueError(
                    f"{record.recommendation_id} {field_name} reference unknown IDs: {unknown}"
                )


def _validate_cross_registry_relationships(
    recommendations: tuple[Recommendation, ...],
    references: tuple[ResearchReference, ...],
) -> None:
    known_reference_ids = {record.reference_id for record in references}
    recommendation_reference_ids = {
        reference_id for record in recommendations for reference_id in record.research_refs
    }
    unknown_reference_ids = sorted(recommendation_reference_ids - known_reference_ids)
    if unknown_reference_ids:
        raise ValueError(
            "recommendation registry research_refs reference unknown IDs: "
            f"{unknown_reference_ids}"
        )

    known_recommendation_ids = {record.recommendation_id for record in recommendations}
    reference_recommendation_ids = {
        recommendation_id
        for record in references
        for recommendation_id in record.recommendation_ids
    }
    unknown_recommendation_ids = sorted(reference_recommendation_ids - known_recommendation_ids)
    if unknown_recommendation_ids:
        raise ValueError(
            "research reference registry recommendation_ids reference unknown IDs: "
            f"{unknown_recommendation_ids}"
        )

    recommendation_edges = {
        (record.recommendation_id, reference_id)
        for record in recommendations
        for reference_id in record.research_refs
    }
    reference_edges = {
        (recommendation_id, record.reference_id)
        for record in references
        for recommendation_id in record.recommendation_ids
    }
    missing_from_references = sorted(recommendation_edges - reference_edges)
    missing_from_recommendations = sorted(reference_edges - recommendation_edges)
    errors = []
    if missing_from_references:
        errors.append(
            "recommendation registry edges missing from research reference registry: "
            f"{missing_from_references}"
        )
    if missing_from_recommendations:
        errors.append(
            "research reference registry edges missing from recommendation registry: "
            f"{missing_from_recommendations}"
        )
    if errors:
        raise ValueError("; ".join(errors))


def _validate_metadata_by_status(
    *,
    reference_id: str,
    metadata_status: str,
    title: str | None,
    authors: tuple[str, ...],
    year: int | None,
    doi: str | None,
    venue_status: str | None,
    source_demonstrates: str,
) -> None:
    if metadata_status == "resolved":
        missing = []
        if title is None:
            missing.append("title")
        if not authors:
            missing.append("authors")
        if year is None:
            missing.append("year")
        if missing:
            raise ValueError(f"{reference_id} resolved metadata must include fields: {missing}")
        return

    unsupported = []
    if title is not None:
        unsupported.append("title")
    if authors:
        unsupported.append("authors")
    if year is not None:
        unsupported.append("year")
    if doi is not None:
        unsupported.append("doi")
    if venue_status is not None:
        unsupported.append("venue_status")
    if unsupported:
        raise ValueError(
            f"{reference_id} unresolved metadata must omit unsupported fields: {unsupported}"
        )
    if not source_demonstrates.startswith("No source claim has been verified"):
        raise ValueError(
            f"{reference_id} unresolved metadata source_demonstrates must state that no "
            "source claim has been verified"
        )


def _validate_exact_fields(value: Mapping[str, Any], required: set[str], context: str) -> None:
    received = set(value)
    missing = sorted(required - received)
    unknown = sorted(received - required)
    if not missing and not unknown:
        return
    details = []
    if missing:
        details.append(f"missing fields: {missing}")
    if unknown:
        details.append(f"unknown fields: {unknown}")
    raise ValueError(f"{context} are invalid; " + "; ".join(details))


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} field names must be strings")
    return value


def _require_list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    return value


def _require_string_tuple(value: Any, context: str, *, required: bool = False) -> tuple[str, ...]:
    values = tuple(
        _require_nonempty_string(item, f"{context} item") for item in _require_list(value, context)
    )
    if required and not values:
        raise ValueError(f"{context} must not be empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{context} must not contain duplicate values")
    return values


def _require_nonempty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{context} must not have leading or trailing whitespace")
    return value


def _require_optional_string(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_string(value, context)


def _require_optional_year(value: Any, context: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer year or null")
    if not 1900 <= value <= 9999:
        raise ValueError(f"{context} must be between 1900 and 9999; received {value!r}")
    return value


def _require_arxiv_id(value: Any, context: str) -> str:
    parsed = _require_nonempty_string(value, context)
    if _ARXIV_ID_PATTERN.fullmatch(parsed) is None:
        raise ValueError(f"{context} must use the canonical numeric arXiv ID format")
    return parsed


def _require_optional_doi(value: Any, context: str) -> str | None:
    parsed = _require_optional_string(value, context)
    if parsed is not None and _DOI_PATTERN.fullmatch(parsed) is None:
        raise ValueError(f"{context} must use DOI syntax beginning with '10.'")
    return parsed


def _validate_repo_relative_path(value: str, context: str) -> None:
    path = PurePosixPath(value)
    if (
        "\\" in value
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or not path.parts
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError(f"{context} must be a normalized repository-relative POSIX path")


def _require_choice(value: Any, choices: frozenset[str], context: str) -> str:
    parsed = _require_nonempty_string(value, context)
    if parsed not in choices:
        raise ValueError(f"{context} must be one of {sorted(choices)}; received {parsed!r}")
    return parsed


def _require_literal(value: Any, expected: Any, context: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{context} must be {expected!r}; received {value!r}")


def _duplicates(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


__all__ = [
    "ALLOWED_METADATA_STATUSES",
    "ALLOWED_PRIORITIES",
    "ALLOWED_STATUSES",
    "REFERENCE_ARXIV_IDS",
    "REFERENCE_IDS",
    "REGISTRY_VERSION",
    "RECOMMENDATION_IDS",
    "Recommendation",
    "ResearchReference",
    "load_recommendation_registry",
    "load_research_reference_registry",
]
