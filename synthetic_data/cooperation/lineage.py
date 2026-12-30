"""Group the entire supplied ancestor closure before generation or fitting."""

# Standard library
from __future__ import annotations

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import RESTRICTIONS, FamilyBinding, Source


def partition_sources(
    sources: tuple[Source, ...], *, enabled: bool = False
) -> tuple[FamilyBinding, ...] | None:
    if not enabled_flag(enabled):
        return None
    if type(sources) is not tuple or not 1 <= len(sources) <= 256:
        raise ValueError("source roster requires 1..256 sources")
    for source in sources:
        source.__post_init__()
    by_id = {s.id: s for s in sources}
    if len(by_id) != len(sources):
        raise ValueError("duplicate source identity")
    visited, active = set(), set()

    def visit(identity: str) -> None:
        if identity in active:
            raise ValueError("source ancestry cycle")
        if identity in visited:
            return
        if identity not in by_id:
            raise ValueError("missing parent in source closure")
        active.add(identity)
        for parent in by_id[identity].parents:
            visit(parent)
        active.remove(identity)
        visited.add(identity)

    for identity in by_id:
        visit(identity)
    connected = {s.id: set(s.parents) for s in sources}
    for source in sources:
        for parent in source.parents:
            connected[parent].add(source.id)
    by_digest: dict[str, list[str]] = {}
    for source in sources:
        by_digest.setdefault(source.content_digest, []).append(source.id)
    for group in by_digest.values():
        for identity in group:
            connected[identity].update(set(group) - {identity})
    remaining = set(by_id)
    result = []
    while remaining:
        stack, group = [min(remaining)], set()
        while stack:
            identity = stack.pop()
            if identity not in group:
                group.add(identity)
                stack.extend(connected[identity] - group)
        remaining -= group
        splits = {by_id[identity].split for identity in group}
        if len(splits) != 1:
            raise ValueError("cross-split shared source ancestry")
        restriction = max((by_id[i].restriction for i in group), key=RESTRICTIONS.index)
        split = splits.pop()
        floor = {
            "training": "TRAIN",
            "development": "DEVELOPMENT",
            "comparison": "DEVELOPMENT",
            "confirmation": "HIDDEN_EVAL",
            "regression": "REGRESSION",
        }[split]
        restriction = max((restriction, floor), key=RESTRICTIONS.index)
        roots = sorted(i for i in group if not by_id[i].parents)
        result.append(
            FamilyBinding(
                family_id=roots[0],
                members=tuple(sorted(group)),
                split=split,
                restriction=restriction,
            )
        )
    return tuple(sorted(result, key=lambda f: f.family_id))
