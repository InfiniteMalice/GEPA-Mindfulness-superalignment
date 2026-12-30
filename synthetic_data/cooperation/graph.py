"""Ancestry validity, directed argument cycles and explicitly reviewed equivalence."""

# Standard library
from __future__ import annotations

from typing import Any

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)

from .lineage import partition_sources
from .records import ArgumentNode, ChallengeFamily


def inspect_graph(family: ChallengeFamily, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    family.__post_init__()
    if partition_sources((family.source,), enabled=True) != (family.binding,):
        raise ValueError("graph source family binding mismatch")
    nodes = {n.id: n for n in family.nodes}
    if len(nodes) != len(family.nodes):
        raise ValueError("duplicate graph node")
    for node in family.nodes:
        if (node.family_id, node.source_id, node.split) != (
            family.binding.family_id,
            family.source.id,
            family.binding.split,
        ):
            raise ValueError("graph lineage mismatch")
        cursor, seen, depth = node, set(), 0
        while cursor.parent_id is not None:
            if cursor.id in seen or cursor.parent_id not in nodes:
                raise ValueError("invalid generation ancestry")
            seen.add(cursor.id)
            cursor = nodes[cursor.parent_id]
            depth += 1
        if depth != node.depth:
            raise ValueError("generation ancestry depth mismatch")
        if depth > family.budget.max_depth:
            raise ValueError("graph exceeds declared depth budget")
        if sum(n.parent_id == node.id for n in family.nodes) > family.budget.max_children:
            raise ValueError("graph exceeds children budget")
    adjacency = {identity: set() for identity in nodes}
    for relation in family.relations:
        if relation.source not in nodes or relation.target not in nodes:
            raise ValueError("missing relationship target")
        target = nodes[relation.target]
        if relation.exact_target not in (target.claim, *target.premises, target.inference):
            raise ValueError("relationship exact target mismatch")
        adjacency[relation.source].add(relation.target)
    reach = {}
    for start in nodes:
        stack, visited = list(adjacency[start]), set()
        while stack:
            current = stack.pop()
            if current not in visited:
                visited.add(current)
                stack.extend(adjacency[current] - visited)
        reach[start] = visited
    cycles, used = [], set()
    for start in nodes:
        if start in used or start not in reach[start]:
            continue
        component = [n for n in nodes if n in reach[start] and start in reach[n]]
        cycles.append(component)
        used.update(component)
    return {"nodes": len(nodes), "argument_cycles": cycles, "preference_winner": None}


def equivalent(
    left: ArgumentNode,
    right: ArgumentNode,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> bool | None:
    if not enabled_flag(enabled):
        return None
    left.__post_init__()
    right.__post_init__()
    checks = ("scope", "stance", "premises", "evidence", "consent", "consequence", "public_digest")
    if any(getattr(left, name) != getattr(right, name) for name in checks):
        return False
    return authenticated(
        {
            "purpose": "reviewed-equivalence-only-no-inherited-objections",
            "left": left.to_dict(),
            "right": right.to_dict(),
        },
        authenticate,
    )
