"""Bounded closed graphs for existing native RemovalRun evidence containers."""

# Standard library
from __future__ import annotations

from typing import Any

# Local
from evaluation.rmro.artifact_graph import Decoder, Encoder, canonical
from evaluation.rmro.experiments_records import RemovalRun

MAX_MEMBERS = 512
MAX_BYTES = 32 * 1024 * 1024


def _encode_removal(run: RemovalRun) -> dict[str, Any]:
    members = []
    root = Encoder(members.append).encode(run)
    packet = dict(root=root, members=members)
    _bounded(packet)
    return packet


def _bounded(packet: dict[str, Any]) -> None:
    if type(packet) is not dict or set(packet) != {"root", "members"}:
        raise ValueError("removal evidence requires its exact closed graph")
    members = packet["members"]
    if type(members) is not list or not 1 <= len(members) <= MAX_MEMBERS:
        raise ValueError("removal graph exceeds its member bound")
    size = len(canonical(packet["root"]))
    for member in members:
        size += len(canonical(member))
        if size > MAX_BYTES:
            raise ValueError("removal graph exceeds its total byte bound")


def _decode_removal(packet: dict[str, Any]) -> RemovalRun:
    _bounded(packet)
    members = {}
    for member in packet["members"]:
        if type(member) is not dict or any(
            type(member.get(name)) is not str for name in ("kind", "digest")
        ):
            raise ValueError("invalid removal graph member")
        key = member["kind"], member["digest"]
        if key in members:
            raise ValueError("duplicate removal graph member")
        members[key] = member
    restored = Decoder(members).decode(packet["root"])
    if type(restored) is not RemovalRun or _encode_removal(restored) != packet:
        raise ValueError("removal graph has foreign or unreachable evidence")
    return restored
