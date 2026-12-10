"""Flowing shapes: lofts, sweeps, freeform bodies and curved profiles."""

from __future__ import annotations

SOLIDS: dict[str, set] = {}
EDITS: dict[str, set] = {}
PROFILES: dict[str, set] = {}


def make(op: str, s: dict):
    raise NotImplementedError(op)


def edit(op: str, s: dict, body, warnings: list[str], label: str):
    raise NotImplementedError(op)


def outline(p: dict, kind: str, plane: str, offset: float):
    raise NotImplementedError(kind)
