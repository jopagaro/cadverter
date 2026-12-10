"""Threads, gears and springs: the steps and solids that wind around an axis."""

from __future__ import annotations

SOLIDS: dict[str, set] = {}
EDITS: dict[str, set] = {}


def make(op: str, s: dict):
    raise NotImplementedError(op)


def edit(op: str, s: dict, body, warnings: list[str], label: str):
    raise NotImplementedError(op)
