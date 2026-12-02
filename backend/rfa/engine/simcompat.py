"""RoyaleSim adapter.

RoyaleFish's converter was written against a RoyaleSim build that exposes `Battle.set_tower_troops` and
`Battle.set_king_levels`. The public PyPI wheels (0.1.55 .. 0.1.59, the only builds available without a Rust
toolchain) do not. This adapter keeps the converter's call sites working for the default Tower Princess
setup and raises `UnsupportedReplay` for anything it cannot represent, instead of silently simulating a
different game.
"""
from __future__ import annotations

import json
import os
from typing import Any

from ..config import RF_TABLE


class UnsupportedReplay(Exception):
    """The replay needs a simulator feature that is not available. Never silently approximated."""


_royalesim = None


def royalesim():
    global _royalesim
    if _royalesim is None:
        import royalesim as rs  # noqa: PLC0415

        _royalesim = rs
    return _royalesim


TABLE_OV = {"cards.CARD_TABLE": json.dumps(RF_TABLE), "placement.SPELL_AS_DEPLOY_NO_DEPLOY_CELLS": json.dumps("client16635_can_place_on_buildings")}


def conversion_overrides(extra: dict | None = None) -> dict:
    """Overrides used by the 12M models' converter (conversion/README.md: RF_TABLE is mandatory for 16.635)."""
    ov = {"cards.CARD_TABLE": json.dumps(RF_TABLE)}
    if extra:
        ov.update(extra)
    return ov


class Battle:
    """Thin wrapper over royalesim.Battle with the two missing setters."""

    def __init__(self, names: list[str], overrides: dict | None = None):
        rs = royalesim()
        self._b = rs.Battle(card_names=names, slot_of_k=[[0, 1, 2]] * 2, calibration_overrides=overrides or conversion_overrides())
        self.notes: list[str] = []

    def __getattr__(self, item: str) -> Any:
        return getattr(self._b, item)

    def set_tower_troops(self, a: str | None, b: str | None) -> None:
        if a is None and b is None:
            return
        raise UnsupportedReplay(
            f"tower troop {a or b!r} (Dagger Duchess / Cannoneer / Royal Chef) needs Battle.set_tower_troops, "
            "which the public RoyaleSim wheel (<=0.1.59) does not provide"
        )

    def set_king_levels(self, a: int | None, b: int | None) -> None:
        if a is not None or b is not None:
            self.notes.append("king tower level tags ignored (Battle.set_king_levels is not in the public wheel); princess tower level is used")


def sim_version() -> str:
    rs = royalesim()
    from importlib.metadata import version  # noqa: PLC0415

    return version("royalesim")


def prefer_vendored_path() -> None:
    """Make `native_runner` (FirstLight_CR) importable. Only its pure-Python replay adapter is used."""
    import sys  # noqa: PLC0415

    from ..config import native_runtime  # noqa: PLC0415

    p = str(native_runtime())
    if p not in sys.path:
        sys.path.append(p)  # AFTER site-packages, like the converter
    os.environ.setdefault("RF_TABLE", RF_TABLE)


# Building a Battle loads and validates the whole card catalogue (~0.15 s). Rollouts restore a snapshot into it right
# away (Battle.load replaces the entire state), so finished battles are reused instead of rebuilt.
_POOL: dict[tuple, list] = {}
_POOL_LOCK = __import__("threading").Lock()


def acquire(names: list[str]) -> Battle:
    key = tuple(names)
    with _POOL_LOCK:
        free = _POOL.get(key)
        if free:
            return free.pop()
    return Battle(names)


def release(b: Battle, names: list[str]) -> None:
    with _POOL_LOCK:
        free = _POOL.setdefault(tuple(names), [])
        if len(free) < 256:
            free.append(b)
