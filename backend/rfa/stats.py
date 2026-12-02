"""Aggregate performance statistics over stored battles. Everything here is descriptive (counts and rates)."""
from __future__ import annotations

from collections import defaultdict


def _rate(w: int, n: int) -> float | None:
    return round(w / n, 4) if n else None


def deck_key(deck: list[dict]) -> str:
    return ",".join(sorted(str(c["name"]) for c in deck))


def compute(battles: list[dict]) -> dict:
    n = len(battles)
    wins = sum(b["result"] == "win" for b in battles)
    by_deck: dict[str, dict] = defaultdict(lambda: {"battles": 0, "wins": 0, "deck": None})
    vs_card: dict[str, dict] = defaultdict(lambda: {"battles": 0, "wins": 0})
    by_mode: dict[str, dict] = defaultdict(lambda: {"battles": 0, "wins": 0})
    trophies = 0
    for b in battles:
        k = deck_key(b["deck"])
        d = by_deck[k]
        d["battles"] += 1; d["wins"] += b["result"] == "win"; d["deck"] = b["deck"]
        m = by_mode[b["game_mode"] or "?"]
        m["battles"] += 1; m["wins"] += b["result"] == "win"
        for c in b["opp_deck"]:
            v = vs_card[c["name"]]
            v["battles"] += 1; v["wins"] += b["result"] == "win"
        trophies += b["trophy_change"] or 0
    fin = lambda d: {**d, "win_rate": _rate(d["wins"], d["battles"])}
    return {
        "battles": n, "wins": wins, "losses": sum(b["result"] == "loss" for b in battles), "win_rate": _rate(wins, n), "trophy_change_total": trophies,
        "by_deck": sorted((fin(v) for v in by_deck.values()), key=lambda x: -x["battles"]),
        "by_mode": {k: fin(v) for k, v in by_mode.items()},
        "vs_opponent_card": sorted(({"card": k, **fin(v)} for k, v in vs_card.items() if v["battles"] >= 2), key=lambda x: (x["win_rate"] if x["win_rate"] is not None else 1, -x["battles"]))[:20],
        "note": "descriptive counts over the stored battle log (the official API keeps only the most recent ~25 battles per fetch)",
    }
