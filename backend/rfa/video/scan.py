"""Pass 1 over the video: calibration, deck discovery, per-frame hand identities and clock readings."""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..cards import base_key
from .cardmatch import Matcher
from .clock import ClockRead, read_clock
from .frames import frames
from .layout import CARD_W, Layout, detect_panel, fit_grid

PLAYERS = ("bottom", "top")
SLOTS: tuple = (0, 1, 2, 3, "next")
CONF = 0.62  # minimum match score to accept a hand card
MARGIN = 0.12  # minimum lead over the runner-up (different base card) in the all-card search


def _clock(f: np.ndarray, lay: Layout) -> ClockRead | None:
    x1, y1, x2, y2 = lay.clock_box()
    lx1, ly1, lx2, ly2 = lay.label_box()
    return read_clock(f[y1:y2, x1:x2], f[ly1:ly2, lx1:lx2])


def calibrate(path: Path, info: dict, progress: Callable[[str, float], None] | None = None) -> Layout:
    """Panel bounds from a few frames spread over the video, then grid refinement on the first battle frame."""
    dur = max(1.0, info["duration_s"])
    sample = []
    for t, f in frames(path, fps=max(0.2, 12 / dur)):
        sample.append((t, f))
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in sample]
    x0, pw = detect_panel(grays)
    lay = Layout(info["width"], info["height"], x0, pw)
    if (x0, pw) == (0.0, float(info["width"])):
        lay.notes.append("no letterbox detected: the game is assumed to fill the frame width")
    for (t, f), g in zip(sample, grays):
        if _clock(f, lay) is not None:
            fit_grid(lay, g)
            break
    else:
        lay.notes.append("battle clock never readable during calibration")
    return lay


@dataclass
class Scan:
    layout: Layout
    fps: float
    times: list[float] = field(default_factory=list)
    clocks: list[ClockRead | None] = field(default_factory=list)
    # hands[player][slot] -> list over frames of (key | None, score)
    hands: dict = field(default_factory=dict)
    decks: dict = field(default_factory=dict)  # player -> [8 keys]
    deck_votes: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def forms_of(base: str, keys) -> list[str]:
    return [k for k in keys if base_key(k) == base]


def discover_decks(path: Path, lay: Layout, m: Matcher, step_s: float = 1.5, progress=None, dur: float = 0.0) -> tuple[dict, dict]:
    """All-card search on sparse frames until both players show 8 different cards with steady votes."""
    votes = {p: collections.Counter() for p in PLAYERS}
    seen = 0

    def settled(p: str) -> bool:
        by = collections.Counter()
        for k, n in votes[p].items():
            by[base_key(k)] += n
        top = by.most_common(9)
        return len(top) >= 8 and top[7][1] >= 4 and (len(top) == 8 or top[8][1] * 3 <= top[7][1])

    for t, f in frames(path, fps=1 / step_s, width=lay.width, height=lay.height):
        if progress and dur:
            progress(f"finding decks ({t:.0f}/{dur:.0f}s)", 0.02 + 0.13 * t / dur)
        if _clock(f, lay) is None:
            continue
        seen += 1
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for p in PLAYERS:
            for s in SLOTS:
                x, y, size = lay.slot_box(p, s)
                r = m.rank_fast(g, x, y, size, top=4)
                if not r or r[0][0] < CONF:
                    continue
                other = next((sc for sc, k in r[1:] if base_key(k) != base_key(r[0][1])), 0.0)
                if r[0][0] - other >= MARGIN:
                    votes[p][r[0][1]] += 1
        if seen >= 12 and all(settled(p) for p in PLAYERS):
            break
    decks = {}
    for p in PLAYERS:
        by_base = collections.Counter()
        for k, n in votes[p].items():
            by_base[base_key(k)] += n
        decks[p] = [b for b, _ in by_base.most_common(8)]
    return decks, {p: dict(v) for p, v in votes.items()}


def _accept(r: list[tuple[float, str]]) -> str | None:
    """Within one player's 8-card deck the lead over the next different card matters more than the raw score
    (unaffordable cards are desaturated, selected ones raised and washed out)."""
    if not r:
        return None
    best, key = r[0]
    other = next((sc for sc, k in r[1:] if base_key(k) != base_key(key)), -1.0)
    if (best >= CONF and best - other >= 0.04) or (best >= 0.3 and best - other >= 0.08):
        return key
    return None


def track_hands(path: Path, lay: Layout, m: Matcher, decks: dict, fps: float, progress=None, dur: float = 0.0) -> Scan:
    sc = Scan(lay, fps, decks=decks)
    sc.hands = {p: {s: [] for s in SLOTS} for p in PLAYERS}
    cur = {(p, s): None for p in PLAYERS for s in SLOTS}
    cands = {p: [k for b in decks[p] for k in forms_of(b, m.keys)] for p in PLAYERS}  # every form (base / evolution / hero)
    for t, f in frames(path, fps=fps, width=lay.width, height=lay.height):
        if progress and dur:
            progress(f"reading hands and clock ({t:.0f}/{dur:.0f}s)", 0.15 + 0.6 * t / dur)
        ck = _clock(f, lay)
        sc.times.append(t)
        sc.clocks.append(ck)
        if ck is None:
            for p in PLAYERS:
                for s in SLOTS:
                    sc.hands[p][s].append((None, 0.0))
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for p in PLAYERS:
            for s in SLOTS:
                x, y, size = lay.slot_box(p, s)
                reg = m.region(g, x, y, size)
                k0 = cur[(p, s)]
                if k0 is not None:
                    v = m.score(reg, k0, size)
                    if v >= 0.75:
                        sc.hands[p][s].append((k0, v))
                        continue
                r = m.rank(reg, cands[p], size, top=4)
                key = _accept(r)
                if key:
                    cur[(p, s)] = key
                sc.hands[p][s].append((key, r[0][0] if r else 0.0))
    # deck forms: evolution / hero art seen in 3+ frames means the deck has that form (evo art shows only while charged)
    final = {}
    for p in PLAYERS:
        cnt = collections.Counter(k for s in SLOTS for k, _ in sc.hands[p][s] if k)
        final[p] = [next((k for k, n in cnt.most_common() if base_key(k) == b and k != b and n >= 3), b) for b in decks[p]]
    sc.decks = final
    return sc


def scan(path: Path, info: dict, fps: float = 10.0, progress: Callable[[str, float], None] | None = None) -> Scan:
    """Calibrate at full resolution; find decks and track hands on frames decoded at about a 540 px wide game panel."""
    prog = progress or (lambda *_: None)
    prog("calibrating layout", 0.01)
    lay = calibrate(path, info)
    f = min(1.0, 450.0 / lay.pw)
    small = lay.scaled(f) if f < 0.95 else lay
    m = Matcher(CARD_W * small.s)
    decks, votes = discover_decks(path, small, m, progress=prog, dur=info["duration_s"])
    sc = track_hands(path, small, m, decks, fps, progress=prog, dur=info["duration_s"])
    sc.layout = lay  # placement works on full-resolution frames
    sc.deck_votes = votes
    sc.notes += lay.notes
    return sc
