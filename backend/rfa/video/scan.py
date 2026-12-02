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
from .frames import frame_at, frames, frames_at
from .layout import CARD_W, Layout, detect_panel, fit_grid

PLAYERS = ("bottom", "top")
SLOTS: tuple = (0, 1, 2, 3, "next")
CONF = 0.62  # minimum match score to accept a hand card
MARGIN = 0.12  # minimum lead over the runner-up (different base card) in the all-card search


def _bar_filled(row: np.ndarray) -> np.ndarray:
    bl, g, r = row[:, 0].astype(np.int16), row[:, 1].astype(np.int16), row[:, 2].astype(np.int16)
    magenta = (r > 90) & (r - g > 45) & (bl * 10 > r * 6)  # the red-brown top HUD background has far less blue
    lavender = (r > 70) & (r < 140) & (bl > 125) & (bl - g > 40) & (np.abs(r - g) < 25)  # bottom bar's part-filled segment
    return magenta | lavender


def fit_elixir_rows(lay: Layout, imgs: list[np.ndarray]) -> None:
    """The bars sit at a fixed distance from the hands, but devices differ: pick the row band that is filled across
    the low-elixir end of the bar most often (any elixir >= 2.5 fills it) and centre on it."""
    dys = []
    for p in ("top", "bottom"):
        y0, x0, x1 = lay.elixir_row(p)
        a, b = int(x0) + 2, int(x0 + 0.25 * (x1 - x0))
        cand = range(-70, 71)
        score = []
        for dy in cand:
            y = int(round(y0 + dy * lay.s))
            if not 0 <= y < lay.height:
                score.append(0.0)
                continue
            score.append(float(np.mean([_bar_filled(f[y, a:b]).mean() for f in imgs])) if imgs else 0.0)
        sc = np.array(score)
        if sc.max() < 0.3:
            dys.append(0.0)
            continue
        # the contiguous run of rows around the best one that score (nearly) as well: the bar itself
        k = int(np.argmax(sc))
        lo = hi = k
        while lo > 0 and sc[lo - 1] >= sc[k] - 0.03:
            lo -= 1
        while hi < len(sc) - 1 and sc[hi + 1] >= sc[k] - 0.03:
            hi += 1
        dys.append(float(cand[(lo + hi) // 2]))
    lay.elixir_dy = (lay.elixir_dy[0] + dys[0], lay.elixir_dy[1] + dys[1])


def read_elixir(f: np.ndarray, lay: Layout, player: str) -> float | None:
    """Elixir 0-10 from how far the bar is filled. Filled segments are magenta; the bottom player's part-filled segment
    is lavender, the top player's a dim magenta. None if the bar isn't there (menus, transitions)."""
    y, x0, x1 = lay.elixir_row(player)
    if not 0 <= y < f.shape[0]:
        return None
    a, b = int(round(x0)), int(round(x1))
    row = f[y, max(0, a + 2):min(f.shape[1], b)].astype(np.int16)
    if row.shape[0] < 50:
        return None
    r = row[:, 2]
    filled = _bar_filled(row)
    gap = max(3, int(round(6 * lay.s)))  # a run of this many unfilled pixels ends the fill
    run, end = 0, len(filled)
    for i, v in enumerate(filled):
        run = 0 if v else run + 1
        if run >= gap:
            end = i - gap + 1
            break
    if end < gap and not filled[:gap].any():
        # an empty bar is legal (0 elixir), but make sure this is the bar: its dark track spans the whole width
        return 0.0 if (r < 120).mean() > 0.9 else None
    return round(10.0 * (max(0, a + 2) + end - x0) / (x1 - x0), 2)


def _clock(f: np.ndarray, lay: Layout, dy: float = 0.0) -> ClockRead | None:
    x1, y1, x2, y2 = lay.clock_box(dy)
    lx1, ly1, lx2, ly2 = lay.label_box(dy)
    return read_clock(f[y1:y2, x1:x2], f[ly1:ly2, lx1:lx2])


@dataclass
class Hud:
    kind: str  # 'replay' (both hands shown), 'live' (only your hand) or 'unknown' (no battle clock found)
    top_dy: float = 0.0
    bottom_dy: float = 0.0
    x0: float = 0.0
    pw: float = 0.0


def _sample(path: Path, info: dict, n: int) -> list[np.ndarray]:
    """n frames spread over the video, one fast seek each (in parallel) instead of decoding the whole video."""
    dur = max(1.0, info["duration_s"])
    times = [dur * (0.1 + 0.8 * i / max(1, n - 1)) for i in range(n)]
    return [f for f in frames_at(path, times) if f is not None]


def _hand_score(grays: list[np.ndarray], lay: Layout, m: Matcher, player: str) -> float:
    """Median best card-art match over the 4 hand slots: high when cards are where the layout expects them."""
    vals = []
    for g in grays:
        for s in range(4):
            x, y, size = lay.slot_box(player, s)
            if y < 0 or y + CARD_W * 1.25 * lay.s > g.shape[0]:
                vals.append(0.0)
                continue
            r = m.rank_fast(g, x, y, size, top=1)
            vals.append(r[0][0] if r else 0.0)
    return float(np.median(vals)) if vals else 0.0


def calibrate_hud(path: Path, info: dict, n: int = 10) -> Hud:
    """Find where the game and its HUD are in this video. The panel edges come from letterbox detection, checked against
    "the game fills the frame" (dark arena borders can fool the detector). The HUD moves with the device's safe areas and
    between replay and live views: slide the clock box until the clock reads, put the opponent's hand with it, re-fit the
    bottom hand if needed, and call it a live battle when no cards sit in the top hand."""
    sample = _sample(path, info, n)
    if not sample:
        return Hud("unknown")
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in sample]
    W = float(info["width"])
    panels = [detect_panel(grays)]
    if panels[0] != (0.0, W):
        panels.append((0.0, W))
    results = []
    for x0, pw in panels:
        lay = Layout(info["width"], info["height"], x0, pw)
        hits = {dy: sum(_clock(f, lay, dy) is not None for f in sample) for dy in range(-240, 181, 4)}
        best = max(hits.values())
        if best < 2:
            results.append((-1.0, best, Hud("unknown", x0=x0, pw=pw)))
            continue
        plateau = [dy for dy, v in hits.items() if v == best]
        lay.top_dy = float(plateau[len(plateau) // 2])  # middle of the best run: robust to a few px either way
        f = min(1.0, 450.0 / lay.pw)
        small = lay.scaled(f) if f < 0.95 else lay
        sg = [cv2.resize(g, (small.width, small.height), interpolation=cv2.INTER_AREA) if f < 0.95 else g for g in grays[:3]]
        m = Matcher(CARD_W * small.s)
        bottom = _hand_score(sg, small, m, "bottom")
        if bottom < 0.6:  # home-indicator inset etc.: slide the bottom hand too
            for dy in range(-80, 81, 8):
                small.bottom_dy = float(dy)
                sc = _hand_score(sg, small, m, "bottom")
                if sc > bottom:
                    bottom, lay.bottom_dy = sc, float(dy)
            small.bottom_dy = lay.bottom_dy
        top = _hand_score(sg, small, m, "top")
        kind = "replay" if top >= 0.55 or top >= 0.8 * bottom else "live"
        results.append((bottom, best, Hud(kind, lay.top_dy, lay.bottom_dy, x0, pw)))
    return max(results, key=lambda r: (r[0], r[1]))[2]


def calibrate(path: Path, info: dict, progress: Callable[[str, float], None] | None = None, hud: Hud | None = None) -> Layout:
    """Panel bounds from a few frames spread over the video, then grid refinement on the first battle frame."""
    dur = max(1.0, info["duration_s"])
    times = [dur * (0.05 + 0.9 * i / 11) for i in range(12)]
    sample = [(t, f) for t, f in zip(times, frames_at(path, times)) if f is not None]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in sample]
    x0, pw = (hud.x0, hud.pw) if hud is not None and hud.pw else detect_panel(grays)
    lay = Layout(info["width"], info["height"], x0, pw)
    if hud is not None:
        lay.top_dy, lay.bottom_dy = hud.top_dy, hud.bottom_dy
        if hud.top_dy or hud.bottom_dy:
            lay.notes.append(f"HUD offset for this device: top {hud.top_dy:+.0f}, bottom {hud.bottom_dy:+.0f} px (reference scale)")
    if (x0, pw) == (0.0, float(info["width"])):
        lay.notes.append("no letterbox detected: the game is assumed to fill the frame width")
    fit_elixir_rows(lay, [f for (_, f) in sample if _clock(f, lay) is not None])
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
    elixir: dict = field(default_factory=dict)  # player -> list over frames of elixir 0-10 | None
    deck_votes: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def forms_of(base: str, keys) -> list[str]:
    return [k for k in keys if base_key(k) == base]


_MATCHERS: dict[float, Matcher] = {}


def _matcher(card_px: float) -> Matcher:
    """One Matcher per process (templates are cached inside it)."""
    m = _MATCHERS.get(round(card_px, 3))
    if m is None:
        m = _MATCHERS[round(card_px, 3)] = Matcher(card_px)
    return m


def _vote_frame(job) -> dict | None:
    """Worker: seek one frame and vote for the card in every hand slot (all-card search). None if not a battle frame."""
    path, lay, t = job
    f = frame_at(path, t, lay.width, lay.height)
    if f is None or _clock(f, lay) is None:
        return None
    m = _matcher(CARD_W * lay.s)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    out = {p: [] for p in PLAYERS}
    for p in PLAYERS:
        for s in SLOTS:
            x, y, size = lay.slot_box(p, s)
            r = m.rank_fast(g, x, y, size, top=4)
            if not r or r[0][0] < CONF:
                continue
            other = next((sc for sc, k in r[1:] if base_key(k) != base_key(r[0][1])), 0.0)
            if r[0][0] - other >= MARGIN:
                out[p].append(r[0][1])
    return out


def _settled(votes: collections.Counter) -> bool:
    by = collections.Counter()
    for k, n in votes.items():
        by[base_key(k)] += n
    top = by.most_common(9)
    return len(top) >= 8 and top[7][1] >= 4 and (len(top) == 8 or top[8][1] * 3 <= top[7][1])


def discover_decks(path: Path, lay: Layout, pool, dur: float, progress=None, per_round: int = 24, rounds: int = 4) -> tuple[dict, dict]:
    """All-card search on frames spread over the whole video (parallel seeks), more rounds until both players show 8
    different cards with steady votes."""
    votes = {p: collections.Counter() for p in PLAYERS}
    n_total = per_round * rounds
    order = []  # interleaved so every round covers the whole video
    for r in range(rounds):
        order += [dur * (0.03 + 0.94 * (i * rounds + r + 0.5) / n_total) for i in range(per_round)]
    seen = 0
    for r in range(rounds):
        if progress:
            progress("finding decks", 0.02 + 0.1 * r / rounds)
        for res in pool.map(_vote_frame, [(path, lay, t) for t in order[r * per_round:(r + 1) * per_round]]):
            if res is None:
                continue
            seen += 1
            for p in PLAYERS:
                votes[p].update(res[p])
        if seen >= 12 and all(_settled(votes[p]) for p in PLAYERS):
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


MAX_CLOCK_GAP_S = 4.0  # a longer stretch without a readable clock is a menu, intro or cut, not the battle


def _blank_outside_battle(sc: "Scan", max_gap_s: float) -> None:
    """Drop hand readings before the first / after the last readable clock and in long clock-less stretches."""
    ok = [i for i, c in enumerate(sc.clocks) if c is not None]
    keep = [False] * len(sc.clocks)
    for i in ok:
        keep[i] = True
    for i, j in zip(ok, ok[1:]):
        if j - i > 1 and sc.times[j] - sc.times[i] <= max_gap_s:
            for k in range(i + 1, j):
                keep[k] = True
    for p in sc.hands:
        for s in sc.hands[p]:
            sc.hands[p][s] = [r if keep[i] else (None, 0.0) for i, r in enumerate(sc.hands[p][s])]
    for p in getattr(sc, "elixir", None) or {}:
        sc.elixir[p] = [e if keep[i] else None for i, e in enumerate(sc.elixir[p])]


def _track_chunk(job) -> dict:
    """Worker: read clock, elixir and the four hand slots + "next" of both players on n frames from `start`."""
    path, lay, cands, fps, start, n = job
    m = _matcher(CARD_W * lay.s)
    out = {"times": [], "clocks": [], "hands": {p: {s: [] for s in SLOTS} for p in PLAYERS}, "elixir": {p: [] for p in PLAYERS}}
    cur = {(p, s): None for p in PLAYERS for s in SLOTS}
    for i, (t, f) in enumerate(frames(path, fps=fps, start=start, duration=(n + 0.5) / fps, width=lay.width, height=lay.height)):
        if i >= n:
            break
        out["times"].append(round(start + i / fps, 4))
        out["clocks"].append(_clock(f, lay))
        # hands are read even when this frame's clock isn't: a play during a misread second would otherwise be lost
        for p in PLAYERS:
            out["elixir"][p].append(read_elixir(f, lay, p))
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for p in PLAYERS:
            for s in SLOTS:
                x, y, size = lay.slot_box(p, s)
                reg = m.region(g, x, y, size)
                k0 = cur[(p, s)]
                if k0 is not None:
                    v = m.score(reg, k0, size)
                    if v >= 0.75:
                        out["hands"][p][s].append((k0, v))
                        continue
                r = m.rank(reg, cands[p], size, top=4)
                key = _accept(r)
                if key:
                    cur[(p, s)] = key
                out["hands"][p][s].append((key, r[0][0] if r else 0.0))
    return out


def track_hands(path: Path, lay: Layout, decks: dict, fps: float, pool, dur: float, progress=None, chunk_s: float = 12.0) -> Scan:
    """Every frame at `fps`, in parallel time chunks (each worker decodes only its own stretch of the video)."""
    sc = Scan(lay, fps, decks=decks)
    sc.hands = {p: {s: [] for s in SLOTS} for p in PLAYERS}
    sc.elixir = {p: [] for p in PLAYERS}
    keys = _matcher(CARD_W * lay.s).keys
    cands = {p: [k for b in decks[p] for k in forms_of(b, keys)] for p in PLAYERS}  # every form (base / evolution / hero)
    per = max(1, int(round(chunk_s * fps)))
    total = int(dur * fps)
    jobs = [(path, lay, cands, fps, i / fps, min(per, total - i)) for i in range(0, total, per)]
    for done, part in enumerate(pool.map(_track_chunk, jobs)):
        if progress:
            progress(f"reading hands and clock ({min(dur, (done + 1) * chunk_s):.0f}/{dur:.0f}s)", 0.15 + 0.6 * (done + 1) / len(jobs))
        sc.times += part["times"]
        sc.clocks += part["clocks"]
        for p in PLAYERS:
            sc.elixir[p] += part["elixir"][p]
            for s in SLOTS:
                sc.hands[p][s] += part["hands"][p][s]
    _blank_outside_battle(sc, max_gap_s=MAX_CLOCK_GAP_S)
    # deck forms: evolution / hero art seen in 3+ frames means the deck has that form (evo art shows only while charged)
    final = {}
    for p in PLAYERS:
        cnt = collections.Counter(k for s in SLOTS for k, _ in sc.hands[p][s] if k)
        final[p] = [next((k for k, n in cnt.most_common() if base_key(k) == b and k != b and n >= 3), b) for b in decks[p]]
    sc.decks = final
    return sc


def workers() -> int:
    import os  # noqa: PLC0415

    return max(2, min(6, (os.cpu_count() or 4) - 2))


def process_pool():
    """Workers for the heavy passes. Threads are enough: decoding runs in ffmpeg subprocesses and OpenCV's matching
    releases the GIL, and threads avoid re-importing the app in child processes."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    return ThreadPoolExecutor(workers())


def scan(path: Path, info: dict, fps: float = 10.0, progress: Callable[[str, float], None] | None = None, hud: Hud | None = None) -> Scan:
    """Calibrate at full resolution; find decks and track hands on frames decoded at about a 540 px wide game panel."""
    prog = progress or (lambda *_: None)
    prog("calibrating layout", 0.01)
    lay = calibrate(path, info, hud=hud)
    f = min(1.0, 450.0 / lay.pw)
    small = lay.scaled(f) if f < 0.95 else lay
    with process_pool() as pool:
        decks, votes = discover_decks(path, small, pool, info["duration_s"], progress=prog)
        sc = track_hands(path, small, decks, fps, pool, info["duration_s"], progress=prog)
    sc.layout = lay  # placement works on full-resolution frames
    sc.deck_votes = votes
    sc.notes += lay.notes
    return sc
