"""Pass 2: hand timelines -> card plays (who, which card, when), then placement from the arena (where).

Rules used (Clash Royale mechanics, nothing learned):
  * Every play replaces the played hand slot with the "next" card and shows a new "next" card, so each change of a
    player's "next" slot is exactly one play.
  * The played card goes to the back of the queue and becomes "next" again three plays later, which independently
    identifies the played card and is used to cross-check the hand-slot reading.
  * In a replay / spectator recording the unit appears at the moment the card leaves the hand, with a deploy-timer
    marker in the player's colour (blue = bottom, red = top). Placement = where new things appear in the arena
    in the following ~0.6 s of game time, restricted to cells the card may legally be played on.
Game time comes from the battle clock: the display drops to d at elapsed = 180 - d s (regular time) or
300 - d s (overtime), which gives exact anchors; between anchors time is interpolated (handles sped-up edits).
"""
from __future__ import annotations

import bisect
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..cards import base_key, can_deploy_anywhere, card_type
from .frames import frames
from .layout import Layout
from .scan import PLAYERS, Scan

MIN_RUN = 3  # frames a reading must persist to count


@dataclass
class Play:
    player: str  # 'bottom' | 'top'
    card: str | None
    video_t: float
    game_s: float
    confidence: float
    evidence: list[str] = field(default_factory=list)
    cell: tuple[int, int] | None = None  # (col from screen left, row from the bottom player's back line)
    placement_conf: float = 0.0
    placement_how: str = ""
    alt: str | None = None  # the hand-slot reading, when it disagreed with the cycle reading that was used
    hidden: bool = False  # inferred from the card cycle only; never seen leaving a hand slot


class TimeMap:
    def __init__(self, sc: Scan):
        self.anchors: list[tuple[float, float]] = []
        prev = None
        for t, ck in zip(sc.times, sc.clocks):
            if ck is None:
                continue
            e = float(ck.elapsed_s)
            if prev is not None and e > prev[1]:
                tm = (prev[0] + t) / 2
                if not self.anchors or tm > self.anchors[-1][0]:
                    self.anchors.append((tm, e))
            prev = (t, e)
        reads = [(t, ck) for t, ck in zip(sc.times, sc.clocks) if ck is not None]
        self.first_t = reads[0][0] if reads else None
        self.last_t = reads[-1][0] if reads else None
        self.first_game = float(reads[0][1].elapsed_s) if reads else 0.0
        self.last_game = float(reads[-1][1].elapsed_s) + 0.5 if reads else 0.0
        # a cut: game time advances far faster than any speed-up (edits run at most ~3x)
        self.jumps = [(a[0], a[1] - b[1]) for b, a in zip(self.anchors, self.anchors[1:]) if a[1] - b[1] > max(3.0, 4.0 * (a[0] - b[0]))]

    def game(self, t: float) -> float:
        a = self.anchors
        if len(a) < 2:
            return self.first_game + (t - (self.first_t or 0.0))
        i = bisect.bisect_left([x[0] for x in a], t)
        if i == 0:
            (t0, g0), (t1, g1) = a[0], a[1]
            return max(0.0, g0 - (t0 - t))  # before the first anchor assume real-time playback
        if i >= len(a):
            return a[-1][1] + (t - a[-1][0])
        (t0, g0), (t1, g1) = a[i - 1], a[i]
        return g0 + (g1 - g0) * (t - t0) / max(1e-6, t1 - t0)

    def video(self, g: float) -> float:
        a = self.anchors
        if len(a) < 2:
            return (self.first_t or 0.0) + g - self.first_game
        gs = [x[1] for x in a]
        i = bisect.bisect_left(gs, g)
        if i == 0:
            return a[0][0] - (a[0][1] - g)
        if i >= len(a):
            return a[-1][0] + (g - a[-1][1])
        (t0, g0), (t1, g1) = a[i - 1], a[i]
        return t0 + (t1 - t0) * (g - g0) / max(1e-6, g1 - g0)

    def speed(self, t: float) -> float:
        return max(0.25, (self.game(t + 0.5) - self.game(t - 0.5)))


def runs(seq: list[tuple[str | None, float]], times: list[float]) -> list[list]:
    """[(key, i_start, i_end)] of stable readings; short flickers and unreadable gaps are dropped."""
    out: list[list] = []
    for i, (k, _) in enumerate(seq):
        if out and out[-1][0] == k:
            out[-1][2] = i
        else:
            out.append([k, i, i])
    stable = [r for r in out if r[0] is not None and r[2] - r[1] + 1 >= MIN_RUN]
    merged: list[list] = []
    for r in stable:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    return merged


def _slot_leaves(slot_runs: dict, T: list[float]) -> list[dict]:
    """Every observed 'card A left slot s and card B took its place' (B is the then-"next" card)."""
    out = []
    for s, rr in slot_runs.items():
        for x, y in zip(rr, rr[1:]):
            if base_key(x[0]) != base_key(y[0]):
                out.append({"slot": s, "card": x[0], "repl": y[0], "t_last": T[x[2]], "t_new": T[y[1]]})
    return out


def decode_cycle(nxt: list[list], T: list[float], leaves: list[dict] | None = None) -> list[dict]:
    """Turn the stable 'next' readings into one entry per play, re-inserting plays whose 'next' card was never readable.

    V[k] = next card after play k; the card played at play j equals V[j + 3]. Two independent ways to spot plays hidden
    in an unreadable stretch of the "next" slot:
      * hand slots: every play puts the then-"next" card into the emptied slot, so k slot changes inside the gap are k
        plays, and the replacement cards after the first are the hidden "next" values;
      * the queue: any five consecutive V values are distinct, so a card showing up again too early means plays were missed.
    """
    leaves = leaves or []
    seq: list[dict] = []  # {"next": key, "t": change time, "lo", "hi", "hidden": bool}
    hist: list[str | None] = [base_key(nxt[0][0])] if nxt else []  # V values so far (None = not readable)
    for a, b in zip(nxt, nxt[1:]):
        if base_key(a[0]) == base_key(b[0]):
            continue
        lo, hi = T[a[2]], T[b[1]]
        # hidden "next" values seen entering the hand during the gap (ordered), excluding the bracketing readings
        inside = sorted((lv for lv in leaves if lo - 0.05 <= lv["t_new"] <= hi + 1.0 and lv["t_last"] >= lo - 0.6), key=lambda lv: lv["t_new"])
        hidden_vals: list[str] = []
        for lv in inside:
            k = base_key(lv["repl"])
            if k not in (base_key(a[0]), base_key(b[0])) and k not in hidden_vals:
                hidden_vals.append(k)
        recent = hist[-4:]
        by_repeat = 0
        if base_key(b[0]) in recent:
            d = len(recent) - max(i for i, v in enumerate(recent) if v == base_key(b[0]))  # b is back only d plays after its last showing
            by_repeat = max(0, 5 - d)
        missing = max(by_repeat, len(hidden_vals))
        vals = hidden_vals + [None] * (missing - len(hidden_vals))
        hist += [v for v in vals] + [base_key(b[0])]
        for h in range(missing):
            seq.append({"next": vals[h], "t": lo + (hi - lo) * (h + 1) / (missing + 2), "lo": lo, "hi": hi, "hidden": True})
        seq.append({"next": b[0], "t": hi if (hi - lo) <= 0.35 else (lo + hi) / 2 if not missing else lo + (hi - lo) * (missing + 1) / (missing + 2),
                    "lo": lo, "hi": hi, "hidden": False})
    return seq


def extract_plays(sc: Scan, tm: TimeMap) -> list[Play]:
    plays: list[Play] = []
    T = sc.times
    for p in PLAYERS:
        nxt = runs(sc.hands[p]["next"], T)
        slot_runs = {s: runs(sc.hands[p][s], T) for s in (0, 1, 2, 3)}
        leaves = _slot_leaves(slot_runs, T)
        seq = decode_cycle(nxt, T, leaves)
        used: set[int] = set()
        for j, e in enumerate(seq):
            ev = ["play inferred from the card cycle ('next' card not readable)"] if e["hidden"] else []
            # hand-slot evidence: a card left a slot during this change window, replaced by the previous "next"
            prev_next = seq[j - 1]["next"] if j > 0 else None
            best = None
            for i, lv in enumerate(leaves):
                if i in used or not (e["lo"] - 0.6 <= lv["t_last"] <= e["hi"] + 0.3 or abs(lv["t_new"] - e["t"]) <= 3.0):
                    continue
                if prev_next is not None and base_key(lv["repl"]) != base_key(prev_next):
                    continue
                if lv["t_last"] > e["hi"] + 0.3:
                    continue
                if best is None or abs(lv["t_last"] - e["t"]) < abs(leaves[best]["t_last"] - e["t"]):
                    best = i
            slot_card = None
            t_play = e["t"]
            if best is not None:
                used.add(best)
                lv = leaves[best]
                slot_card = lv["card"]
                t_play = min(e["hi"], lv["t_last"] + 1 / sc.fps)  # it left the hand right after its last sighting
                ev.append(f"slot {lv['slot']}: {lv['card']} -> {lv['repl']}")
            cyc = seq[j + 3]["next"] if j + 3 < len(seq) else None
            if cyc:
                ev.append(f"cycle: it is 'next' again three plays later ({cyc})")
            if slot_card and cyc:
                card, conf = (cyc, 1.0) if base_key(cyc) == base_key(slot_card) else (cyc, 0.5)
                if conf < 1:
                    ev.append("hand-slot reading disagrees with the cycle; cycle used")
            elif cyc:
                card, conf = cyc, 0.8
            elif slot_card:
                card, conf = slot_card, 0.8
            else:
                card, conf = None, 0.0
            if e["hidden"]:
                conf = min(conf, 0.6)
            alt = slot_card if slot_card and cyc and base_key(cyc) != base_key(slot_card) else None
            plays.append(Play(p, card, t_play, tm.game(t_play), conf, ev, alt=alt, hidden=bool(e["hidden"]) and slot_card is None))
    plays.sort(key=lambda q: q.video_t)
    return plays


# ---- card-cycle consistency -------------------------------------------------------------------------------------
# Clash Royale deals 4 cards from the 8-card deck; a played card goes to the back of a 4-card queue and the queue's
# front comes into the hand. The replay parser rejects a game whose play sequence no deal can produce, so a misread
# play must be fixed here. Same model as FirstLight_CR's royaleapi_replay._random_compatible_cycle.

def cycle_feasible(cards: list[str | None], deck: list[str], omitted: frozenset[str] = frozenset()) -> bool:
    """Can some opening hand + queue order produce this play sequence? omitted: cards never in the opening hand."""
    deck_b = list(dict.fromkeys(base_key(k) for k in deck))
    if len(deck_b) != 8:
        return True  # incomplete deck: nothing to check against
    seq = [base_key(c) for c in cards if c]
    if not seq:
        return True
    if any(c not in deck_b for c in seq):
        return False
    eligible = [c for c in deck_b if c not in omitted]
    if seq[0] not in eligible:
        return False
    for others in itertools.combinations([c for c in eligible if c != seq[0]], 3):
        opening = {seq[0], *others}
        for order in itertools.permutations([c for c in deck_b if c not in opening]):
            hand, queue = set(opening), list(order)
            for c in seq:
                if c not in hand:
                    break
                hand.remove(c)
                hand.add(queue.pop(0))
                queue.append(c)
            else:
                return True
    return False


def enforce_cycle(plays: list[Play], decks: dict, omitted: dict | None = None, max_cost: float = 5.0) -> tuple[list[Play], list[str]]:
    """Make each player's sequence fit the card cycle with the cheapest edits: use the hand-slot reading where the two
    readings disagreed (cost 1), or drop a play that was only inferred and never seen (cost 1.5). Returns (plays, notes)."""
    omitted = omitted or {}
    notes: list[str] = []
    out = list(plays)
    for p in PLAYERS:
        mine = [q for q in out if q.player == p]
        deck, om = decks.get(p, []), frozenset(omitted.get(p, ()))
        if cycle_feasible([q.card for q in mine], deck, om):
            continue
        # editable plays, least trustworthy first; 'alt' = use the hand-slot reading, 'drop' = only for inferred plays
        cost = {"alt": 1.0, "drop": 1.5}
        flex = sorted([i for i, q in enumerate(mine) if q.alt or q.hidden], key=lambda i: mine[i].confidence)[:12]
        opts = {i: [o for o, ok in (("alt", bool(mine[i].alt)), ("drop", mine[i].hidden)) if ok] for i in flex}
        edits = []
        for k in range(1, len(flex) + 1):
            for idx in itertools.combinations(flex, k):
                for choice in itertools.product(*(opts[i] for i in idx)):
                    c = sum(cost[o] for o in choice)
                    if c <= max_cost:
                        edits.append((c, dict(zip(idx, choice))))
        edits.sort(key=lambda e: e[0])
        fix = None
        for _, edit in edits:
            cards = [None if edit.get(i) == "drop" else (q.alt if edit.get(i) == "alt" else q.card) for i, q in enumerate(mine)]
            if cycle_feasible(cards, deck, om):
                fix = edit
                break
        if fix is None:
            notes.append(f"the {p} player's card sequence does not fit the card cycle and could not be repaired")
            continue
        drop = set()
        for i, how in fix.items():
            q = mine[i]
            if how == "alt":
                form = next((k for k in deck if base_key(k) == base_key(q.alt)), q.alt)  # keep the deck's evo / hero form
                q.evidence.append(f"card-cycle check: {q.card} was impossible here, so the hand-slot reading ({form}) is used")
                q.card, q.alt, q.confidence = form, None, min(q.confidence, 0.5)
            else:
                drop.add(id(q))
        if drop:
            out = [q for q in out if id(q) not in drop]
        notes.append(f"{len(fix)} {p}-player play{'s' if len(fix) != 1 else ''} corrected so the sequence fits the card cycle")
    return out, notes


# ---- hero / champion abilities -----------------------------------------------------------------------------------
# A replay doesn't show the ability button, but an ability costs elixir: a drop in a player's elixir bar that no card
# play and no hand change explains is an ability press. It is credited to the player's ability cards already on the
# field (played earlier); the simulator then fires whichever of them is ready.

@dataclass
class Ability:
    player: str
    video_t: float
    game_s: float
    cards: list[str]  # candidate source cards (deck keys)
    drop: float  # elixir spent, as read from the bar


def elixir_drops(times: list[float], elixir: list[float | None], min_drop: float = 0.7, win: float = 0.6) -> list[tuple[float, float]]:
    """[(video time, size)] of sudden elixir decreases; single-frame glitches (text over the bar) are ignored."""
    T = np.array(times, float)
    E = np.array([np.nan if e is None else e for e in elixir], float)
    # median of 5 removes one- and two-frame glitches without moving a real step
    med = np.array([np.nanmedian(E[max(0, i - 2):i + 3]) if np.isfinite(E[max(0, i - 2):i + 3]).any() else np.nan for i in range(len(E))])
    drop = np.full(len(E), np.nan)
    for i in range(len(E)):
        bef = med[(T >= T[i] - win) & (T < T[i])]
        aft = med[(T > T[i]) & (T <= T[i] + win)]
        bef, aft = bef[np.isfinite(bef)], aft[np.isfinite(aft)]
        if len(bef) >= 2 and len(aft) >= 2:
            drop[i] = float(np.max(bef) - np.min(aft))
    out: list[tuple[float, float]] = []
    i = 0
    while i < len(E):
        if np.isfinite(drop[i]) and drop[i] >= min_drop:
            j = i
            while j + 1 < len(E) and np.isfinite(drop[j + 1]) and drop[j + 1] >= min_drop:
                j += 1
            seg = drop[i:j + 1]
            top = float(np.nanmax(seg))
            near = [i + n for n, v in enumerate(seg) if np.isfinite(v) and v >= top - 0.05]
            # the score is flat for +-win around a clean step: its middle is the step
            out.append((float((T[near[0]] + T[near[-1]]) / 2), round(top, 2)))
            i = j + 1
        else:
            i += 1
    return out


def _hand_changes(sc: Scan, player: str) -> list[float]:
    out = []
    for s in (0, 1, 2, 3):
        rr = runs(sc.hands[player][s], sc.times)
        out += [sc.times[y[1]] for x, y in zip(rr, rr[1:]) if base_key(x[0]) != base_key(y[0])]
    return sorted(out)


def detect_abilities(sc: Scan, tm: TimeMap, plays: list[Play], ability_cards: dict, max_cost: float = 3.6) -> list[Ability]:
    """ability_cards: player -> deck keys with a player-triggered ability (champions and heroes)."""
    out: list[Ability] = []
    elixir = getattr(sc, "elixir", None) or {}
    clocks = getattr(sc, "clocks", None) or []
    ok = [t for t, c in zip(sc.times, clocks) if c is not None]
    lo, hi = (ok[0] + 1.0, ok[-1] - 1.0) if ok else (-1e9, 1e9)  # the bars empty / animate as the battle starts and ends
    for p in PLAYERS:
        cards = ability_cards.get(p) or []
        if not cards or not elixir.get(p):
            continue
        mine = [q for q in plays if q.player == p]
        changes = _hand_changes(sc, p)
        for t, size in elixir_drops(sc.times, elixir[p]):
            if size > max_cost or not lo <= t <= hi:
                continue
            if any(abs(q.video_t - t) <= 1.0 for q in mine):
                continue
            i = bisect.bisect_left(changes, t - 1.0)
            if i < len(changes) and changes[i] <= t + 1.2:  # a card left the hand: a play the reader missed, not an ability
                continue
            on_field = [k for k in cards if any(q.card and base_key(q.card) == base_key(k) and q.video_t < t for q in mine)]
            if on_field:
                out.append(Ability(p, t, tm.game(t), on_field, size))
    return out


# ---- placement -------------------------------------------------------------------------------------------------

def _team_masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = (h >= 95) & (h <= 125) & (s > 130) & (v > 140)
    red = ((h <= 6) | (h >= 172)) & (s > 140) & (v > 150)
    return blue.astype(np.float32), red.astype(np.float32)


def legal_mask(lay: Layout, shape: tuple[int, int], player: str, card: str | None, ox: int, oy: int, scale: float) -> np.ndarray:
    """Pixel mask (in the downscaled arena crop) of cells where this player may deploy this card."""
    m = np.zeros(shape, np.float32)
    anywhere = card is not None and can_deploy_anywhere(card)
    for ty in range(32):
        if not anywhere:
            if player == "bottom" and ty > 14:
                continue
            if player == "top" and ty < 17:
                continue
        x1, y1 = lay.to_px(0, ty + 1)
        x2, y2 = lay.to_px(18, ty)
        m[max(0, int((y1 - oy) * scale)):max(0, int((y2 - oy) * scale)), max(0, int((x1 - ox) * scale)):max(0, int((x2 - ox) * scale))] = 1.0
    return m


def locate(path: Path, lay: Layout, tm: TimeMap, play: Play) -> None:
    """Find where the play landed: new appearance in the arena right after the card left the hand."""
    sp = tm.speed(play.video_t)
    t0 = play.video_t - 0.1  # just before the card left the hand (video seconds)
    win = 0.7 / sp  # ~0.7 s of game time
    ax1, ay1, ax2, ay2 = lay.arena_box()
    ax1, ay1 = max(0, ax1), max(0, ay1)
    scale = 0.5
    fs = [(t, f) for t, f in frames(path, fps=20, start=max(0.0, t0 - 0.1), duration=win + 0.25)]
    if len(fs) < 4:
        return
    crop = lambda f: cv2.resize(f[ay1:ay2, ax1:ax2], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    before = crop(fs[0][1])
    bg = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_blue, b_red = _team_masks(before)
    acc = np.zeros_like(bg)
    col = np.zeros_like(bg)
    for t, f in fs[2:]:
        c = crop(f)
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc += np.abs(g - bg)
        bl, rd = _team_masks(c)
        col += np.clip((bl - b_blue) if play.player == "bottom" else (rd - b_red), 0, 1)
    n = max(1, len(fs) - 2)
    acc /= n
    col /= n
    k = max(3, int(lay.tile_w * scale * 1.2) | 1)
    score = cv2.GaussianBlur(acc, (k, k), 0) / 40.0 + 2.0 * cv2.GaussianBlur(col, (k, k), 0)
    spell = play.card is not None and card_type(play.card) == "spell"
    if spell:
        score = cv2.GaussianBlur(acc, (k, k), 0) / 40.0
    # discount appearances explained by the other player's simultaneous play
    score *= legal_mask(lay, score.shape, play.player, play.card, ax1, ay1, scale)
    _, mx, _, loc = cv2.minMaxLoc(score)
    if mx <= 0:
        return
    px, py = ax1 + loc[0] / scale, ay1 + loc[1] / scale
    if not spell:
        py += 0.4 * lay.tile_h  # sprites and the timer are drawn slightly above the unit's ground point
    tx, ty = lay.to_tile(px, py)
    col_i, row_i = int(np.clip(tx, 0, 17)), int(np.clip(ty, 0, 31))
    if not (play.card and can_deploy_anywhere(play.card)):
        row_i = min(row_i, 14) if play.player == "bottom" else max(row_i, 17)
    peak = float(mx)
    flat = float(np.percentile(score[score > 0], 90)) if np.any(score > 0) else 0.0
    play.cell = (col_i, row_i)
    play.placement_conf = round(min(1.0, (peak - flat) / max(1e-6, peak)), 2)
    play.placement_how = "spell effect" if spell else "new unit + deploy marker"
