"""Model B input encoding, taken from RoyaleFish's `conversion/prepare_dataset.py::encode` and
`training/league.py::encode` (Apache-2.0), reorganised so one snapshot dict becomes the tensors of `NetB.forward`.

Everything is from team 0's (bottom) point of view. Callers mirror the arena first when team 1 is analysed.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from ..config import COMMAND_DELAY_TICKS
from .simcompat import royalesim, conversion_overrides

MAXE = 64
ENT_W = 20
G_W = 25
MAXH = 160
LAND = COMMAND_DELAY_TICKS


class Tables:
    """Vocabulary, unit-type remap and status bits for the 16.635 table."""

    def __init__(self):
        rs = royalesim()
        b = rs.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2)
        self.catalogue = {r[0]: r for r in json.loads(b.catalogue_json())}
        self.vocab = ["<pad>", "<king>", "<princess>", "<unknown>"] + [r[0] for r in json.loads(b.catalogue_json())]
        self.vid = {n: i for i, n in enumerate(self.vocab)}
        units = json.loads(b.unit_types_json())
        new = json.loads(rs.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2, calibration_overrides=conversion_overrides()).unit_types_json())
        all_units = units + [u for u in new if u not in units]
        self.unit_remap = [all_units.index(u) for u in new]
        self.n_units = len(all_units) + 1
        self.bits = {n: 1 << i for i, n in enumerate(rs.STATUS_BITS)}
        self.sub = rs.SUBTILE_PER_MILLITILE
        self.ef = {n: i for i, n in enumerate(rs.ENTITY_FIELDS)}


@lru_cache(maxsize=1)
def tables() -> Tables:
    return Tables()


def encode_state(s: dict, names: list[str]):
    """s: snapshot dict ('tick','ents','spells','players','overtime','rate'). Returns E, G, hand, buttons, ready."""
    T = tables()
    VID, BITS = T.vid, T.bits
    rows = []

    def vid(i):
        return VID.get(names[i], VID["<unknown>"]) if 0 <= i < len(names) else VID["<unknown>"]

    for e in s["ents"]:
        uid, team, kind, cid, x, y, hp, mhp, fly, dep, stun, kb, ph, fl, ut, sh, ch, nb = e
        nid = VID["<king>"] if kind == 2 else VID["<princess>"] if kind == 3 else vid(cid)
        rows.append([nid, (T.unit_remap[ut] + 1) if ut is not None and ut >= 0 else 0,
                     2 if fl & BITS["hero"] else 1 if fl & BITS["evolved"] else 0, 1.0 if team == 0 else 0.0, x / 18000, y / 32000,
                     hp / max(1, mhp), math.log1p(max(mhp, 0)) / 9, 1.0 if fly else 0.0, 1.0 if dep and dep > 0 else 0.0,
                     1.0 if ph and ph > 0 else 0.0, 1.0 if kind in (2, 3) else 0.0, 1.0 if stun and stun > 0 else 0.0,
                     1.0 if kb and kb > 0 else 0.0, 1.0 if sh and sh > 0 else 0.0, 1.0 if ch else 0.0, min(nb, 4) / 4,
                     1.0 if fl & BITS["ability_windup"] else 0.0, 1.0 if fl & BITS["ability_active"] else 0.0, 0.0])
    for sp in s["spells"]:
        rows.append([vid(sp[1]), 0, 0, 1.0 if sp[0] == 0 else 0.0, sp[2] / 18000, sp[3] / 32000, 1.0, 0.0, 0, 1.0, 0, 0, 0, 0, 0, 0,
                     min(max(sp[4], 0), 60) / 60, 0, 0, 1.0])
    rows.sort(key=lambda r: (r[11] == 0.0, r[19], abs(r[5] * 32000 - 16000)))
    E = np.array(rows[:MAXE], np.float32).reshape(-1, ENT_W)
    me, op = s["players"]
    th = list(me[3]) + list(op[3])
    maxk, maxp = max(th[0], th[3], 1), max(th[1], th[2], th[4], th[5], 1)
    g = [me[0] / 10000, s["tick"] / 7200, 1.0 if s["overtime"] else 0.0, th[0] / maxk, th[1] / maxp, th[2] / maxp, th[3] / maxk,
         th[4] / maxp, th[5] / maxp, (s.get("rate") or 1) / 3]
    buttons = [[0, 0]] * 3
    ready = 0
    for k in range(3):
        r = me[5][k] if k < len(me[5]) else None
        ok = bool(r and r[0] and r[2] * 1000 <= me[0])
        ready |= (1 << k) if ok else 0
        g += [1.0 if ok else 0.0, 1.0 if r and r[1] else 0.0, (r[2] / 10) if r else 0.0]
        if r:
            buttons[k] = [vid(r[3]), 2]
    for k in range(3):
        r = op[5][k] if k < len(op[5]) else None
        g += [1.0 if r and r[0] else 0.0, 1.0 if r and r[1] else 0.0]
    evo = {r[0]: r for r in me[4]}
    hand = []
    for c in list(me[1])[:4] + [me[2]]:
        if c is None or c < 0:
            hand.append([0, 0, 0])
            continue
        r = evo.get(c)
        hand.append([vid(c), (1 if r[2] else 0) if r else None, int(100 * min(r[1] / max(r[3], 1), 1)) if r else 0])
    return E, np.array(g, np.float32), hand, buttons, ready


class Obs:
    """One decision's model inputs (single sample) + legality masks."""

    __slots__ = ("E", "G", "H", "M", "R", "A", "S")

    def __init__(self, E, G, H, M, R, A, S):
        self.E, self.G, self.H, self.M, self.R, self.A, self.S = E, G, H, M, R, A, S


def build_obs(snap: dict, names: list[str], my_forms: dict[str, int], history: list[tuple], hand_costs: list[int]) -> Obs:
    """snap: state at the decision tick d (bottom = analysed side). history: (command_tick, team, name, form, x, y)
    in absolute sim coordinates, command_tick being the tick the command was *sent* (landing - delay).
    Mirrors `league.encode`: the model is told `tick + LAND`, sees all of its own plays (also those still in
    flight) and only those opponent plays that were sent at least LAND ticks ago.
    """
    T = tables()
    d = snap["tick"]
    now = d + LAND
    s = dict(snap)
    s["tick"] = now
    E, G, hand, buttons, ready = encode_state(s, names)
    H = np.zeros((8, 3), np.int16)
    for k, h in enumerate(hand):
        nm = T.vocab[h[0]] if h[0] else None
        H[k] = [h[0], h[1] if h[1] is not None else (2 if my_forms.get(nm) == 2 else 0), h[2]]
    for k, b in enumerate(buttons):
        H[5 + k] = [b[0], b[1], 0]
    rows = []
    for (tk, tm, nm, f, x, y) in history[-MAXH:]:
        mine = tm == 0
        land = tk + LAND
        if not mine and land > now - LAND:
            continue
        rows.append((T.vid.get(nm, 3), f, 1.0 if mine else 0.0, x / 18000, y / 32000, (now - land) / 600, 1.0))
    M = np.array(rows, np.float32).reshape(-1, 7)
    idx = list(snap["players"][0][1])[:4]
    me_el = snap["players"][0][0]
    A = [(k < len(hand_costs) and hand_costs[k] * 1000 <= me_el) for k in range(4)]
    S = [(k < len(idx) and T.catalogue[names[idx[k]]][1] in (2, 4, 5)) for k in range(4)]
    return Obs(E, G, H, M, ready, np.array(A, bool), np.array(S, bool))
