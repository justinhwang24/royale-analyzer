"""Replay -> RoyaleSim reconstruction for either player.

Adapted from RoyaleFish's `conversion/convert_replay.py` (Apache-2.0). Differences:
  * works for any analysed side (the converter was meant for winners, but its `win_side` argument is just "which
    side becomes team 0"); the losing side is analysed the same way;
  * records every observation the policy needs (state at tick `landing - delay`) plus an exact simulator
    snapshot for rollouts;
  * records viewer frames and a fidelity report (which planned plays could not be reproduced, tower HP / crowns
    versus the real result), so the UI never presents a diverged reconstruction as ground truth.

Hidden information: the replay data has discrete actions only. Opening hands, the card cycle and the RNG seed
are NOT in the data; `native_runner.royaleapi_replay.prepare_collected_replay` chooses a deal compatible with
every observed play. Unobserved-by-design details therefore stay approximate (reported under `fidelity`).
"""
from __future__ import annotations

import collections as c
import json
import os
from collections.abc import Collection
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ..config import COMMAND_DELAY_TICKS
from . import simcompat
from .simcompat import UnsupportedReplay

WAIT_EVERY = 10
MAX_TICKS = 7200
MAX_RETRY = 60
ABILITY_RETRY = 20  # an ability that isn't ready within 1 s (its unit died earlier here) is dropped, not left blocking card plays
START_ELIXIR = 6000
ABILITY_SLOT = 4
DELAY = COMMAND_DELAY_TICKS
TOWER_TROOP = {"tower-princess": None, "dagger-duchess": "DaggerDuchess", "cannoneer": "Cannoneer", "royal-chef": "ChefTower"}


class ReplayError(Exception):
    """The replay file is not usable (schema, deck mismatch, unsupported card...). Message is user-facing."""


def base_key(k: str) -> str:
    return k.removesuffix("-ev1").removesuffix("-hero")


def form_of(k: str) -> int:
    return 1 if k.endswith("-ev1") else 2 if k.endswith("-hero") else 0


@dataclass
class Decision:
    d: int  # decision tick (state is observed here)
    land: int  # tick the action lands = d + DELAY
    kind: str  # 'act' | 'wait'
    action: dict | None  # {'type': 'card', 'slot', 'card', 'cell': (x, y)} | {'type': 'ability', 'button'}
    snap: dict
    hand_costs: list[int]
    hand_names: list[str]
    blob: bytes | None = None
    pending_ghost: list = field(default_factory=list)


@dataclass
class Reconstruction:
    tag: str
    side: int  # payload side that was analysed (0 team / 1 opponent)
    mirrored: bool
    names: list[str]
    decks: list[list[str]]  # [analysed, other], in deal order
    forms: list[list[int]]
    levels: list[list[int]]
    my_forms: dict[str, int]
    utypes: list[str]
    frames: list[dict]
    plays: list[dict]  # every landed play, both teams, bottom = analysed
    history: list[tuple]  # (command_tick, team, name, form, x, y)
    decisions: list[Decision]
    ghost: list[tuple]  # (land_tick, team, kind, ...) as in the converter's `plays` for future scripting
    fidelity: dict
    result: dict


def _snapshot(b, ef, SUB, utypes):
    st = json.loads(b.state_json())
    f = ef
    ents = [(e[f["uid"]], e[f["team"]], e[f["kind"]], e[f["card_id"]], e[f["x"]] // SUB, e[f["y"]] // SUB, e[f["hp"]], e[f["max_hp"]],
             e[f["flying"]], e[f["deploy_ticks"]], e[f["stun_ticks"]], e[f["knockback_ticks"]], e[f["attack_phase"]], e[f["status_flags"]] or 0,
             e[f["unit_type"]], e[f["shield"]] or 0, e[f["charge"]] or 0, len(e[f["buffs"]] or ())) for e in st["entities"]]
    spells = [(s[0], s[1], s[5] // SUB, s[6] // SUB, s[7]) for s in st["spells"]]
    pl = [(p["elixir_milli"], tuple(p["hand"]), p["next_card"], tuple(p["tower_hp"]), tuple(map(tuple, p["evo"])), tuple(map(tuple, p["abilities"])))
          for p in st["players"]]
    return {"tick": st["tick"], "ents": ents, "spells": spells, "players": pl, "overtime": st["overtime"], "rate": st["elixir_rate"]}, st


def frame_of(snap: dict, st: dict, names: list[str], utypes: list[str]) -> dict:
    ents = []
    for e in snap["ents"]:
        uid, team, kind, cid, x, y, hp, mhp, fly = e[:9]
        ut = e[14]
        nm = "King" if kind == 2 else "Princess" if kind == 3 else (utypes[ut] if ut is not None and 0 <= ut < len(utypes) else (names[cid] if 0 <= cid < len(names) else "?"))
        ents.append({"id": uid, "t": team, "k": kind, "n": nm, "c": names[cid] if 0 <= cid < len(names) and kind not in (2, 3) else None,
                     "x": round(x / 1000, 2), "y": round(y / 1000, 2), "hp": max(0, hp), "mhp": mhp, "f": int(bool(fly))})
    sp = [{"t": s[0], "c": names[s[1]] if 0 <= s[1] < len(names) else "?", "x": round(s[2] / 1000, 2), "y": round(s[3] / 1000, 2)} for s in snap["spells"]]
    pl = st["players"]
    return {"tick": snap["tick"], "ents": ents, "spells": sp,
            "p": [{"elixir": p["elixir_milli"] / 1000, "towers": list(p["tower_hp"]), "crowns": p.get("crowns", 0),
                   "hand": [names[h] for h in p["hand"][:4] if 0 <= h < len(names)], "next": names[p["next_card"]] if 0 <= p["next_card"] < len(names) else None}
                  for p in pl], "ot": bool(snap["overtime"])}


def video_sync(p: dict, frames: list[dict], side: int, mirrored: bool) -> dict | None:
    """Compare the simulated tower hit points with the ones read from the screen recording (video payloads only).
    The first moment they stay apart is where the reconstruction stops matching the real game: after it, the board
    the analysis evaluates is not the one the player saw."""
    real = ((p.get("video") or {}).get("tower_hp")) or []
    if not real or not frames:
        return None
    me, opp = ("bottom", "top") if side == 0 else ("top", "bottom")
    ticks = [f["tick"] for f in frames]

    def sim_at(g: float) -> dict:
        f = frames[min(range(len(ticks)), key=lambda i: abs(ticks[i] - g * 20))]
        out = {me: {"king": 0, "left": 0, "right": 0}, opp: {"king": 0, "left": 0, "right": 0}}
        for e in f["ents"]:
            if e["k"] not in (2, 3):
                continue
            sx = 18 - e["x"] if mirrored else e["x"]  # screen column (the recording's left/right)
            who = me if e["t"] == 0 else opp
            out[who]["king" if e["k"] == 2 else ("left" if sx < 9 else "right")] = e["hp"]
        return out

    checked, bad = 0, []
    for g, r in real:
        sm = sim_at(g)
        worst = None
        for who in (me, opp):
            for t, hp in (r.get(who) or {}).items():
                if hp is None:
                    continue
                checked += 1
                d = abs(hp - sm[who][t])
                if d > 300 and (worst is None or d > worst[0]):
                    worst = (d, who, t, hp, sm[who][t])
        bad.append((g, worst))
    div = None
    for i, (g, w) in enumerate(bad):  # two samples in a row: one misread label doesn't count
        if w and i + 1 < len(bad) and bad[i + 1][1]:
            div = i
            break
    out = {"checked": checked, "samples": len(bad), "diverged_at_s": None, "matched_until_s": bad[-1][0] if bad else None}
    if div is not None:
        g, (d, who, t, hp, simhp) = bad[div]
        out.update(diverged_at_s=g, matched_until_s=bad[div - 1][0] if div else 0.0,
                   first_difference={"tower": f"{'your' if who == me else 'opponent'} {t}", "real_hp": hp, "sim_hp": simhp})
    return out


def steady_tower_readings(real: list) -> dict[int, dict]:
    """Real tower HP samples -> {tick: {player: {tower: hp}}}, keeping a reading only when a neighbouring sample agrees
    (within 60 HP): one misread label must not move the simulation."""
    out: dict[int, dict] = {}
    for i, (g, r) in enumerate(real):
        for who, towers in (r or {}).items():
            for t, hp in (towers or {}).items():
                if hp is None:
                    continue
                near = [real[j][1].get(who, {}).get(t) for j in (i - 1, i + 1) if 0 <= j < len(real)]
                if any(v is not None and abs(v - hp) <= 60 for v in near):
                    out.setdefault(int(round(g * 20)), {}).setdefault(who, {})[t] = hp
    return out


def force_towers(b, rs, want: dict, me: str, opp: str, mirrored: bool, tick: int) -> list[dict]:
    """Set the simulated towers to the hit points read from the recording (when they differ by more than 100).
    The snapshot is plain JSON with a self-check hash, which load() reports when it doesn't match; the edited
    snapshot is re-sealed with that hash. Destroyed towers are left alone (nothing to restore them from)."""
    import re  # noqa: PLC0415

    s = json.loads(bytes(b.save()))
    E = s["ents"]
    per_tile = rs.SUBTILE_PER_MILLITILE * 1000
    log = []
    for pi, who in ((0, me), (1, opp)):
        real = want.get(who) or {}
        for ref in s["towers"][pi]:
            i = ref["index"]
            # a destroyed tower's slot gets reused by later units: only a live slot of the same generation is the tower
            if E["generation"][i] != ref["generation"] or not E["alive"][i] or E["hp"][i] <= 0 or not str(E["kind"][i]).endswith("Tower"):
                continue
            if E["kind"][i] == "KingTower":
                name = "king"
            else:
                tx = E["pos"][i]["x"] / per_tile
                name = "left" if ((18 - tx) if mirrored else tx) < 9 else "right"
            hp = real.get(name)
            if hp is None or abs(hp - E["hp"][i]) <= 100:
                continue
            new = int(max(1, min(hp, E["max_hp"][i])))
            log.append({"tick": tick, "tower": f"{'your' if pi == 0 else 'opponent'} {name}", "sim_hp": int(E["hp"][i]), "real_hp": int(hp)})
            E["hp"][i] = new
            if name == "king" and new < E["max_hp"][i] and not s["king_active"][pi]:
                s["king_active"][pi] = True  # a damaged King Tower is awake in the real game
    if not log:
        return []
    blob = json.dumps(s).encode()
    try:
        b.load(blob)
    except ValueError as e:
        m = re.search(r"rebuilt 0x([0-9a-f]+)", str(e))
        if not m:
            raise
        s["state_hash"] = int(m.group(1), 16)
        b.load(json.dumps(s).encode())
    return log


def sync_from_corrections(log: list[dict], n_samples: int) -> dict:
    """With tower forcing on, the first correction of more than 300 HP marks where the simulation had left the game."""
    big = [c for c in log if abs(c["real_hp"] - c["sim_hp"]) > 300]
    out = {"checked": n_samples, "samples": n_samples, "diverged_at_s": None, "matched_until_s": None, "corrections": len(log)}
    if big:
        c = big[0]
        out.update(diverged_at_s=c["tick"] / 20, matched_until_s=c["tick"] / 20,
                   first_difference={"tower": c["tower"], "real_hp": c["real_hp"], "sim_hp": c["sim_hp"]})
    return out


def plan_command(rs, b, SUB, names, NAME_OF, key_of, team, x, pl, stats):
    """Turn one recorded play into a simulator command, or None if it cannot be issued yet (card not back in
    hand, illegal cell, button not ready). Returns (cmd, meta) with meta = ('card', team, slot, px, py) or
    ('ability', team, button, label). Same rules as the converter (`conversion/convert_replay.py`)."""
    if x[0] == "card":
        want = NAME_OF.get(int(x[5])) if x[5] is not None else None
        hh = [names[h] for h in pl["hand"]]
        slot = hh.index(want) if want in hh else (x[2] if want is None else None)
        if slot is None:
            stats["waiting_card_not_in_hand"] += 1
            return None
        px, py = x[3], x[4]
        why = rs.DEPLOY_REASONS[b.check_deploy(team, slot, px * SUB, py * SUB)]
        if why in ("OUT_OF_TERRITORY", "NO_DEPLOY", "WATER", "OCCUPIED"):  # the real tower was down, here it is not
            for qy in ((min(py, 14500), 14000, 13500, 12500) if team == 0 else (max(py, 17500), 18000, 18500, 19500)):
                if rs.DEPLOY_REASONS[b.check_deploy(team, slot, px * SUB, qy * SUB)] == "OK":
                    py = qy; why = "OK"; stats["position_adjusted"] += 1
                    break
        if why != "OK":
            stats["waiting_" + why] += 1
            return None
        return (team, slot, px * SUB, py * SUB), ("card", team, slot, px, py)
    rows = pl["abilities"]
    want = {base_key(k) for k in x[2]}
    cand = [k for k, r in enumerate(rows) if 0 <= r[3] < len(names) and key_of.get(names[r[3]]) in want]
    ready = [k for k in cand if rows[k][0] and rows[k][2] * 1000 <= pl["elixir_milli"]]
    if not ready:
        return None
    return (team, ABILITY_SLOT + ready[0], 0, 0), ("ability", team, ready[0], "+".join(sorted(x[2])) or "?")


def validate_payload(p: Any) -> None:
    if not isinstance(p, dict):
        raise ReplayError("replay file is not a JSON object")
    if p.get("schema_version") not in ("royaleapi-battle-replay.v1", "royaleapi-battle-actions.v1"):
        raise ReplayError(f"unsupported replay schema_version {p.get('schema_version')!r}; expected royaleapi-battle-replay.v1 "
                          "(RoyaleAPI replay export / IL_Replay_1115 payload_json)")
    for k in ("battle", "events"):
        if k not in p:
            raise ReplayError(f"replay JSON misses {k!r}")
    b = p["battle"]
    for s in ("team", "opponent"):
        try:
            deck = b[s]["players"][0]["deck"]
        except (KeyError, IndexError, TypeError):
            raise ReplayError(f"replay JSON misses battle.{s}.players[0].deck") from None
        if len(deck) != 8:
            raise ReplayError(f"battle.{s} deck has {len(deck)} cards, expected 8")
    if not p["events"]:
        raise ReplayError("replay has no recorded actions")


def adapt_payload(text: str) -> str:
    """royaleapi-battle-replay.v1 -> the shape the converter reads (conversion/adapt_1115.py)."""
    p = json.loads(text)
    if p.get("schema_version") == "royaleapi-battle-actions.v1":
        return text
    validate_payload(p)
    import importlib.util  # noqa: PLC0415

    from ..config import VENDOR  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("rf_adapt_1115", VENDOR / "RoyaleFish" / "conversion" / "adapt_1115.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.adapt(text)


@lru_cache(maxsize=1)
def _name_of() -> dict:
    from native_runner.card_specs import build_card_catalog  # noqa: PLC0415

    return {int(s["card_id"]): s["name"] for s in build_card_catalog().to_dict()["specs"]}


def reconstruct(payload_text: str, side: int, blob_ticks: Collection[int] | None = None) -> Reconstruction:
    """payload_text: JSON in either supported schema. side: 0 = payload 'team', 1 = payload 'opponent'.
    blob_ticks: decision ticks for which an exact simulator snapshot is kept (needed by rollouts)."""
    simcompat.prefer_vendored_path()
    try:
        p0 = json.loads(payload_text)
    except json.JSONDecodeError as e:
        raise ReplayError(f"invalid JSON: {e}") from e
    validate_payload(p0)
    p = json.loads(adapt_payload(payload_text))
    try:
        from native_runner.royaleapi_replay import prepare_collected_replay as prepare  # noqa: PLC0415
        from native_runner.royaleapi_replay import resolve_native_card as resolve  # noqa: PLC0415
    except Exception as e:  # pragma: no cover - import environment problem
        raise UnsupportedReplay(f"FirstLight_CR native_runner adapter unavailable: {e}") from e
    rs = simcompat.royalesim()
    SUB = rs.SUBTILE_PER_MILLITILE
    ef = {n: i for i, n in enumerate(rs.ENTITY_FIELDS)}
    NAME_OF = _name_of()
    key_to_id: dict[str, int] = {}

    def kid(key):
        if key not in key_to_id:
            key_to_id[key] = resolve(base_key(key)).card_id
        return key_to_id[key]

    try:
        pr = prepare(p)
    except Exception as e:
        if "出牌序列与采集牌组不相容" in str(e):  # the adapter's "play sequence incompatible with the deck" check
            raise ReplayError("replay could not be prepared: one player's sequence of card plays doesn't fit their deck's card cycle "
                              "(a card played again too soon), so a play was probably misread or missed") from e
        raise ReplayError(f"replay could not be prepared ({type(e).__name__}): the deck or an action is not supported by the card data") from e
    b_ = p["battle"]
    sides = {0: b_["team"]["players"][0], 1: b_["opponent"]["players"][0]}
    ep = pr.replay.episode_config
    try:
        ids = {s: {kid(x["card_key"]) for x in sides[s]["deck"]} for s in (0, 1)}
    except Exception as e:
        raise ReplayError(f"unknown card in deck: {e}") from e
    if set(ep.deck0) == ids[0] and set(ep.deck1) == ids[1]:
        side_of = {0: 0, 1: 1}
    elif set(ep.deck0) == ids[1] and set(ep.deck1) == ids[0]:
        side_of = {0: 1, 1: 0}
    else:
        raise ReplayError("decks do not match the replay's episode configuration")
    me_owner = next(o for o, s in side_of.items() if s == side)
    decks, forms, levels, tlev = [], [], [], []
    for owner in (0, 1):
        pl = sides[side_of[owner]]
        order = list(pr.opening_cards[owner]) + list(pr.queue_cards[owner])
        by_id = {kid(x["card_key"]): x for x in pl["deck"]}
        decks.append([NAME_OF[i] for i in order])
        forms.append([form_of(by_id[i]["card_key"]) for i in order])
        levels.append([int(by_id[i]["level"]) for i in order])
        tlev.append(int((pl.get("tower_card") or {}).get("level") or levels[-1][0]))
    perm = (me_owner, 1 - me_owner)
    decks = [decks[o] for o in perm]; forms = [forms[o] for o in perm]; levels = [levels[o] for o in perm]; tlev = [tlev[o] for o in perm]
    names = list(dict.fromkeys(decks[0] + decks[1]))
    b = simcompat.Battle(names)
    tt = [TOWER_TROOP.get((sides[side].get("tower_card") or {}).get("card_key")), TOWER_TROOP.get((sides[1 - side].get("tower_card") or {}).get("card_key"))]
    b.set_tower_troops(tt[0], tt[1])
    tg = dict(ep.tags)
    kl = [tg.get(f"king_tower{me_owner}_level"), tg.get(f"king_tower{1 - me_owner}_level")]
    pl_ = [tg.get(f"tower_troop{me_owner}_level"), tg.get(f"tower_troop{1 - me_owner}_level")]
    tlev = [int(pl_[i]) if pl_[i] is not None else tlev[i] for i in (0, 1)]
    b.set_king_levels(int(kl[0]) if kl[0] is not None else None, int(kl[1]) if kl[1] is not None else None)
    try:
        b.reset(ep.seed % (1 << 30), [[names.index(x) for x in decks[0]], [names.index(x) for x in decks[1]]], 0, 0,
                [START_ELIXIR, START_ELIXIR], None, [], forms=forms, levels=levels, tower_levels=tlev)
    except Exception as e:
        raise UnsupportedReplay(f"RoyaleSim refused this match setup: {e}") from e
    b.set_command_delay_ticks(0, 0)
    utypes = json.loads(b.unit_types_json())
    mirrored = me_owner == 1

    plays: dict[int, list] = {}
    t = 0
    planned = {0: [], 1: []}
    for op in pr.replay.operations:
        for a in op.actions:
            t_exec = t + a.execute_offset_ticks
            team = 0 if a.owner == me_owner else 1
            if a.kind.value == "play_card":
                gx, gy = a.target_grid
                ox, oy = a.subcell_offset or (0.0, 0.0)
                x = (gx + 0.5 + ox) * 1000
                y = (gy + 0.5 + oy) * 1000
                if mirrored:
                    x, y = 18000 - x, 32000 - y
                plays.setdefault(t_exec, []).append(("card", team, a.hand_slot, int(x), int(y), a.card_id))
                planned[team].append(NAME_OF.get(int(a.card_id)) if a.card_id is not None else None)
            elif a.kind.value == "activate_ability":
                who = tuple((a.metadata or {}).get("ability_source_keys") or ())
                plays.setdefault(t_exec, []).append(("ability", team, who))
        t += max((a.next_decision_ticks for a in op.actions), default=0)
    if not plays:
        raise ReplayError("replay contains no playable actions")

    my_ticks = sorted(u for u, v in plays.items() if any(x[1] == 0 for x in v))
    mt = set(my_ticks)
    last_play = max(plays)
    decision_kind: dict[int, str] = {u - DELAY: "act" for u in my_ticks if u - DELAY >= 0}
    for d in range(0, last_play + 41, WAIT_EVERY):
        if d not in decision_kind and not any((v - DELAY) in decision_kind for v in range(d + DELAY - 5, d + DELAY + 6) if v in mt):
            decision_kind[d] = "wait"
    key_of = {NAME_OF[kid(x["card_key"])]: base_key(x["card_key"]) for s in (0, 1) for x in sides[s]["deck"]}
    frames, history, decisions, play_log = [], [], [], []
    stats = c.Counter()
    dropped: list[dict] = []
    queue = [c.deque(), c.deque()]
    snaps_open: dict[int, Decision] = {}
    end_tick = MAX_TICKS
    # video reviews: keep the towers on the hit points the recording shows (the fights in between are simulated)
    real_hp = ((p.get("video") or {}).get("tower_hp")) or []
    force_at = steady_tower_readings(real_hp) if real_hp else {}
    me_v, opp_v = ("bottom", "top") if side == 0 else ("top", "bottom")
    corrections: list[dict] = []
    for tick in range(end_tick + 1):
        if tick in force_at:
            corrections += force_towers(b, rs, force_at[tick], me_v, opp_v, me_owner == 1, tick)
        snap = st_now = None
        if tick % WAIT_EVERY == 0 or tick in decision_kind:
            snap, st_now = _snapshot(b, ef, SUB, utypes)
            if tick % WAIT_EVERY == 0:
                frames.append(frame_of(snap, st_now, names, utypes))
        if tick in decision_kind:
            kind = decision_kind[tick]
            costs = list(st_now["players"][0]["hand_costs"])
            hn = [names[h] for h in st_now["players"][0]["hand"][:4]]
            dec = Decision(d=tick, land=tick + DELAY, kind=kind, action=None, snap=snap, hand_costs=costs, hand_names=hn,
                           blob=bytes(b.save()) if blob_ticks is not None and tick in blob_ticks else None,
                           pending_ghost=[(team, list(qq)) for team, qq in enumerate(queue)])
            decisions.append(dec)
            snaps_open[tick + DELAY] = dec
        for x in plays.get(tick, []):
            queue[x[1]].append((tick, x))
        cmds, meta = [], []
        st_cmd = json.loads(b.state_json()) if queue[0] or queue[1] else None
        for team in (0, 1):
            while queue[team] and tick - queue[team][0][0] > (MAX_RETRY if queue[team][0][1][0] == "card" else ABILITY_RETRY):
                _, x_ = queue[team].popleft()
                stats["dropped_" + x_[0]] += 1
                dropped.append({"tick": tick, "team": team, "kind": x_[0], "card": NAME_OF.get(int(x_[5])) if x_[0] == "card" and x_[5] is not None else None})
            if not queue[team]:
                continue
            origin, x = queue[team][0]
            planned_cmd = plan_command(rs, b, SUB, names, NAME_OF, key_of, team, x, st_cmd["players"][team], stats)
            if planned_cmd is None:
                continue
            cmds.append(planned_cmd[0]); meta.append(planned_cmd[1])
        res = b.step(cmds, 1) if cmds else b.step([], 1)
        for m, q, r in zip(meta, cmds, res or []):
            ok = r[1] == 0
            if ok:
                queue[m[1]].popleft()
            if m[0] == "card":
                stats["card_ok" if ok else "card_refused"] += 1
                if ok:
                    h = st_cmd["players"][m[1]]["hand"][m[2]]
                    fm = 0
                    for row in st_cmd["players"][m[1]]["evo"]:
                        if row[0] == h and row[2]:
                            fm = 1
                    if forms[m[1]][decks[m[1]].index(names[h])] == 2:
                        fm = 2
                    x_mt, y_mt = q[2] // SUB, q[3] // SUB
                    history.append((tick - DELAY, m[1], names[h], fm, x_mt, y_mt))
                    play_log.append({"tick": tick, "team": m[1], "type": "card", "card": names[h], "form": fm, "x": x_mt / 1000, "y": y_mt / 1000, "slot": m[2]})
                    if m[1] == 0 and (tick in snaps_open):
                        snaps_open[tick].action = {"type": "card", "slot": m[2], "card": names[h], "form": fm, "cell": [min(17, max(0, x_mt // 1000)), min(31, max(0, y_mt // 1000))]}
                else:
                    stats["refused_" + rs.DEPLOY_REASONS[r[1]]] += 1
            elif ok:
                play_log.append({"tick": tick, "team": m[1], "type": "ability", "card": m[3], "form": 2, "x": None, "y": None, "slot": m[2]})
                if m[1] == 0 and tick in snaps_open:
                    snaps_open[tick].action = {"type": "ability", "button": m[2]}
        if tick % 20 == 0 and json.loads(b.state_json())["game_over"]:
            end_tick = tick
            break
    snap, st = _snapshot(b, ef, SUB, utypes)
    frames.append(frame_of(snap, st, names, utypes))
    stats["dropped_card"] += sum(1 for qq in queue for _, x_ in qq if x_[0] == "card")
    final = st
    real = [sides[side], sides[1 - side]]
    rc = (int(b_["team"].get("crowns", 0) or 0), int(b_["opponent"].get("crowns", 0) or 0))
    result = {"sim_winner": final["winner"], "end_tick": final["tick"], "game_over": bool(final["game_over"]),
              "sim_tower_hp": [sum(max(0, v) for v in q["tower_hp"]) for q in final["players"]],
              "sim_crowns": [q["crowns"] for q in final["players"]], "real_crowns": [rc[side], rc[1 - side]],
              "real_tower_hp": [int((x.get("final_tower_hitpoints") or {}).get("total", 0)) for x in real]}
    got = {k: [h[2] for h in history if h[1] == k] for k in (0, 1)}
    seq_ok = all(got[k] == planned[k][: len(got[k])] for k in (0, 1))
    missing = max(len(planned[k]) - len(got[k]) for k in (0, 1))
    trust_until = min([d["tick"] for d in dropped], default=None)
    crowns_match = result["sim_crowns"] == result["real_crowns"]
    fidelity = {
        "plays_planned": [len(planned[0]), len(planned[1])], "plays_reproduced": [len(got[0]), len(got[1])],
        "sequence_matches": seq_ok, "plays_missing": missing, "dropped": dropped[:20], "first_dropped_tick": trust_until,
        "crowns_match_real": crowns_match, "stats": dict(stats), "notes": list(b.notes),
        "deal_is_inferred": True,
        "video_sync": sync_from_corrections(corrections, len(real_hp)) if force_at else video_sync(p, frames, side, mirrored),
        "tower_corrections": corrections,
        "grade": "exact" if (seq_ok and missing == 0 and crowns_match) else ("partial" if seq_ok and missing <= 2 else "diverged"),
    }
    # decision lookups: history slice is applied lazily by the caller (command tick <= d)
    return Reconstruction(tag=str(pr.replay_tag), side=side, mirrored=mirrored, names=names, decks=decks, forms=forms, levels=levels,
                          my_forms=dict(zip(decks[0], forms[0])), utypes=utypes, frames=frames, plays=play_log, history=history,
                          decisions=decisions, ghost=[(u, v) for u, v in sorted(plays.items())], fidelity=fidelity, result=result)
