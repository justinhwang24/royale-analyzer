"""Local coach: turns an analysis (measured moments + reconstructed states) into a lesson about what you did wrong.

No language model and nothing leaves the machine. Every statement is derived from the analysis:
  * the evaluated moments (actual move vs the best measured alternative, tower-HP gap from simulator rollouts),
  * the reconstructed board at that moment (enemy units on your side, your units on theirs, both elixir counts,
    tower HP, double-elixir / overtime), and
  * card roles (win condition, spell, building, tank, cycle, support) from a small table plus the engine's card data.
Each moment is classified (too early / missed play / wrong lane / placement / card choice / spell use / ...) and the
explanation is assembled from what is actually on the board; moments are then grouped into habits and ranked by the
tower HP they cost. Confidence follows the analysis verdicts: only measured mistakes/blunders are taught as mistakes,
weaker gaps are offered as "worth checking".
"""
from __future__ import annotations

import collections
import contextvars
import re
from functools import lru_cache

from .cards import CARDS, base_key, card_type, cost

WIN_CONDITIONS = {
    "hog-rider", "royal-giant", "giant", "golem", "balloon", "miner", "graveyard", "x-bow", "mortar", "ram-rider", "battle-ram", "royal-hogs",
    "goblin-barrel", "goblin-drill", "lava-hound", "electro-giant", "goblin-giant", "elixir-golem", "wall-breakers", "skeleton-barrel",
    "three-musketeers", "suspicious-bush", "goblin-machine", "rune-giant", "boss-bandit", "royal-recruits", "sparky", "prince", "dark-prince",
}
TANKS = {"giant", "golem", "royal-giant", "electro-giant", "goblin-giant", "lava-hound", "giant-skeleton", "mega-knight", "pekka", "elixir-golem",
         "ice-golem", "valkyrie", "knight", "rune-giant", "minion-giant", "boss-bandit"}
ROLE_OVERRIDE = {"royal-delivery": "support", "heal-spirit": "cycle card"}  # spells that play like units
SMALL_SPELLS = {"zap", "the-log", "arrows", "barbarian-barrel", "giant-snowball", "goblin-curse", "rage", "heal-spirit", "tornado", "vines"}

VIDEO_NOTE = ("This game was read from a screen recording: card plays, timing and placement were detected automatically, so a lesson "
              "can rest on a mis-detected play. Check the video at the given timestamp.")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=1)
def _name_to_key() -> dict[str, str]:
    """Simulator card names (e.g. 'MiniPekka', 'Log') -> RoyaleAPI keys, via the engine's own card index when available."""
    out = {_norm(k): k for k in CARDS}
    try:
        from .engine.reconstruct import _name_of  # noqa: PLC0415
        from .engine.simcompat import prefer_vendored_path  # noqa: PLC0415

        prefer_vendored_path()
        from native_runner.royaleapi_replay import resolve_native_card  # noqa: PLC0415

        names = _name_of()
        for k in CARDS:
            try:
                out[_norm(names[resolve_native_card(k).card_id])] = k
            except Exception:  # noqa: BLE001 - a card missing from the runtime just keeps the fallback
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def key_of(name: str | None) -> str | None:
    if not name:
        return None
    n = _norm(base_key(name.lower()))
    m = _name_to_key()
    if n in m:
        return m[n]
    for cand in (n + "s", n.removesuffix("s"), "the" + n):
        if cand in m:
            return m[cand]
    return None


def pretty(name: str | None) -> str:
    k = key_of(name)
    if k:
        return " ".join(w.capitalize() for w in k.replace("the-log", "the-Log").split("-")).replace("Pekka", "P.E.K.K.A").replace("X Bow", "X-Bow")
    return name or "?"


def role(name: str | None) -> str:
    k = key_of(name)
    if not k:
        return "unknown"
    if k in ROLE_OVERRIDE:
        return ROLE_OVERRIDE[k]
    if k in WIN_CONDITIONS:
        return "win condition"
    t = card_type(k)
    if t == "spell":
        return "small spell" if k in SMALL_SPELLS else "spell"
    if t == "building":
        return "building"
    if k in TANKS:
        return "tank"
    if cost(k) <= 2:
        return "cycle card"
    return "support"


def mmss(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60)}:{int(s % 60):02d}"


_FLIP: contextvars.ContextVar[bool] = contextvars.ContextVar("coach_flip_x", default=False)  # analysis frame mirrored vs the screen


def lane(x: float) -> str:
    """Lane as seen from the analysed player's seat."""
    if _FLIP.get():
        x = 17.999 - x
    if 8 <= x < 10:
        return "centre"
    return "left" if x < 9 else "right"


def shown_x(x: int) -> int:
    return 17 - x if _FLIP.get() else x


def zone(y: float) -> str:
    """Analysed player's view: y = 0 is their back line, river at 15-17."""
    if y >= 17:
        return "enemy side"
    if y >= 12:
        return "at the bridge"
    if y >= 7:
        return "in front of your towers"
    return "behind your towers"


class Board:
    """What was on the field at a tick, from the analysis' reconstructed frames (team 0 = you)."""

    def __init__(self, a: dict, tick: int):
        frames = a.get("frames") or []
        f = min(frames, key=lambda fr: abs(fr["tick"] - tick)) if frames else {"ents": [], "p": [{}, {}], "ot": False, "tick": tick}
        self.tick = f.get("tick", tick)
        self.mine = [e for e in f["ents"] if e["t"] == 0 and e["k"] not in (2, 3)]
        self.theirs = [e for e in f["ents"] if e["t"] == 1 and e["k"] not in (2, 3)]
        self.threats = [e for e in self.theirs if e["y"] < 17]  # enemy units on your half
        self.pushing = [e for e in self.mine if e["y"] >= 17]  # your units on their half
        p = f.get("p") or [{}, {}]
        self.my_elixir = float(p[0].get("elixir", 0) or 0)
        self.opp_elixir = float(p[1].get("elixir", 0) or 0)
        self.my_towers = p[0].get("towers") or []
        self.opp_towers = p[1].get("towers") or []
        self.overtime = bool(f.get("ot"))
        self.double = self.overtime or self.tick >= 120 * 20

    def threat_lane(self) -> str | None:
        if not self.threats:
            return None
        w = collections.Counter()
        for e in self.threats:
            w["left" if lane(e["x"]) == "left" or (lane(e["x"]) == "centre" and e["x"] < 9) else "right"] += max(1, e.get("mhp", 1))
        return w.most_common(1)[0][0]

    def threat_names(self, n: int = 3) -> str:
        c = collections.Counter(pretty(e.get("c") or e.get("n")) for e in self.threats)
        return ", ".join(f"{k}" + (f" x{v}" if v > 1 else "") for k, v in c.most_common(n))

    def push_names(self, n: int = 3) -> str:
        c = collections.Counter(pretty(e.get("c") or e.get("n")) for e in self.pushing)
        return ", ".join(k for k, _ in c.most_common(n))


def _move(alt: dict) -> dict:
    if alt["type"] == "wait":
        return {"kind": "wait", "text": "wait"}
    if alt["type"] == "ability":
        return {"kind": "ability", "text": "use your champion ability"}
    x, y = alt["cell"]
    nm = pretty(alt["card"])
    return {"kind": "card", "card": alt["card"], "name": nm, "x": x, "y": y, "lane": lane(x), "zone": zone(y), "role": role(alt["card"]),
            "cost": cost(key_of(alt["card"]) or ""), "text": f"{nm} {zone(y)} ({lane(x) + ' lane' if lane(x) != 'centre' else 'centre'}, tile {shown_x(x)},{y})"}


def classify(m: dict, b: Board) -> tuple[str, str, str]:
    """-> (category, what went wrong, what to do instead) for one moment."""
    act, rec = _move(m["actual"]), _move(m["recommended"])
    tl = b.threat_lane()
    after = b.my_elixir - (act.get("cost", 0) if act["kind"] == "card" else 0)
    elixir_gap = b.opp_elixir - b.my_elixir

    if act["kind"] == "card" and rec["kind"] == "wait":
        if act["zone"] in ("enemy side", "at the bridge") and b.threats:
            return ("attacking while under attack",
                    f"You sent {act['name']} forward while {b.threat_names()} {'was' if len(b.threats) == 1 else 'were'} already on your side ({tl} lane).",
                    "Deal with the push first, then counter-attack with the units that survive your defence.")
        if after <= 2 and b.opp_elixir >= 6:
            return ("overcommitting elixir",
                    f"Playing {act['name']} left you on about {max(0, after):.0f} elixir while the opponent had about {b.opp_elixir:.0f}.",
                    "Hold the card until you can still answer whatever they play next, or until they spend first.")
        if not b.threats and act["role"] in ("building", "spell", "small spell"):
            return ("playing reactive cards with nothing to react to",
                    f"{act['name']} is a reactive card and there was nothing of theirs on your side to answer.",
                    "Keep defensive buildings and spells in hand until the threat appears.")
        return ("playing too early",
                f"{act['name']} went down with no pressure forcing it; waiting measured better.",
                "Let elixir build a little and react to what the opponent commits.")

    if act["kind"] == "wait" and rec["kind"] == "card":
        if b.my_elixir >= 9:
            return ("leaking elixir",
                    f"You waited on {b.my_elixir:.0f} elixir; elixir above 10 is lost.",
                    f"Spend it: the engine's choice was {rec['text']}.")
        if b.threats and rec["zone"] not in ("enemy side",):
            return ("late defence",
                    f"{b.threat_names()} {'was' if len(b.threats) == 1 else 'were'} coming at your {tl} tower and you did not answer yet.",
                    f"Defend earlier: {rec['text']}.")
        if b.pushing and rec["zone"] in ("at the bridge", "enemy side"):
            return ("not supporting your push",
                    f"Your {b.push_names()} {'was' if len(b.pushing) == 1 else 'were'} on their side alone.",
                    f"Add support behind it: {rec['text']}.")
        if b.opp_elixir <= 3 and rec["zone"] in ("at the bridge", "enemy side"):
            return ("missing a punish",
                    f"The opponent was low on elixir (about {b.opp_elixir:.0f}) and you did not pressure.",
                    f"Punish: {rec['text']}.")
        return ("missing a play", "You held when a play measured clearly better.", f"Play {rec['text']}.")

    if act["kind"] == "card" and rec["kind"] == "card":
        if key_of(act["card"]) == key_of(rec["card"]):
            if tl and act["lane"] != tl and rec["lane"] == tl:
                return ("wrong lane",
                        f"{act['name']} went to the {act['lane']} lane but the danger ({b.threat_names()}) was in the {tl} lane.",
                        f"Place it where the threat is: {rec['text']}.")
            if act["lane"] != rec["lane"] and "centre" not in (act["lane"], rec["lane"]):
                return ("wrong lane",
                        f"{act['name']} in the {act['lane']} lane measured worse than the {rec['lane']} lane"
                        + (f" (their towers: {', '.join(str(max(0, h)) for h in b.opp_towers[1:])} HP)" if b.opp_towers else "") + ".",
                        f"Pick the lane deliberately: {rec['text']}.")
            dy = act["y"] - rec["y"]
            if act["role"] == "building" or (rec["zone"] == "in front of your towers" and abs(rec["x"] - 9) <= 2 and b.threats):
                return ("defensive placement",
                        f"{act['name']} at tile {shown_x(act['x'])},{act['y']} did not pull or catch the attackers as well as tile {shown_x(rec['x'])},{rec['y']}.",
                        "Place defenders so the attackers walk into them (buildings centred about 4 tiles in front of the king tower pull lane troops).")
            return ("placement",
                    f"{act['name']} was placed {'too far forward' if dy > 0 else 'too far back'} ({abs(dy)} tiles from the best spot).",
                    f"Better spot: {rec['text']}.")
        # different card
        if act["role"] in ("spell", "small spell") and rec["role"] not in ("spell", "small spell"):
            return ("spell use",
                    f"You used {act['name']} where a unit ({rec['name']}) handled it better.",
                    f"Save {act['name']} for value (several units, or a finishing hit on a tower) and defend with {rec['name']}.")
        if act["role"] == "win condition" and b.threats:
            return ("attacking while under attack",
                    f"You played your win condition {act['name']} while {b.threat_names()} {'was' if len(b.threats) == 1 else 'were'} attacking you.",
                    f"Defend first with {rec['text']}, then counter-push.")
        if act.get("cost", 0) >= rec.get("cost", 0) + 2 and b.threats:
            return ("over-defending",
                    f"{act['name']} ({act['cost']} elixir) was more than needed; {rec['name']} ({rec['cost']} elixir) did the job better.",
                    "Answer threats with the cheapest card that handles them, so you win the elixir trade.")
        if act.get("cost", 0) >= rec.get("cost", 0) + 2:
            return ("card choice",
                    f"{act['name']} ({act['cost']} elixir) measured worse than the cheaper {rec['name']} ({rec['cost']} elixir) here.",
                    f"Next time consider {rec['text']}, keeping elixir for what they play next.")
        return ("card choice",
                f"{act['name']} was the wrong tool here; {rec['name']} measured better.",
                f"Next time consider {rec['text']}.")
    return ("other", "A different action measured better.", f"Consider: {rec['text']}.")


SEVERITY = {"blunder": 3, "mistake": 2, "inaccuracy_unconfirmed": 1, "no_clear_difference": 0}
HABIT_ADVICE = {
    "attacking while under attack": "Defend, then counter-push. Most of your measured losses came from going on offence while their units were already on your side.",
    "overcommitting elixir": "Watch the elixir gap. Do not drop below what you need for your next answer when the opponent is ahead on elixir.",
    "playing too early": "Be more patient: let the opponent commit first and play in reaction to them.",
    "playing reactive cards with nothing to react to": "Keep spells and defensive buildings for when there is something to hit or pull.",
    "leaking elixir": "Never sit on 10 elixir; start a push or cycle a cheap card in the back.",
    "late defence": "Start defending as the attackers cross the bridge, not when they reach your tower.",
    "not supporting your push": "Back up your win condition so it is not defended for free.",
    "missing a punish": "When they overspend, attack the other lane straight away.",
    "missing a play": "You hold too long in some spots; know your next play before you need it.",
    "wrong lane": "Choose lanes on purpose: defend where the threat is, attack where their tower is weakest.",
    "defensive placement": "Learn the pull spots: buildings centred about 4 tiles in front of your king tower, defenders where attackers have to walk into them.",
    "placement": "Small placement errors add up; aim for the spots the engine prefers below.",
    "spell use": "Spells are for value and finishing towers, not for things a unit can handle.",
    "over-defending": "Answer threats with the cheapest card that handles them so you win elixir trades.",
    "card choice": "Know which card in your deck answers each threat in their deck.",
}


def coach(a: dict, video: dict | None = None, flip_x: bool | None = None) -> dict:
    """a: analysis result (rfa.engine.analyze). video: optional {'anchors': [[video_s, game_s], ...]} to give video timestamps.
    flip_x: the analysis frame is mirrored left-right relative to the screen for recordings (data_i = 0 payloads); lanes and
    tile columns are then reported as the player saw them. Defaults to True for recordings."""
    _FLIP.set(bool(video) if flip_x is None else flip_x)
    moments = a.get("moments") or []
    anchors = (video or {}).get("anchors") or []

    def video_t(game_s: float) -> float | None:
        if len(anchors) < 2:
            return None
        pts = sorted(anchors, key=lambda p: p[1])
        if game_s <= pts[0][1]:
            return pts[0][0] + (game_s - pts[0][1])
        for (v0, g0), (v1, g1) in zip(pts, pts[1:]):
            if g0 <= game_s <= g1:
                return v0 + (v1 - v0) * (game_s - g0) / max(1e-6, g1 - g0)
        return pts[-1][0] + (game_s - pts[-1][1])

    lessons, good = [], []
    for m in moments:
        b = Board(a, m["d"])
        sev = SEVERITY.get(m["verdict"], 0)
        vt = video_t(m["land"] / 20)
        stamp = {"t": m["t"], "clock": mmss(m["t"]), "video_t": vt, "video_clock": mmss(vt) if vt is not None else None, "d": m["d"]}
        if m["recommended"].get("is_actual") or sev == 0:
            good.append({**stamp, "move": _move(m["actual"])["text"]})
            continue
        cat, wrong, fix = classify(m, b)
        lessons.append({**stamp, "severity": m["verdict"], "category": cat, "what_happened": wrong, "do_instead": fix, "gap_hp": round(m["gap_hp"]),
                        "actual": _move(m["actual"])["text"], "better": _move(m["recommended"])["text"],
                        "board": {"your_elixir": round(b.my_elixir, 1), "opp_elixir": round(b.opp_elixir, 1), "threats": b.threat_names() or None,
                                  "your_push": b.push_names() or None, "double_elixir": b.double},
                        "confidence": "measured" if sev >= 2 else "unconfirmed"})
    lessons.sort(key=lambda x: (-SEVERITY[x["severity"]], -x["gap_hp"]))

    habits = collections.defaultdict(lambda: {"count": 0, "hp": 0, "examples": [], "ds": []})
    for L in lessons:
        h = habits[L["category"]]
        h["count"] += 1
        h["hp"] += L["gap_hp"] if L["confidence"] == "measured" else L["gap_hp"] // 2
        h["examples"].append(L["video_clock"] or L["clock"])
        h["ds"].append(L["d"])
    summ = a.get("summary") or {}
    leak = (summ.get("heuristic") or {}).get("seconds_at_full_elixir", 0.0)
    out_h = [{"habit": k, "advice": HABIT_ADVICE.get(k, ""), "times": v["count"], "hp_cost": v["hp"], "examples": v["examples"][:4], "moments": v["ds"][:4], "source": "measured"}
             for k, v in habits.items()]
    if leak >= 5 and "leaking elixir" not in habits:
        out_h.append({"habit": "leaking elixir", "advice": HABIT_ADVICE["leaking elixir"], "times": None, "hp_cost": None,
                      "examples": [], "moments": [], "source": "heuristic", "detail": f"{leak:.0f}s at full elixir in the reconstructed game"})
    out_h.sort(key=lambda h: -(h["hp_cost"] or 0))

    confirmed = [L for L in lessons if L["confidence"] == "measured"]
    fid = a.get("fidelity") or {}
    pol = summ.get("policy") or {}
    agree = (pol.get("same_card_as_engine_top1"), pol.get("decisions_with_play"))
    if confirmed:
        top = out_h[0]["habit"] if out_h else confirmed[0]["category"]
        headline = (f"{len(confirmed)} measured mistake{'s' if len(confirmed) != 1 else ''} cost about {sum(L['gap_hp'] for L in confirmed):,} tower HP. "
                    f"Biggest habit: {top}.")
    elif lessons:
        headline = f"No confirmed mistakes, but {len(lessons)} spot{'s' if len(lessons) != 1 else ''} worth checking (gaps too small or too noisy to confirm)."
    else:
        headline = "No measurable mistakes in the evaluated moments."
    strengths = []
    if good:
        strengths.append(f"{len(good)} of {len(moments)} critical moments matched or equalled the engine's best measured option.")
    if agree[1]:
        strengths.append(f"{agree[0]} of {agree[1]} plays used the card the engine ranked first (policy, not a measurement).")
    if leak < 3:
        strengths.append("Good elixir discipline: almost no time spent at full elixir.")
    caveats = []
    if video:
        caveats.append(VIDEO_NOTE)
        caveats += video.get("caveats", [])
    if fid.get("grade") != "exact":
        caveats.append(f"Reconstruction grade is '{fid.get('grade')}': the simulated game drifted from the real one, so later lessons are less reliable.")
    caveats.append("Measured = tower-HP swing over the next few seconds in the simulator, against an opponent who replays their recorded moves; not a win probability.")
    return {"headline": headline, "lessons": lessons, "habits": out_h[:5], "good_moments": good, "strengths": strengths, "caveats": caveats,
            "drill": _drill(out_h), "flip_x": _FLIP.get(), "version": 1}


def _drill(habits: list[dict]) -> str | None:
    if not habits:
        return None
    h = habits[0]["habit"]
    drills = {
        "attacking while under attack": "In your next 5 games, say \"defend first\" every time their unit crosses the bridge, and only play your win condition when your side is clear.",
        "overcommitting elixir": "Next 5 games: before each play, estimate their elixir. If they are ahead by 3 or more, play only defensively.",
        "playing too early": "Next 5 games: count to two before every defensive play and let the attacker walk further into your side.",
        "leaking elixir": "Next 5 games: whenever the bar reaches 9, play your cheapest card at the back immediately.",
        "late defence": "Next 5 games: place your defender as soon as the attacker reaches the bridge.",
        "wrong lane": "Next 5 games: before each attack, look at both enemy princess towers and go for the lower one.",
        "defensive placement": "Practise building and kiting pulls in a friendly battle or training camp.",
        "spell use": "Next 5 games: only cast spells that hit at least two units or finish a tower.",
        "over-defending": "Next 5 games: name the cheapest answer to each threat before you play.",
    }
    return drills.get(h, f"Focus on one thing for your next 5 games: {h}.")
