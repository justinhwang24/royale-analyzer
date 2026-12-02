"""Screen recording -> royaleapi-battle-replay.v1 payload, so the normal analysis pipeline can review it.

Supported input: a portrait recording of a Clash Royale *replay or spectator view* (TV Royale, a replay from the battle
log, a clan-mate's battle), where both players' hands, the elixir bars and the battle clock are visible. Edited clips
(intro screens, sped-up parts) are fine; the clock is used for timing. A recording of your own live battle shows only your
hand, so the opponent's plays cannot be read; this is detected and reported instead of guessing.

Coordinates are written exactly like the IL_Replay_1115 dataset with data_i = 0 (the bottom player is 'team'):
grid_cell_floor = (column from the left of the screen, row counted up from the bottom player's back line).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

from ..cards import base_key, can_deploy_anywhere
from .events import Ability, Play, TimeMap, detect_abilities, enforce_cycle, extract_plays, locate
from .frames import VideoError, probe
from .scan import PLAYERS, calibrate_hud, scan
from .towers import read_levels, track_towers

DEFAULT_LEVEL = 15


class VideoUnsupported(VideoError):
    pass


def file_digest(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _coords(col: int, row: int) -> dict:
    nx, ny = col * 1000 + 500, row * 1000 + 500  # tile centre, team-at-bottom view
    return {"raw_royaleapi_units": {"x": nx, "y": 32000 - ny}, "native_world_units": {"x": nx, "y": ny},
            "grid_cell_floor": {"x": col, "y": row}, "subcell_offset_from_floor_center": {"x": 0.0, "y": 0.0}, "inside_18x32_arena": True}


def _fallback_cell(p: Play) -> tuple[int, int]:
    """Used only when no placement was found: the most common spot for the card type (behind your own towers)."""
    if p.card and can_deploy_anywhere(p.card):
        return (9, 22) if p.player == "bottom" else (9, 9)
    return (9, 2) if p.player == "bottom" else (8, 29)


def build_payload(plays: list[Play], decks: dict, tm: TimeMap, layout: dict, video_name: str, digest: str, level: int | dict, notes: list[str],
                  abilities: list[Ability] | None = None, level_read: dict | None = None) -> dict:
    """level: one level for both players, or {'bottom': n, 'top': n}; level_read: which of those came from the video."""
    levels = level if isinstance(level, dict) else {p: level for p in PLAYERS}
    level_read = level_read or {}
    side_of = {"bottom": "team", "top": "opponent"}
    deck_key = {p: {base_key(k): k for k in decks[p]} for p in PLAYERS}
    events, skipped, guessed, low = [], [], [], []
    for p in plays:
        if not p.card:
            skipped.append({"video_t": round(p.video_t, 2), "player": p.player, "reason": "card not identified"})
            continue
        key = deck_key[p.player].get(base_key(p.card))
        if key is None:
            skipped.append({"video_t": round(p.video_t, 2), "player": p.player, "card": p.card, "reason": "card not in the detected deck"})
            continue
        cell = p.cell
        if cell is None:
            cell = _fallback_cell(p)
            guessed.append({"video_t": round(p.video_t, 2), "player": p.player, "card": key})
        if p.confidence < 0.8 or p.placement_conf < 0.3:
            low.append({"video_t": round(p.video_t, 2), "player": p.player, "card": key, "card_conf": p.confidence, "placement_conf": p.placement_conf})
        tick = max(1, int(round(p.game_s * 20)))
        s = side_of[p.player]
        events.append({"source_index": len(events), "replay_tick_20hz": tick, "time_seconds": round(tick / 20, 2), "side": s, "kind": "play_card",
                       "source_fields": {"data_x": _coords(*cell)["raw_royaleapi_units"]["x"], "data_y": _coords(*cell)["raw_royaleapi_units"]["y"],
                                         "data_c": key, "data_t": tick, "data_i": 0, "data_s": s[0]},
                       "card_key": key, "form_at_play": "unknown", "coordinates": _coords(*cell),
                       "video": {"t": round(p.video_t, 2), "card_confidence": p.confidence, "placement_confidence": p.placement_conf,
                                 "placement": p.placement_how or "fallback", "evidence": p.evidence}})
    for a in abilities or []:
        tick = max(1, int(round(a.game_s * 20)))
        s = side_of[a.player]
        events.append({"source_index": len(events), "replay_tick_20hz": tick, "time_seconds": round(tick / 20, 2), "side": s, "kind": "activate_ability",
                       "source_fields": {"data_x": None, "data_y": None, "data_c": "_invalid", "data_t": tick, "data_i": 0, "data_s": s[0]},
                       "ability_source_candidates": list(a.cards), "ability_source_authoritative": True,
                       "video": {"t": round(a.video_t, 2), "elixir_drop": a.drop,
                                 "evidence": [f"elixir fell by {a.drop:.1f} with no card played: ability of {' / '.join(a.cards)}"]}})
    # strictly increasing ticks per side are not required, but two plays of one side on the same tick are impossible
    seen = set()
    for e in events:
        while (e["side"], e["replay_tick_20hz"]) in seen:
            e["replay_tick_20hz"] += 1
            e["source_fields"]["data_t"] = e["replay_tick_20hz"]
        seen.add((e["side"], e["replay_tick_20hz"]))
    events.sort(key=lambda e: (e["replay_tick_20hz"], e["source_index"]))
    for i, e in enumerate(events):
        e["source_index"] = i

    def player(p: str) -> dict:
        lv = levels[p]
        return {"tag": "you-bottom" if p == "bottom" else "opponent-top", "deck": [{"card_key": k, "level": lv} for k in decks[p]],
                "tower_card": {"card_key": "tower-princess", "level": lv}}

    internal = ("refined", "HUD offset", "no letterbox")  # calibration details that worked; not something to warn about
    caveats = [n for n in notes if not any(k in n for k in internal)]
    if tm.first_game > 3:
        caveats.append(f"The recording starts {tm.first_game:.0f}s into the battle: plays before that are missing, so the elixir and hand at the start are inferred.")
    read = [p for p in PLAYERS if level_read.get(p)]
    if len(read) == 2:
        caveats.append(f"Levels read from the Princess Towers' hit points: bottom player {levels['bottom']}, top player {levels['top']}. "
                       "Every card is simulated at its player's tower level, so cards that are under-levelled in reality will hit a little harder here.")
    else:
        miss = " and ".join("your" if p == "bottom" else "the opponent's" for p in PLAYERS if p not in read)
        caveats.append(f"The tower level for {miss} side could not be read, so it is simulated at level "
                       f"{' / '.join(str(levels[p]) for p in PLAYERS if p not in read)}.")
    caveats.append("The tower troop is not read from the video: both sides are simulated with Tower Princess. If a player used Cannoneer, "
                   "Dagger Duchess or Royal Chef, tower damage will differ.")
    n_ab = len(abilities or [])
    caveats.append(f"Hero and champion abilities are inferred from elixir the bar shows being spent without a card play ({n_ab} found); "
                   "an ability press the bar doesn't show clearly is missing.")
    caveats.append("The final result is not read from the video, so the crown comparison in the reconstruction report is not meaningful.")
    if guessed:
        caveats.append(f"{len(guessed)} play(s) had no detectable placement and were put at a default spot.")
    if tm.jumps:
        caveats.append(f"The clip skips game time in {len(tm.jumps)} place(s); plays inside the skipped parts are missing.")
    tag = digest[:32]  # the replay adapter accepts 32-hex anonymised tags
    return {
        "schema_version": "royaleapi-battle-replay.v1",
        "source": {"replay_tag": tag, "origin": "screen-recording", "file": video_name, "anonymized": True},
        "battle": {"team": {"crowns": 0, "players": [player("bottom")]}, "opponent": {"crowns": 0, "players": [player("top")]}, "result": None},
        "levels": {"bottom": levels["bottom"], "top": levels["top"], "read_from_video": {p: bool(level_read.get(p)) for p in PLAYERS}},
        "events": events,
        "replay": {"duration": {"timeline_seconds": round(tm.last_game, 2)}},
        "video": {"file": video_name, "sha1": digest, "anchors": [[round(a, 3), g] for a, g in tm.anchors], "first_game_s": tm.first_game,
                  "last_game_s": tm.last_game, "layout": layout, "skipped": skipped, "placement_guessed": guessed, "low_confidence": low,
                  "caveats": caveats, "detector_version": 1},
    }


LIVE_MSG = ("this is a live-battle recording. It only shows your own hand, so your opponent's plays can't be read from it. "
            "Open the same battle in Battle log > \u25b6 (replay), screen-record the replay, and review that recording instead: it shows both hands.")


def _omitted(decks: dict) -> dict:
    """Cards the game never deals into the opening hand, per the engine's card data (empty if it is unavailable)."""
    try:
        from ..engine import simcompat  # noqa: PLC0415

        simcompat.prefer_vendored_path()
        from native_runner.royaleapi_replay import resolve_native_card  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for p, deck in decks.items():
        s = set()
        for k in deck:
            try:
                if resolve_native_card(base_key(k)).omit_from_starting_hand:
                    s.add(base_key(k))
            except Exception:  # noqa: BLE001
                pass
        out[p] = s
    return out


NO_CLOCK_MSG = ("the battle clock wasn't found in this video. Supported: portrait recordings of a Clash Royale battle replay "
                "(Battle log > replay, or TV Royale) at 720p or better, with the top-right clock visible.")


def _ability_cards(decks: dict) -> dict:
    """Deck cards with a player-triggered ability: heroes (*-hero) and champions, per the replay adapter's binding table."""
    try:
        from ..engine import simcompat  # noqa: PLC0415

        simcompat.prefer_vendored_path()
        from native_runner.normal_form_evidence import NATIVE_CHAMPION_ABILITY_BINDINGS  # noqa: PLC0415
        from native_runner.royaleapi_replay import resolve_native_card  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {p: [k for k in d if k.endswith("-hero")] for p, d in decks.items()}
    out = {}
    for p, deck in decks.items():
        keys = []
        for k in deck:
            try:
                if k.endswith("-hero") or resolve_native_card(base_key(k)).card_id in NATIVE_CHAMPION_ABILITY_BINDINGS:
                    keys.append(k)
            except Exception:  # noqa: BLE001
                pass
        out[p] = keys
    return out


def video_to_replay(path: Path, level: int | None = None, fps: float = 10.0, progress: Callable[[str, float], None] | None = None) -> dict:
    """level: force one card level for both players; None reads each player's level from their towers."""
    prog = progress or (lambda *_: None)
    path = Path(path)
    info = probe(path)
    if info["height"] < info["width"]:
        raise VideoUnsupported("landscape video: record the phone screen in portrait (the game's own orientation)")
    if info["duration_s"] < 10:
        raise VideoUnsupported("video is shorter than 10 s; record a whole battle")
    prog("checking the recording", 0.0)
    hud = calibrate_hud(path, info)
    if hud.kind == "live":
        raise VideoUnsupported(LIVE_MSG)
    if hud.kind == "unknown":
        raise VideoUnsupported(NO_CLOCK_MSG)
    sc = scan(path, info, fps=fps, progress=prog, hud=hud)
    readable = sum(c is not None for c in sc.clocks)
    if readable < 0.2 * max(1, len(sc.clocks)) or readable < 30:
        raise VideoUnsupported(NO_CLOCK_MSG)
    for p in PLAYERS:
        if len(sc.decks.get(p, [])) < 8:
            who = "your" if p == "bottom" else "the opponent's"
            hint = (" This looks like a live-battle recording, which shows only your own hand: record the battle's replay instead "
                    "(Battle log > replay) so both hands are visible.") if p == "top" else ""
            raise VideoUnsupported(f"only {len(sc.decks.get(p, []))} of {who} 8 cards could be identified.{hint}")
    tm = TimeMap(sc)
    prog("detecting card plays", 0.76)
    plays = extract_plays(sc, tm)
    plays, cyc_notes = enforce_cycle(plays, sc.decks, _omitted(sc.decks))
    sc.notes += cyc_notes
    if not plays:
        raise VideoUnsupported("no card plays detected")
    abilities = detect_abilities(sc, tm, plays, _ability_cards(sc.decks))
    if level is None:
        prog("reading tower levels", 0.77)
        start = next((t for t, c in zip(sc.times, sc.clocks) if c is not None), 0.0)
        got = read_levels(path, sc.layout, start)
        read = {p: got.get(p) is not None for p in PLAYERS}
        known = [v for v in got.values() if v is not None]
        # a side that couldn't be read takes the other side's level (matchmaking pairs similar levels), else the default
        levels = {p: got.get(p) or (known[0] if known else DEFAULT_LEVEL) for p in PLAYERS}
    else:
        levels, read = {p: level for p in PLAYERS}, {}
    prog("reading tower hit points", 0.775)
    step = 3.0  # real tower HP every few seconds: the replay is checked against it to see where the simulation drifts
    g_times = [g for g in np.arange(tm.first_game + 1.0, tm.last_game, step)]
    towers = track_towers(path, sc.layout, [(tm.video(g), g) for g in g_times], levels)
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from .scan import workers  # noqa: PLC0415

    with ThreadPoolExecutor(workers()) as ex:  # each locate decodes ~1 s of video in its own ffmpeg process
        for i, _ in enumerate(ex.map(lambda q: locate(path, sc.layout, tm, q), plays)):
            prog(f"locating placements ({i + 1}/{len(plays)})", 0.78 + 0.2 * (i + 1) / len(plays))
    prog("building replay", 0.99)
    out = build_payload(plays, sc.decks, tm, sc.layout.to_dict(), path.name, file_digest(path), levels, sc.notes, abilities, read)
    out["video"]["tower_hp"] = towers
    return out
