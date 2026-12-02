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

from ..cards import base_key, can_deploy_anywhere
from .events import Play, TimeMap, extract_plays, locate
from .frames import VideoError, probe
from .scan import PLAYERS, scan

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


def build_payload(plays: list[Play], decks: dict, tm: TimeMap, layout: dict, video_name: str, digest: str, level: int, notes: list[str]) -> dict:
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
        return {"tag": "you-bottom" if p == "bottom" else "opponent-top", "deck": [{"card_key": k, "level": level} for k in decks[p]],
                "tower_card": {"card_key": "tower-princess", "level": level}}

    caveats = [n for n in notes if "refined" not in n]  # calibration warnings only
    if tm.first_game > 3:
        caveats.append(f"The recording starts {tm.first_game:.0f}s into the battle: plays before that are missing, so the elixir and hand at the start are inferred.")
    caveats.append("The tower troop and card levels are not read from the video: both sides are simulated with Tower Princess and level "
                   f"{level} cards. If a player used Cannoneer, Dagger Duchess or Royal Chef, tower damage will differ.")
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
        "events": events,
        "replay": {"duration": {"timeline_seconds": round(tm.last_game, 2)}},
        "video": {"file": video_name, "sha1": digest, "anchors": [[round(a, 3), g] for a, g in tm.anchors], "first_game_s": tm.first_game,
                  "last_game_s": tm.last_game, "layout": layout, "skipped": skipped, "placement_guessed": guessed, "low_confidence": low,
                  "caveats": caveats, "detector_version": 1},
    }


def video_to_replay(path: Path, level: int = DEFAULT_LEVEL, fps: float = 10.0, progress: Callable[[str, float], None] | None = None) -> dict:
    prog = progress or (lambda *_: None)
    path = Path(path)
    info = probe(path)
    if info["height"] < info["width"]:
        raise VideoUnsupported("landscape video: record the phone screen in portrait (the game's own orientation)")
    if info["duration_s"] < 10:
        raise VideoUnsupported("video is shorter than 10 s; record a whole battle")
    sc = scan(path, info, fps=fps, progress=prog)
    readable = sum(c is not None for c in sc.clocks)
    if readable < 0.2 * max(1, len(sc.clocks)) or readable < 30:
        raise VideoUnsupported("the battle clock was not readable in this video. Supported: portrait recordings of a Clash Royale battle "
                               "(replay / spectator view) at 720p or better, without overlays covering the top-right clock.")
    for p in PLAYERS:
        if len(sc.decks.get(p, [])) < 8:
            who = "your" if p == "bottom" else "the opponent's"
            hint = (" This looks like a live-battle recording, which shows only your own hand: record the battle's replay instead "
                    "(Battle log > replay) so both hands are visible.") if p == "top" else ""
            raise VideoUnsupported(f"only {len(sc.decks.get(p, []))} of {who} 8 cards could be identified.{hint}")
    tm = TimeMap(sc)
    prog("detecting card plays", 0.76)
    plays = extract_plays(sc, tm)
    if not plays:
        raise VideoUnsupported("no card plays detected")
    for i, p in enumerate(plays):
        prog(f"locating placements ({i + 1}/{len(plays)})", 0.78 + 0.2 * i / len(plays))
        locate(path, sc.layout, tm, p)
    prog("building replay", 0.99)
    return build_payload(plays, sc.decks, tm, sc.layout.to_dict(), path.name, file_digest(path), level, sc.notes)
