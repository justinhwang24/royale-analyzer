"""Video reader: synthetic hand timelines (cycle logic, timing), layout geometry, payload validity; optional real-video run."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from rfa.engine.reconstruct import validate_payload
from rfa.video.clock import ClockRead
from rfa.video.events import Play, TimeMap, decode_cycle, extract_plays, runs
from rfa.video.layout import Layout
from rfa.video.pipeline import build_payload
from rfa.video.scan import Scan

ROOT = Path(__file__).resolve().parents[2]
DECK_B = ["knight", "archers", "fireball", "hog-rider", "the-log", "skeletons", "cannon", "musketeer"]
DECK_T = ["giant", "witch", "zap", "minions", "valkyrie", "bats", "tesla", "arrows"]


def simulate_hands(deck, plays_at, n_frames, fps=10.0, hide_next=()):
    """Clash Royale cycle: hand = deck[:4], next = deck[4], queue = deck[5:]. plays_at: {frame: slot}."""
    hand, queue = list(deck[:4]), list(deck[4:])
    slots = {s: [] for s in (0, 1, 2, 3, "next")}
    played = []
    for i in range(n_frames):
        if i in plays_at:
            s = plays_at[i]
            c = hand[s]
            played.append((i / fps, c))
            hand[s] = queue.pop(0)
            queue.append(c)
        for s in range(4):
            slots[s].append((hand[s], 0.9))
        slots["next"].append((None, 0.0) if any(a <= i < b for a, b in hide_next) else (queue[0], 0.9))
    return slots, played


def make_scan(n=600, fps=10.0, plays_b=None, plays_t=None, hide_next_b=()):
    lay = Layout(1080, 1920, 97, 886)
    sc = Scan(lay, fps)
    sc.times = [i / fps for i in range(n)]
    sc.clocks = [ClockRead(180 - int(i / fps), False, 1.0) for i in range(n)]  # real-time playback from 0:00
    hb, pb = simulate_hands(DECK_B, plays_b or {}, n, fps, hide_next_b)
    ht, pt = simulate_hands(DECK_T, plays_t or {}, n, fps)
    sc.hands = {"bottom": hb, "top": ht}
    sc.decks = {"bottom": DECK_B, "top": DECK_T}
    return sc, pb, pt


def test_time_map_follows_clock_and_speedups():
    sc, _, _ = make_scan(n=300)
    tm = TimeMap(sc)
    assert abs(tm.game(12.0) - 12.0) < 0.15
    assert abs(tm.video(tm.game(17.3)) - 17.3) < 1e-6
    # a 2x sped-up clip: game time runs twice as fast
    sc.clocks = [ClockRead(180 - int(2 * i / sc.fps), False, 1.0) for i in range(300)]
    tm = TimeMap(sc)
    assert abs(tm.game(10.0) - 20.0) < 0.3 and abs(tm.speed(10.0) - 2.0) < 0.2 and not tm.jumps


def test_plays_cards_and_times_from_hand_timeline():
    pb = {50: 0, 80: 2, 120: 1, 160: 3, 200: 0, 240: 1, 300: 2}
    pt = {60: 1, 140: 0, 220: 3, 280: 2}
    sc, want_b, want_t = make_scan(plays_b=pb, plays_t=pt)
    got = extract_plays(sc, TimeMap(sc))
    gb = [(round(p.video_t, 1), p.card) for p in got if p.player == "bottom"]
    gt = [(round(p.video_t, 1), p.card) for p in got if p.player == "top"]
    assert [c for _, c in gb] == [c for _, c in want_b] and [c for _, c in gt] == [c for _, c in want_t]
    assert all(abs(a[0] - b[0]) <= 0.15 for a, b in zip(gb, want_b))
    bottom = [p for p in got if p.player == "bottom"]
    assert all(p.confidence == 1.0 for p in bottom[:-3])  # hand slot and cycle agree wherever the cycle can be checked


def test_cycle_repairs_a_play_whose_next_card_was_never_readable():
    pb = {50: 0, 80: 2, 120: 1, 125: 3, 200: 0, 240: 1, 300: 2, 340: 0}  # plays at 12.0 s and 12.5 s, "next" hidden 11.9-13.5 s
    sc, want, _ = make_scan(plays_b=pb, hide_next_b=[(119, 135)])
    from rfa.video.events import _slot_leaves

    T = sc.times
    nxt = runs(sc.hands["bottom"]["next"], T)
    seq = decode_cycle(nxt, T, _slot_leaves({s: runs(sc.hands["bottom"][s], T) for s in range(4)}, T))
    assert len(seq) == len(pb) and sum(e["hidden"] for e in seq) == 1
    got = [p.card for p in extract_plays(sc, TimeMap(sc)) if p.player == "bottom"]
    assert got == [c for _, c in want]


def test_layout_tile_roundtrip_and_scaling():
    lay = Layout(1080, 1920, 97, 886)
    for tx, ty in ((0, 0), (9, 16), (17.5, 31.5)):
        assert np.allclose(lay.to_tile(*lay.to_px(tx, ty)), (tx, ty))
    half = lay.scaled(0.5)
    assert np.allclose(half.to_px(9, 16), np.array(lay.to_px(9, 16)) / 2)
    assert lay.slot_box("bottom", 0)[1] > 1600 and lay.slot_box("top", 0)[1] < 200


def _plays():
    return [Play("bottom", "hog-rider", 5.0, 9.0, 1.0, cell=(14, 14), placement_conf=0.9, placement_how="new unit + deploy marker"),
            Play("top", "zap", 6.0, 10.0, 1.0, cell=(13, 13), placement_conf=0.8, placement_how="spell effect"),
            Play("bottom", "the-log", 7.0, 10.0, 0.6, cell=None)]


def test_payload_matches_replay_schema_and_dataset_coordinates():
    sc, _, _ = make_scan(n=100)
    p = build_payload(_plays(), {"bottom": DECK_B, "top": DECK_T}, TimeMap(sc), sc.layout.to_dict(), "x.mp4", "ab" * 20, 15, [])
    validate_payload(p)
    assert p["source"]["replay_tag"] == "ab" * 16 and p["battle"]["team"]["players"][0]["deck"][0] == {"card_key": "knight", "level": 15}
    e = p["events"][0]
    assert e["side"] == "team" and e["source_fields"]["data_i"] == 0
    assert e["coordinates"]["grid_cell_floor"] == {"x": 14, "y": 14} and e["coordinates"]["raw_royaleapi_units"] == {"x": 14500, "y": 17500}
    ticks = [(x["side"], x["replay_tick_20hz"]) for x in p["events"]]
    assert len(set(ticks)) == len(ticks)  # two plays of one side never share a tick
    assert p["video"]["placement_guessed"] and p["video"]["low_confidence"]


@pytest.mark.engine
def test_payload_is_accepted_by_the_replay_parser():
    from rfa.engine.reconstruct import reconstruct

    sc, _, _ = make_scan(n=100)
    plays = [Play("bottom", "knight", 5.0, 9.0, 1.0, cell=(4, 10)), Play("top", "giant", 6.0, 12.0, 1.0, cell=(14, 24)),
             Play("bottom", "archers", 9.0, 15.0, 1.0, cell=(3, 7))]
    p = build_payload(plays, {"bottom": DECK_B, "top": DECK_T}, TimeMap(sc), sc.layout.to_dict(), "x.mp4", "cd" * 20, 11, [])
    rec = reconstruct(json.dumps(p), 0)
    assert rec.fidelity["plays_reproduced"][0] == 2 and rec.fidelity["plays_reproduced"][1] == 1


@pytest.mark.skipif(not os.environ.get("RFA_VIDEO_TESTS") or not (ROOT / "data/videos/clash-royale.mp4").exists(),
                    reason="set RFA_VIDEO_TESTS=1 and put the sample recording at data/videos/clash-royale.mp4 (takes ~4 min)")
def test_real_recording():
    from rfa.video.pipeline import video_to_replay

    p = video_to_replay(ROOT / "data/videos/clash-royale.mp4")
    decks = [{c["card_key"] for c in p["battle"][s]["players"][0]["deck"]} for s in ("team", "opponent")]
    assert {"royal-hogs", "earthquake", "the-log", "archer-queen"} <= {k.removesuffix("-ev1") for k in decks[0]}
    assert {"pekka", "hog-rider", "electro-wizard", "tesla"} <= {k.removesuffix("-ev1").removesuffix("-hero") for k in decks[1]}
    sides = [e["side"] for e in p["events"]]
    assert sides.count("team") >= 30 and sides.count("opponent") >= 16
