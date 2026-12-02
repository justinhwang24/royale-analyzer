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


def test_hud_offsets_move_the_top_hud_and_bottom_hand():
    lay, moved = Layout(884, 1920, 0.0, 884.0), Layout(884, 1920, 0.0, 884.0, top_dy=52.0, bottom_dy=-20.0)
    d = 52.0 * lay.s
    assert moved.clock_box()[1] - lay.clock_box()[1] == pytest.approx(d, abs=1)
    assert moved.slot_box("top", 2)[1] - lay.slot_box("top", 2)[1] == pytest.approx(d)
    assert moved.slot_box("top", "next")[1] - lay.slot_box("top", "next")[1] == pytest.approx(d)
    assert moved.slot_box("bottom", 0)[1] - lay.slot_box("bottom", 0)[1] == pytest.approx(-20.0 * lay.s)
    assert moved.slot_box("top", 0)[0] == lay.slot_box("top", 0)[0]  # x never moves
    half = moved.scaled(0.5)
    assert half.slot_box("top", 1)[1] == pytest.approx(moved.slot_box("top", 1)[1] / 2)  # offsets survive scaling
    assert moved.to_dict()["hud_offsets_ref_px"] == [52.0, -20.0]


@pytest.mark.skipif(not os.environ.get("RFA_VIDEO_TESTS") or not (ROOT / "data/videos/clash-royale.mp4").exists(),
                    reason="set RFA_VIDEO_TESTS=1 and put the sample recording at data/videos/clash-royale.mp4")
def test_replay_recording_is_not_mistaken_for_a_live_battle():
    from rfa.video.frames import probe
    from rfa.video.scan import calibrate_hud

    p = ROOT / "data/videos/clash-royale.mp4"
    h = calibrate_hud(p, probe(p))
    assert h.kind == "replay" and (h.x0, h.pw) == (97.0, 886.0) and abs(h.top_dy) <= 8


def test_cycle_check_matches_the_deal_model():
    from rfa.video.events import cycle_feasible

    seq = DECK_B[:4] + DECK_B[4:] + DECK_B[:2]  # every card once, then the first two come back round
    assert cycle_feasible(seq, DECK_B)
    assert not cycle_feasible(["knight", "archers", "knight"], DECK_B)  # replayed before 4 others
    assert not cycle_feasible(["giant"], DECK_B)  # not in the deck
    assert cycle_feasible(["knight-ev1", "archers"], DECK_B)  # forms count as the same card
    assert not cycle_feasible(["knight"], DECK_B, frozenset({"knight"}))  # never in the opening hand


def test_enforce_cycle_prefers_the_hand_slot_reading_and_drops_only_unseen_plays():
    from rfa.video.events import enforce_cycle

    def P(card, t, conf=1.0, alt=None, hidden=False):
        return Play("bottom", card, t, t, conf, [], alt=alt, hidden=hidden)

    seq = ["knight", "archers", "fireball", "hog-rider"]
    plays = [P(c, i) for i, c in enumerate(seq)]
    plays.append(P("knight", 4, 0.5, alt="skeletons"))  # knight can't be back after only 3 other plays
    plays.append(P("archers", 5, 0.6, hidden=True))  # inferred-only, and archers isn't back yet either
    out, notes = enforce_cycle(plays, {"bottom": DECK_B, "top": DECK_T})
    assert [q.card for q in out] == seq + ["skeletons"] and notes and "corrected" in notes[0]
    assert "hand-slot reading" in out[-1].evidence[-1] and out[-1].confidence == 0.5
    ok = [P(c, i) for i, c in enumerate(seq)]
    assert enforce_cycle(ok, {"bottom": DECK_B})[0] == ok  # untouched when already consistent


def test_hand_readings_survive_short_clock_dropouts_but_not_menus():
    from types import SimpleNamespace

    from rfa.video.scan import _blank_outside_battle

    ck = object()
    clocks = [None, ck, None, None, ck] + [None] * 50 + [ck, None]  # 0.2 s dropout, then a 5 s menu, then the end
    sc = SimpleNamespace(clocks=clocks, times=[i / 10 for i in range(len(clocks))],
                         hands={"bottom": {0: [("knight", 0.9)] * len(clocks)}})
    _blank_outside_battle(sc, max_gap_s=4.0)
    got = [k for k, _ in sc.hands["bottom"][0]]
    assert got[:5] == [None, "knight", "knight", "knight", "knight"]
    assert set(got[5:55]) == {None} and got[55] == "knight" and got[56] is None


def test_elixir_drops_finds_spends_and_ignores_glitches():
    from rfa.video.events import elixir_drops

    T = [i / 10 for i in range(100)]
    E = [min(10.0, 4 + t / 2.8) for t in T]  # regenerating
    for i in range(40, 100):
        E[i] -= 3  # a 3-elixir play at t=4.0
    for i in range(70, 100):
        E[i] -= 1  # 1-elixir spend at t=7.0
    E[20] = 0.5  # one-frame glitch ("Elixir bank is full" text over the bar)
    E[55] = None  # unreadable frame
    got = elixir_drops(T, E)
    assert [round(t) for t, _ in got] == [4, 7]
    assert abs(got[0][1] - 3) < 0.3 and abs(got[1][1] - 1) < 0.3


def test_abilities_need_an_unexplained_drop_and_the_unit_on_the_field():
    from types import SimpleNamespace

    from rfa.video.events import detect_abilities

    T = [i / 10 for i in range(200)]
    E = [5.0] * 200
    for i in range(50, 200):
        E[i] -= 4  # t=5.0: Archer Queen played (explained by the play)
    for i in range(100, 200):
        E[i] -= 1  # t=10.0: nothing played, hand unchanged -> ability
    hands = {s: [("knight", 0.9)] * 200 for s in (0, 1, 2, 3)}
    sc = SimpleNamespace(times=T, elixir={"bottom": E, "top": [None] * 200}, hands={"bottom": hands, "top": hands})
    tm = SimpleNamespace(game=lambda t: t + 2)
    q = Play("bottom", "archer-queen", 5.0, 7.0, 1.0)
    got = detect_abilities(sc, tm, [q], {"bottom": ["archer-queen"]})
    assert [(a.player, round(a.video_t), a.cards) for a in got] == [("bottom", 10, ["archer-queen"])]
    assert detect_abilities(sc, tm, [], {"bottom": ["archer-queen"]}) == []  # never played: not on the field
    assert detect_abilities(sc, tm, [q], {"bottom": []}) == []  # no ability card in the deck


def test_elixir_bar_reading():
    import numpy as np

    from rfa.video.layout import Layout
    from rfa.video.scan import read_elixir

    lay = Layout(886, 1920, 0.0, 886.0)
    y, x0, x1 = lay.elixir_row("bottom")
    f = np.zeros((1920, 886, 3), np.uint8)
    f[:, :] = (105, 60, 41)  # BGR dark blue track
    full = int(x0 + 0.62 * (x1 - x0))
    f[y - 3:y + 4, int(x0):full] = (233, 49, 227)  # magenta fill: 6.2 elixir
    f[y - 3:y + 4, full:full + 20] = (147, 90, 90)  # lavender part-filled segment
    v = read_elixir(f, lay, "bottom")
    assert v is not None and abs(v - (6.2 + 20 * 10 / (x1 - x0))) < 0.15
    f[y - 3:y + 4, :] = (105, 60, 41)
    assert read_elixir(f, lay, "bottom") == 0.0


def test_payload_carries_levels_and_ability_events():
    from types import SimpleNamespace

    from rfa.video.events import Ability
    from rfa.video.pipeline import build_payload

    tm = SimpleNamespace(first_game=0.0, last_game=60.0, jumps=[], anchors=[(0.0, 0.0), (60.0, 60.0)])
    plays = [Play("bottom", "knight", 5.0, 5.0, 1.0, cell=(9, 10), placement_conf=0.9, placement_how="x")]
    ab = [Ability("top", 20.0, 20.0, ["mini-pekka-hero"], 1.0)]
    p = build_payload(plays, {"bottom": DECK_B, "top": DECK_T}, tm, {}, "v.mp4", "ab" * 20, {"bottom": 11, "top": 12}, [], ab,
                      {"bottom": True, "top": True})
    assert {d["level"] for d in p["battle"]["team"]["players"][0]["deck"]} == {11}
    assert p["battle"]["opponent"]["players"][0]["tower_card"]["level"] == 12
    e = next(e for e in p["events"] if e["kind"] == "activate_ability")
    assert e["side"] == "opponent" and e["ability_source_candidates"] == ["mini-pekka-hero"] and e["replay_tick_20hz"] == 400
    assert any("Levels read" in c for c in p["video"]["caveats"])


def test_video_sync_finds_where_the_simulation_leaves_the_recording():
    from rfa.engine.reconstruct import video_sync

    def frame(tick, my_right):  # reviewed = bottom player, mirrored sim: screen right = sim x < 9
        return {"tick": tick, "ents": [{"k": 3, "t": 0, "x": 3.5, "y": 6.5, "hp": my_right}, {"k": 3, "t": 0, "x": 14.5, "y": 6.5, "hp": 3052},
                                       {"k": 3, "t": 1, "x": 3.5, "y": 25.5, "hp": 3052}, {"k": 3, "t": 1, "x": 14.5, "y": 25.5, "hp": 3052}]}

    frames = [frame(t, 3052 if t < 800 else 2000) for t in range(0, 1400, 10)]
    real = [[g, {"bottom": {"king": None, "left": 3052, "right": 3052}, "top": {"king": None, "left": 3052, "right": 3052}}] for g in range(5, 70, 5)]
    real[3][1]["top"]["left"] = 1000  # one misread label must not count
    vs = video_sync({"video": {"tower_hp": real}}, frames, 0, True)
    assert vs["diverged_at_s"] == 40 and vs["matched_until_s"] == 35
    assert vs["first_difference"] == {"tower": "your right", "real_hp": 3052, "sim_hp": 2000}
    assert video_sync({}, frames, 0, True) is None


def test_tower_forcing_uses_only_readings_a_neighbour_confirms():
    from rfa.engine.reconstruct import steady_tower_readings, sync_from_corrections

    real = [[g, {"bottom": {"king": None, "left": 3052, "right": 3052}, "top": {"left": 3052, "right": hp}}]
            for g, hp in ((3, 3052), (6, 1200), (9, 3052), (12, 2500), (15, 2480))]
    f = steady_tower_readings(real)
    assert f[60]["bottom"] == {"left": 3052, "right": 3052} and "king" not in f[60]["bottom"]
    assert "right" not in f[120]["top"]  # the lone 1200 is a misread
    assert f[240]["top"]["right"] == 2500 and f[300]["top"]["right"] == 2480
    log = [{"tick": 400, "tower": "opponent right", "sim_hp": 2900, "real_hp": 3052},
           {"tick": 800, "tower": "your left", "sim_hp": 100, "real_hp": 900}]
    vs = sync_from_corrections(log, 5)
    assert vs["diverged_at_s"] == 40 and vs["corrections"] == 2 and vs["first_difference"]["tower"] == "your left"
    assert sync_from_corrections(log[:1], 5)["diverged_at_s"] is None
