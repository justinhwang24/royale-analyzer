"""Local coach on hand-built analyses; random-sample import and the new API endpoints."""
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rfa.coach import classify, coach, Board, key_of, role
from rfa.db import DB
from rfa.replays import import_random_sample

FIX = Path(__file__).parent / "fixtures"


def frame(tick, mine=(), theirs=(), my_e=5.0, opp_e=5.0):
    ent = lambda t, n, x, y: {"id": 0, "t": t, "k": 1, "n": n, "c": n, "x": x, "y": y, "hp": 500, "mhp": 500, "f": 0}
    return {"tick": tick, "ents": [ent(0, *m) for m in mine] + [ent(1, *o) for o in theirs], "spells": [], "ot": False,
            "p": [{"elixir": my_e, "towers": [4824, 3052, 3052]}, {"elixir": opp_e, "towers": [4824, 3052, 3052]}]}


def alt(kind, card=None, cell=None, actual=False):
    return {"id": "x", "label": "", "type": kind, "card": card, "cell": cell, "slot": 0, "is_actual": actual, "policy_prob": 0.1,
            "measured": {"mean": 0, "n": 4}}


def moment(d, actual, rec, verdict="mistake", gap=600):
    return {"d": d, "land": d + 20, "t": (d + 20) / 20, "actual": actual, "recommended": rec, "verdict": verdict, "gap_hp": gap}


def analysis(moments, frames):
    return {"moments": moments, "frames": frames, "fidelity": {"grade": "exact"},
            "summary": {"heuristic": {"seconds_at_full_elixir": 12.0}, "policy": {"same_card_as_engine_top1": 5, "decisions_with_play": 20}}}


def test_names_and_roles():
    assert key_of("HogRider") == "hog-rider" and key_of("Log") == "the-log" and role("HogRider") == "win condition" and role("Zap") == "small spell"


def test_attacking_while_under_attack_and_wrong_lane():
    fr = [frame(400, theirs=[("Giant", 3.5, 10.0)], my_e=6, opp_e=2)]
    a = analysis([moment(400, alt("card", "HogRider", [15, 16], True), alt("card", "Knight", [3, 8])),
                  moment(400, alt("card", "Knight", [15, 9], True), alt("card", "Knight", [3, 9]), "blunder", 1200)], fr)
    c = coach(a)
    cats = [L["category"] for L in c["lessons"]]
    assert cats[0] == "wrong lane" and "attacking while under attack" in cats  # blunder sorted first
    assert "Giant" in c["lessons"][0]["what_happened"] and c["habits"][0]["hp_cost"] == 1200
    assert any(h["habit"] == "leaking elixir" and h["source"] == "heuristic" for h in c["habits"])
    assert c["drill"] and "measured mistake" in c["headline"]


def test_unconfirmed_and_good_moments():
    a = analysis([moment(100, alt("wait", actual=True), alt("card", "Knight", [9, 5]), "inaccuracy_unconfirmed", 250),
                  moment(300, alt("card", "Knight", [9, 5], True), alt("card", "Knight", [9, 5], True), "no_clear_difference", 0)],
                 [frame(100, my_e=9.6), frame(300)])
    c = coach(a, {"anchors": [[0.0, 0.0], [10.0, 20.0]], "caveats": ["x"]})
    assert c["lessons"][0]["category"] == "leaking elixir" and c["lessons"][0]["confidence"] == "unconfirmed"
    assert c["lessons"][0]["video_clock"] == "0:03"  # game 6.0 s -> video 3.0 s on a 2x clip
    assert len(c["good_moments"]) == 1 and "No confirmed mistakes" in c["headline"] and "x" in c["caveats"]


def test_classify_defensive_placement():
    m = moment(200, alt("card", "Cannon", [4, 4], True), alt("card", "Cannon", [8, 7]))
    b = Board(analysis([], [frame(200, theirs=[("HogRider", 4.0, 14.0)])]), 200)
    assert classify(m, b)[0] == "defensive placement"


def _shard(tmp: Path, payloads: list[str]) -> Path:
    d = tmp / "datasets" / "x"
    d.mkdir(parents=True)
    pq.write_table(pa.table({"payload_json": payloads}), d / "part-0.parquet", row_group_size=2)
    return d / "part-0.parquet"


def test_random_sample_skips_unsimulatable_and_picks_the_loser(tmp_path, good_replay, tower_troop_replay):
    _shard(tmp_path, [tower_troop_replay, good_replay, "not json"])
    db = DB(":memory:")
    for seed in range(5):
        r = import_random_sample(db, tmp_path, random.Random(seed))
        p = json.loads(good_replay)
        assert r["summary"]["decks"][0] == [c["card_key"] for c in p["battle"]["team"]["players"][0]["deck"]]
        assert r["side"] == (0 if p["battle"]["result"] == "defeat" else 1)


def test_api_video_and_sample_endpoints(tmp_path, monkeypatch, good_replay):
    import rfa.main as main
    from fastapi.testclient import TestClient
    from rfa.config import Settings

    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    _shard(tmp_path, [good_replay])
    cfg = Settings("", "https://api.test/v1", "#2VP922YLP", Path("/nonexistent.pt"), "cpu", Path(":memory:"), "", "")
    c = TestClient(main.create_app(cfg, DB(":memory:")))
    assert c.get("/api/videos").json() == []
    assert c.post("/api/videos/upload?name=../evil.mp4", content=b"x").status_code == 400
    assert c.post("/api/videos/upload?name=game.txt", content=b"x").status_code == 400
    r = c.post("/api/videos/upload?name=my game.mp4", content=b"\x00" * 1000)
    assert r.status_code == 200 and c.get("/api/videos").json()[0]["name"] == "my game.mp4"
    assert c.post("/api/videos/review", json={"name": "missing.mp4"}).status_code == 404
    assert c.get("/api/health").json()["capabilities"]["sample_gameplay"] is True
    s = c.post("/api/sample/review", json={"seed": 1}).json()
    assert s["replay_id"] and s["job"] and s["side"] in (0, 1)
    assert c.get(f"/api/replays/{s['replay_id']}/coach?side={s['side']}").status_code in (200, 404)


def test_video_report_endpoints_and_screen_flip(tmp_path, monkeypatch):
    """The report can stream the original recording, exposes its screen geometry, and reports lanes as seen on screen."""
    import rfa.main as main
    from fastapi.testclient import TestClient
    from rfa.config import Settings
    from rfa.engine import analyze as analyze_mod

    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "game.mp4").write_bytes(bytes(range(256)) * 40)
    layout = {"width": 1080, "height": 1920, "panel_x0": 97.0, "panel_width": 886.0, "tile_px": [43.8, 35.4], "arena_origin_px": [146.8, 1572.1]}
    payload = {"battle": {}, "events": [], "video": {"file": "game.mp4", "anchors": [[0.0, 0.0], [10.0, 20.0]], "layout": layout, "caveats": []}}
    db = DB(":memory:")
    vid, _ = db.save_replay("ab" * 16, "video:game.mp4", json.dumps(payload), {})
    other, _ = db.save_replay("cd" * 16, "sample:x.parquet", json.dumps({"battle": {}, "events": []}), {})
    cfg = Settings("", "https://api.test/v1", "#2VP922YLP", Path("/nonexistent.pt"), "cpu", Path(":memory:"), "", "")
    c = TestClient(main.create_app(cfg, db))

    d = c.get(f"/api/replays/{vid}").json()["video"]
    assert d["layout"]["tile_px"] == [43.8, 35.4] and d["anchors"][1] == [10.0, 20.0]
    assert c.get(f"/api/replays/{other}").json()["video"] is None
    r = c.get(f"/api/replays/{vid}/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and r.content[:3] == b"\x00\x01\x02"
    assert c.get(f"/api/replays/{other}/video").status_code == 404

    # bottom player of a recording = mirrored analysis frame -> columns flipped back to the screen; top player -> not flipped
    skey = json.dumps({"max_moments": 8, "all_plays": True, "k": 4, "horizon": 400}, sort_keys=True)
    base = analysis([moment(400, alt("card", "Knight", [3, 8], True), alt("card", "Knight", [4, 8]))], [frame(400)])
    for side, mirrored in ((0, True), (1, False)):
        db.save_analysis(vid, side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, skey, {**base, "mirrored": mirrored})
        assert c.get(f"/api/replays/{vid}/coach?side={side}").json()["flip_x"] is mirrored
