"""FastAPI app: battle history, replay import, analysis jobs, card images. Binds to localhost by default."""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import stats as stats_mod
from .config import DATA_DIR, ROOT, Settings, native_runtime
from .crapi import ApiError, CRClient, normalize_battle, normalize_tag
from .db import DB
from .engine import analyze as analyze_mod
from .engine.reconstruct import ReplayError
from .engine.simcompat import UnsupportedReplay
from .jobs import Jobs
from .replays import import_json, import_parquet, import_random_sample, sample_shards, summarize_payload

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,48}$")


class ImportBody(BaseModel):
    text: str
    name: str = "upload"


class ParquetBody(BaseModel):
    path: str
    limit: int = 20


class AnalyzeBody(BaseModel):
    side: int = 0
    max_moments: int = 8
    all_plays: bool = True  # rate every play (max_moments then caps the extra "should have played" waits)
    k: int = 4
    horizon: int = 400
    force: bool = False


class LinkBody(BaseModel):
    replay_id: int


class VideoReviewBody(BaseModel):
    name: str
    side: int = 0  # 0 = the bottom player on screen, 1 = the top player
    level: int | None = None  # None: read each player's level from their towers
    force: bool = False


class SampleBody(BaseModel):
    side: int | None = None  # None = the player who lost
    seed: int | None = None


VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
VIDEO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()-]{0,120}$")
MAX_VIDEO_BYTES = 1 << 30


def create_app(settings: Settings | None = None, db: DB | None = None, client: CRClient | None = None, policy_factory=None) -> FastAPI:
    cfg = settings or Settings.load()
    store = db or DB(cfg.db_path)
    cr = client or CRClient(cfg.cr_token, cfg.cr_base)
    jobs = Jobs()
    app = FastAPI(title="RoyaleFish Analyzer")
    state = {"policy": None}

    def get_policy():
        if state["policy"] is None:
            if policy_factory:
                state["policy"] = policy_factory()
            else:
                from .engine.policy import Policy  # noqa: PLC0415

                state["policy"] = Policy(cfg.checkpoint, cfg.device)
        return state["policy"]

    @app.exception_handler(ApiError)
    async def _api_err(_: Request, e: ApiError):
        return JSONResponse({"error": e.code, "message": e.message}, status_code=e.status)

    @app.exception_handler(ReplayError)
    async def _replay_err(_: Request, e: ReplayError):
        return JSONResponse({"error": "bad_replay", "message": str(e)}, status_code=422)

    @app.exception_handler(UnsupportedReplay)
    async def _unsupported(_: Request, e: UnsupportedReplay):
        return JSONResponse({"error": "unsupported_replay", "message": str(e)}, status_code=422)

    @app.get("/api/health")
    def health():
        built = (ROOT / "build" / "native_runtime" / "native_runner").exists()
        sim = None
        try:
            from .engine.simcompat import sim_version  # noqa: PLC0415

            sim = sim_version()
        except Exception as e:
            sim = f"unavailable: {e}"
        return {"ok": True, "default_tag": cfg.default_tag, "api_token_configured": bool(cfg.cr_token), "checkpoint": cfg.checkpoint.name,
                "checkpoint_exists": cfg.checkpoint.exists(), "device_pref": cfg.device, "royalesim": sim, "card_data_16635_runtime_built": built,
                "remote_worker": bool(cfg.remote_url),
                "capabilities": {"official_api_battle_history": True, "official_api_replays": False, "replay_json_import": True, "dataset_parquet_import": True,
                                 "video_reconstruction": "replay / spectator recordings (both hands visible)", "native_battle_engine": False,
                                 "sample_gameplay": len(sample_shards(DATA_DIR)) > 0, "simulator": "RoyaleSim (public wheel)"}}

    # ---- players & battles -------------------------------------------------------------------------------
    @app.get("/api/players/{tag}")
    def player(tag: str):
        t = normalize_tag(tag)
        data = cr.player(t)
        store.save_player(t, data)
        return {"tag": t, "name": data.get("name"), "trophies": data.get("trophies"), "bestTrophies": data.get("bestTrophies"), "wins": data.get("wins"),
                "losses": data.get("losses"), "arena": (data.get("arena") or {}).get("name"), "clan": (data.get("clan") or {}).get("name"),
                "currentDeck": [{"name": c.get("name"), "level": c.get("level"), "icon": (c.get("iconUrls") or {}).get("medium"), "elixir": c.get("elixirCost")} for c in data.get("currentDeck", [])]}

    @app.post("/api/players/{tag}/refresh")
    def refresh(tag: str):
        t = normalize_tag(tag)
        log = cr.battlelog(t)
        new, seen = store.save_battles(t, [normalize_battle(b) for b in log])
        return {"tag": t, "fetched": seen, "new": new, "duplicates": seen - new}

    @app.get("/api/players/{tag}/battles")
    def battles(tag: str, limit: int = 100):
        return store.battles(normalize_tag(tag), min(max(limit, 1), 500))

    @app.get("/api/players/{tag}/stats")
    def pstats(tag: str):
        return stats_mod.compute(store.battles(normalize_tag(tag), 5000))

    @app.post("/api/battles/{bid}/link")
    def link(bid: int, body: LinkBody):
        if not store.replay(body.replay_id):
            raise HTTPException(404, "replay not found")
        store.link_battle(bid, body.replay_id)
        return {"ok": True}

    # ---- replays -----------------------------------------------------------------------------------------
    @app.get("/api/replays")
    def replays():
        out = store.replays()
        for r in out:
            r["analyses"] = store.analyzed(r["id"])
        return out

    @app.post("/api/replays/import")
    def imp(body: ImportBody):
        return import_json(store, body.text, body.name)

    @app.post("/api/replays/import-parquet")
    def imp_parquet(body: ParquetBody):
        path = Path(body.path).expanduser().resolve()
        allowed = (DATA_DIR.resolve(), (ROOT / "data").resolve())
        if not any(a == path or a in path.parents for a in allowed):
            raise HTTPException(403, f"parquet files must live under {DATA_DIR}")
        return import_parquet(store, path, min(max(body.limit, 1), 500), f"parquet:{path.name}")

    @app.get("/api/replays/{rid}")
    def replay(rid: int):
        r = store.replay(rid)
        if not r:
            raise HTTPException(404, "replay not found")
        p = json.loads(r["payload"])
        return {"id": rid, "replay_tag": r["replay_tag"], "source": r["source"], "summary": json.loads(r["summary"]), "battle": p["battle"],
                "events": len(p["events"]), "analyses": store.analyzed(rid), "video": _video_meta(p.get("video"))}

    def _video_meta(v: dict | None) -> dict | None:
        """What the UI needs to overlay suggestions on the real frames: screen geometry and the video <-> game clock map."""
        if not v:
            return None
        return {"file": v.get("file"), "anchors": v.get("anchors") or [], "layout": v.get("layout") or {}}

    def _settings_dict(b: AnalyzeBody) -> dict:
        return {"max_moments": min(max(b.max_moments, 0), 20), "all_plays": bool(b.all_plays), "k": min(max(b.k, 1), 12),
                "horizon": min(max(b.horizon, 100), 1200)}

    @app.post("/api/replays/{rid}/analyze")
    def analyze(rid: int, body: AnalyzeBody):
        r = store.replay(rid)
        if not r:
            raise HTTPException(404, "replay not found")
        if body.side not in (0, 1):
            raise HTTPException(422, "side must be 0 (team) or 1 (opponent)")
        sdict = _settings_dict(body)
        skey = json.dumps(sdict, sort_keys=True)
        if not body.force and store.get_analysis(rid, body.side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, skey):
            return {"cached": True, "job": None}

        def work(progress):
            run_analysis(rid, r["payload"], body.side, sdict, progress)
            return {"replay_id": rid, "side": body.side}

        return {"cached": False, "job": jobs.submit(work)}

    def run_analysis(rid: int, payload: str, side: int, sdict: dict, progress) -> dict:
        skey = json.dumps(sdict, sort_keys=True)
        if cfg.remote_url:
            from .remote import remote_analyze  # noqa: PLC0415

            progress("running on remote worker", 0.1)
            res = remote_analyze(cfg.remote_url, cfg.remote_token, payload, side, sdict)
        else:
            progress("loading engine", 0.01)
            res = analyze_mod.analyze(payload, side, get_policy(), analyze_mod.Settings(**sdict), progress)
        store.save_analysis(rid, side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, skey, res)
        return res

    def scaled(progress, lo: float, hi: float):
        return lambda msg, frac: progress(msg, lo + (hi - lo) * frac)

    def default_settings() -> dict:
        return _settings_dict(AnalyzeBody())

    @app.get("/api/replays/{rid}/coach")
    def coach_ep(rid: int, side: int = 0):
        """Plain-language lesson built locally from the cached analysis (see rfa/coach.py)."""
        from .coach import coach  # noqa: PLC0415

        r = store.replay(rid)
        if not r:
            raise HTTPException(404, "replay not found")
        skey = json.dumps(default_settings(), sort_keys=True)
        res = store.get_analysis(rid, side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, skey)
        if not res:
            raise HTTPException(404, "no analysis yet for this side; analyse it first")
        video = json.loads(r["payload"]).get("video")
        # Recordings store the bottom player as data_i = 0, which the parser treats as owner 1: reviewing the bottom player
        # gives a mirrored analysis frame whose columns run opposite to the screen (col = 17 - x, row = y). Reviewing the
        # top player is unmirrored (col = x, row = 31 - y), so its columns already match the screen.
        return coach(res, video, flip_x=bool(video) and bool(res.get("mirrored")))

    @app.get("/api/replays/{rid}/video")
    def replay_video(rid: int):
        """The original recording behind a video review (streamed with Range support so the browser can seek)."""
        r = store.replay(rid)
        if not r or not r["source"].startswith("video:"):
            raise HTTPException(404, "this replay did not come from a video")
        name = r["source"][len("video:"):]
        path = DATA_DIR / "videos" / name
        if not VIDEO_NAME_RE.match(name) or not path.is_file():
            raise HTTPException(404, f"the video {name} is no longer in data/videos/")
        return FileResponse(path, media_type="video/mp4" if path.suffix.lower() in (".mp4", ".m4v") else None)

    # ---- screen recordings ---------------------------------------------------------------------------------
    video_dir = DATA_DIR / "videos"

    def video_path(name: str) -> Path:
        if not VIDEO_NAME_RE.match(name) or Path(name).suffix.lower() not in VIDEO_EXT or "/" in name or ".." in name:
            raise HTTPException(400, f"bad video name; use letters, digits, spaces, ._()- and one of {sorted(VIDEO_EXT)}")
        return video_dir / name

    @app.get("/api/videos")
    def videos():
        if not video_dir.exists():
            return []
        tags = {json.loads(x["payload"]).get("video", {}).get("file"): x["id"] for x in store.q("SELECT id,payload FROM replays WHERE source LIKE 'video:%'")}
        return [{"name": p.name, "bytes": p.stat().st_size, "replay_id": tags.get(p.name)}
                for p in sorted(video_dir.iterdir(), key=lambda q: -q.stat().st_mtime) if p.suffix.lower() in VIDEO_EXT]

    @app.post("/api/videos/upload")
    async def upload_video(request: Request, name: str):
        dest = video_path(name)
        video_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        n = 0
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                n += len(chunk)
                if n > MAX_VIDEO_BYTES:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(413, "video larger than 1 GB")
                f.write(chunk)
        if n == 0:
            tmp.unlink(missing_ok=True)
            raise HTTPException(400, "empty upload")
        tmp.replace(dest)
        return {"name": dest.name, "bytes": n}

    @app.post("/api/videos/review")
    def review_video(body: VideoReviewBody):
        """One job: read the recording -> replay JSON -> import -> engine analysis for the chosen player -> coach."""
        path = video_path(body.name)
        if not path.is_file():
            raise HTTPException(404, f"video not found in {video_dir}")
        if body.side not in (0, 1):
            raise HTTPException(422, "side must be 0 (bottom player) or 1 (top player)")
        level = None if body.level is None else min(max(body.level, 1), 16)

        def work(progress):
            from .video.pipeline import video_to_replay  # noqa: PLC0415

            payload = video_to_replay(path, level=level, progress=scaled(progress, 0.0, 0.45))
            text = json.dumps(payload)
            r = import_json(store, text, f"video:{path.name}")
            rid = r["id"]
            if not r["created"]:  # same file reviewed again: keep the newest detection
                store.update_replay(rid, text, summarize_payload(payload))
            run_analysis(rid, store.replay(rid)["payload"], body.side, default_settings(), scaled(progress, 0.45, 1.0))
            return {"replay_id": rid, "side": body.side}

        return {"job": jobs.submit(work)}

    # ---- random sample gameplay ----------------------------------------------------------------------------
    @app.post("/api/sample/review")
    def review_sample(body: SampleBody):
        """Import a random stored sample game (public dataset) and analyse it; defaults to the losing player's side."""
        import random  # noqa: PLC0415

        r = import_random_sample(store, DATA_DIR, random.Random(body.seed))
        side = r["side"] if body.side is None else body.side
        if side not in (0, 1):
            raise HTTPException(422, "side must be 0 or 1")
        rid = r["id"]
        if store.get_analysis(rid, side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, json.dumps(default_settings(), sort_keys=True)):
            return {"replay_id": rid, "side": side, "job": None, "summary": r["summary"]}

        def work(progress):
            run_analysis(rid, store.replay(rid)["payload"], side, default_settings(), progress)
            return {"replay_id": rid, "side": side}

        return {"replay_id": rid, "side": side, "job": jobs.submit(work), "summary": r["summary"]}

    @app.get("/api/replays/{rid}/analysis")
    def analysis(rid: int, side: int = 0, k: int = 4, max_moments: int = 8, horizon: int = 400, all_plays: bool = True):
        skey = json.dumps(_settings_dict(AnalyzeBody(side=side, k=k, max_moments=max_moments, horizon=horizon, all_plays=all_plays)), sort_keys=True)
        res = store.get_analysis(rid, side, cfg.checkpoint.stem, analyze_mod.ANALYSIS_VERSION, skey)
        if not res:
            raise HTTPException(404, "no cached analysis for these settings; POST /analyze first")
        return res

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        j = jobs.get(jid)
        if not j:
            raise HTTPException(404, "unknown job")
        return j

    # ---- card images (proxied and cached so the browser never talks to third parties) ----------------------
    @app.get("/api/cards/image/{key}")
    def card_image(key: str):
        key = key.lower()
        if not KEY_RE.match(key):
            raise HTTPException(400, "bad card key")
        variant = DATA_DIR / "cards" / f"{key}.png"  # evolution / hero art when cached (scripts/fetch_card_art.py)
        if variant.exists():
            return FileResponse(variant, media_type="image/png", headers={"Cache-Control": "public, max-age=604800"})
        key = re.sub(r"-(ev1|hero)$", "", key)
        cache = DATA_DIR / "cards" / f"{key}.png"
        if not cache.exists():
            try:
                r = httpx.get(f"https://cdn.royaleapi.com/static/img/cards-150/{key}.png", timeout=10)
            except httpx.HTTPError:
                raise HTTPException(502, "card image source unreachable") from None
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                raise HTTPException(404, "no image for this card")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(r.content)
        return FileResponse(cache, media_type="image/png", headers={"Cache-Control": "public, max-age=604800"})

    dist = ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app


app = None


def get_app() -> FastAPI:
    global app
    if app is None:
        app = create_app()
    return app
