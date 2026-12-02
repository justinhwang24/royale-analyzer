"""Export one analysed sample game as static JSON for the GitHub Pages demo (frontend/demo-public/demo/).

usage: .venv/bin/python scripts/export_demo.py [--replay ID] [--side 0|1]
Default: the first analysed replay imported from the public sample dataset. Video reviews are refused: they contain your recording.
The output is scrubbed of local paths and the configured player tag, and the script fails if anything personal is left.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from rfa.config import DATA_DIR, Settings  # noqa: E402
from rfa.main import get_app  # noqa: E402

OUT = ROOT / "frontend" / "demo-public" / "demo"


def sim_alias() -> dict[str, str]:
    """Read SIM_ALIAS from frontend/src/cards.ts so image file names match what the UI asks for."""
    src = (ROOT / "frontend/src/cards.ts").read_text()
    body = re.search(r"SIM_ALIAS[^{]*\{(.*?)\};", src, re.S).group(1)
    return dict(re.findall(r'(\w+):\s*"([^"]+)"', body))


ALIAS = sim_alias()


def card_key(name: str) -> str:  # same as cardKey() in frontend/src/cards.ts
    n = re.sub(r"\s+", "", name)
    return ALIAS.get(n) or re.sub(r"[_\s]+", "-", re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", name)).lower()


def scrub(x, home: str):
    if isinstance(x, dict):
        return {k: scrub(v, home) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v, home) for v in x]
    if isinstance(x, str) and ("/" in x or "\\" in x) and (x.startswith(home) or x.startswith(str(ROOT))):
        return Path(x).name
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int)
    ap.add_argument("--side", type=int)
    args = ap.parse_args()
    cfg = Settings.load()
    c = TestClient(get_app())
    rows = c.get("/api/replays").json()
    if args.replay is None:
        # the best showcase: most faithful reconstruction, then the most measured mistakes
        grade = {"exact": 2, "partial": 1}
        cands = []
        for r in rows:
            if r["source"].startswith("sample:"):
                for a in r["analyses"]:
                    an = c.get(f"/api/replays/{r['id']}/analysis?side={a['side']}").json()
                    cands.append((grade.get(an["fidelity"]["grade"], 0), an["summary"]["measured"]["mistakes"], r, a["side"]))
        if not cands:
            sys.exit("no analysed sample game: run 'Review a random game' in the app first")
        *_, row, side = max(cands, key=lambda x: (x[0], x[1]))
    else:
        row = next((r for r in rows if r["id"] == args.replay), None) or sys.exit(f"replay {args.replay} not found")
        side = args.side if args.side is not None else row["analyses"][0]["side"]
    if row["source"].startswith("video:"):
        sys.exit("refusing to export a video review: it is built from your own recording")
    rid = row["id"]

    home = str(Path.home())
    get = lambda p: scrub(c.get(p).raise_for_status().json(), home)  # noqa: E731
    detail, analysis, coach = get(f"/api/replays/{rid}"), get(f"/api/replays/{rid}/analysis?side={side}"), get(f"/api/replays/{rid}/coach?side={side}")
    detail["battle"] = {}  # the raw battle block is not shown by the UI
    row = {**row, "analyses": [a for a in row["analyses"] if a["side"] == side]}
    health = {"ok": True, "demo": True, "default_tag": "", "api_token_configured": False, "checkpoint": Path(str(cfg.checkpoint)).name,
              "checkpoint_exists": True, "device_pref": "cpu", "royalesim": c.get("/api/health").json().get("royalesim"),
              "card_data_16635_runtime_built": True, "remote_worker": False, "capabilities": {}}
    files = {"health.json": health, "replays.json": [row], f"replay-{rid}.json": detail,
             f"analysis-{rid}-{side}.json": analysis, f"coach-{rid}-{side}.json": coach, "index.json": {"replay": rid, "side": side}}

    # card art the report shows: decks, hands, and every option the engine tested
    names = set(analysis["decks"][0] + analysis["decks"][1] + row["summary"]["decks"][0] + row["summary"]["decks"][1])
    for f in analysis["frames"]:
        for p in f["p"]:
            names.update(p.get("hand") or [])
            if p.get("next"):
                names.add(p["next"])
    for m in analysis["moments"]:
        names.update(o["card"] for o in m["ranked"] if o.get("card"))

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "cards").mkdir(parents=True)
    blob = ""
    for fn, data in files.items():
        text = json.dumps(data, separators=(",", ":"))
        (OUT / fn).write_text(text)
        blob += text
    missing = []
    for k in sorted({card_key(n) for n in names}):
        src = DATA_DIR / "cards" / f"{k}.png"
        if not src.exists():
            src = DATA_DIR / "cards" / f"{re.sub(r'-(ev1|hero)$', '', k)}.png"
        if src.exists():
            shutil.copy(src, OUT / "cards" / f"{k}.png")
        else:
            missing.append(k)

    leaks = [s for s in (home, str(ROOT), cfg.default_tag.lstrip("#")) if s and s in blob]
    if leaks:
        shutil.rmtree(OUT)
        sys.exit(f"export aborted: personal data still present ({', '.join(leaks)})")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"exported replay {rid} side {side} to {OUT.relative_to(ROOT)} ({size / 1e6:.1f} MB, {len(list((OUT / 'cards').iterdir()))} card images)")
    if missing:
        print("no cached art for (run scripts/fetch_card_art.py):", ", ".join(missing))


if __name__ == "__main__":
    main()
