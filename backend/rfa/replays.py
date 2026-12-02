"""Replay import: RoyaleAPI-style replay JSON files and parquet shards of public research datasets."""
from __future__ import annotations

import json
from pathlib import Path

from .engine.reconstruct import ReplayError, validate_payload


def summarize_payload(p: dict) -> dict:
    b = p["battle"]
    dk = lambda s: [c["card_key"] for c in b[s]["players"][0]["deck"]]
    return {"result": b.get("result"), "crowns": [b["team"].get("crowns"), b["opponent"].get("crowns")], "decks": [dk("team"), dk("opponent")],
            "events": len(p["events"]), "duration_s": (p.get("replay") or {}).get("duration", {}).get("timeline_seconds"),
            "players": [b["team"]["players"][0].get("tag"), b["opponent"]["players"][0].get("tag")]}


def replay_tag_of(p: dict, text: str) -> str:
    t = (p.get("source") or {}).get("replay_tag")
    if t:
        return str(t)
    import hashlib  # noqa: PLC0415

    return "sha1-" + hashlib.sha1(text.encode()).hexdigest()[:24]


def import_json(db, text: str, source: str) -> dict:
    try:
        p = json.loads(text)
    except json.JSONDecodeError as e:
        raise ReplayError(f"not valid JSON: {e}") from e
    validate_payload(p)
    tag = replay_tag_of(p, text)
    rid, created = db.save_replay(tag, source, text, summarize_payload(p))
    return {"id": rid, "replay_tag": tag, "created": created}


def sample_shards(data_dir: Path) -> list[Path]:
    return sorted(p for p in (Path(data_dir) / "datasets").rglob("*.parquet") if p.is_file())


def _simulatable(p: dict) -> bool:
    """The public RoyaleSim wheel cannot do non-Princess tower troops or Mirror evolutions (FEASIBILITY.md section 4)."""
    for s in ("team", "opponent"):
        pl = p["battle"][s]["players"][0]
        if (pl.get("tower_card") or {}).get("card_key", "tower-princess") != "tower-princess":
            return False
        if any(c["card_key"].startswith("mirror") for c in pl["deck"]):
            return False
    return True


def import_random_sample(db, data_dir: Path, rng=None) -> dict:
    """Pick one random replay from the stored dataset shards (any of them, any row) that the simulator can run, import it,
    and return it with a suggested side: the losing player, since that is where there is most to learn."""
    import random  # noqa: PLC0415

    import pyarrow.parquet as pq  # noqa: PLC0415

    rng = rng or random.Random()
    shards = sample_shards(data_dir)
    if not shards:
        raise ReplayError(f"no sample gameplay stored: put a dataset shard under {Path(data_dir) / 'datasets'} (scripts/fetch_sample.sh)")
    for _ in range(8):
        shard = rng.choice(shards)
        pf = pq.ParquetFile(shard)
        if "payload_json" not in pf.schema_arrow.names:
            continue
        rg = rng.randrange(pf.num_row_groups)
        rows = pf.read_row_group(rg, columns=["payload_json"]).column("payload_json").to_pylist()
        rng.shuffle(rows)
        for text in rows[:200]:
            try:
                p = json.loads(text)
                validate_payload(p)
            except (ReplayError, json.JSONDecodeError):
                continue
            if not _simulatable(p) or p["battle"].get("result") not in ("victory", "defeat"):
                continue
            r = import_json(db, text, f"sample:{shard.name}")
            side = 0 if p["battle"]["result"] == "defeat" else 1
            return {**r, "side": side, "shard": shard.name, "summary": summarize_payload(p)}
    raise ReplayError("could not find a sample replay the simulator supports")


def import_parquet(db, path: Path, limit: int, source: str) -> dict:
    import pyarrow.parquet as pq  # noqa: PLC0415

    path = Path(path)
    if not path.is_file() or path.suffix != ".parquet":
        raise ReplayError(f"not a parquet file: {path}")
    pf = pq.ParquetFile(path)
    if "payload_json" not in pf.schema_arrow.names:
        raise ReplayError("parquet has no payload_json column (expected the IL_Replay layout)")
    done = new = skipped = 0
    for batch in pf.iter_batches(batch_size=64, columns=["payload_json"]):
        for row in batch.to_pylist():
            if done >= limit:
                return {"imported": new, "seen": done, "skipped": skipped}
            done += 1
            try:
                r = import_json(db, row["payload_json"], source)
                new += r["created"]
            except ReplayError:
                skipped += 1
    return {"imported": new, "seen": done, "skipped": skipped}
