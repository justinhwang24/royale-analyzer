"""SQLite persistence: battle history (deduplicated), imported replays, cached analyses."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS players(tag TEXT PRIMARY KEY, name TEXT, data TEXT, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS battles(
  id INTEGER PRIMARY KEY AUTOINCREMENT, player_tag TEXT NOT NULL, battle_time TEXT NOT NULL, opp_tag TEXT NOT NULL DEFAULT '',
  type TEXT, game_mode TEXT, arena TEXT, result TEXT, crowns INTEGER, opp_crowns INTEGER, trophy_change INTEGER,
  opp_name TEXT, deck TEXT, opp_deck TEXT, raw TEXT, replay_id INTEGER,
  UNIQUE(player_tag, battle_time, opp_tag));
CREATE INDEX IF NOT EXISTS battles_player ON battles(player_tag, battle_time DESC);
CREATE TABLE IF NOT EXISTS replays(
  id INTEGER PRIMARY KEY AUTOINCREMENT, replay_tag TEXT UNIQUE NOT NULL, source TEXT, payload TEXT NOT NULL, summary TEXT, imported_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS analyses(
  replay_id INTEGER NOT NULL, side INTEGER NOT NULL, engine TEXT NOT NULL, version INTEGER NOT NULL, settings TEXT NOT NULL,
  result TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(replay_id, side, engine, version, settings));
"""


class DB:
    def __init__(self, path: Path):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._c = sqlite3.connect(str(path), check_same_thread=False)
        self._c.row_factory = sqlite3.Row
        self._c.execute("PRAGMA journal_mode=WAL")
        self._c.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self._c
                self._c.commit()
            except Exception:
                self._c.rollback()
                raise

    def q(self, sql: str, args: tuple = ()):
        with self._lock:
            return [dict(r) for r in self._c.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()):
        r = self.q(sql, args)
        return r[0] if r else None

    # -- battles ----------------------------------------------------------------------------------------------
    def save_player(self, tag: str, data: dict) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO players(tag,name,data,fetched_at) VALUES(?,?,?,datetime('now')) ON CONFLICT(tag) DO UPDATE SET name=excluded.name,data=excluded.data,fetched_at=excluded.fetched_at",
                      (tag, data.get("name"), json.dumps(data)))

    def save_battles(self, tag: str, battles: list[dict]) -> tuple[int, int]:
        """Insert normalised battles; duplicates (same player, battle_time, opponent) are ignored. Returns (new, seen)."""
        new = 0
        with self.tx() as c:
            for b in battles:
                cur = c.execute(
                    "INSERT OR IGNORE INTO battles(player_tag,battle_time,opp_tag,type,game_mode,arena,result,crowns,opp_crowns,trophy_change,opp_name,deck,opp_deck,raw) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tag, b["battle_time"], b["opp_tag"], b["type"], b["game_mode"], b["arena"], b["result"], b["crowns"], b["opp_crowns"], b["trophy_change"],
                     b["opp_name"], json.dumps(b["deck"]), json.dumps(b["opp_deck"]), json.dumps(b["raw"])))
                new += cur.rowcount
        return new, len(battles)

    def battles(self, tag: str, limit: int = 100) -> list[dict]:
        rows = self.q("SELECT id,battle_time,opp_tag,type,game_mode,arena,result,crowns,opp_crowns,trophy_change,opp_name,deck,opp_deck,replay_id FROM battles WHERE player_tag=? ORDER BY battle_time DESC LIMIT ?", (tag, limit))
        for r in rows:
            r["deck"], r["opp_deck"] = json.loads(r["deck"]), json.loads(r["opp_deck"])
        return rows

    # -- replays / analyses -----------------------------------------------------------------------------------
    def save_replay(self, replay_tag: str, source: str, payload: str, summary: dict) -> tuple[int, bool]:
        with self.tx() as c:
            cur = c.execute("INSERT OR IGNORE INTO replays(replay_tag,source,payload,summary) VALUES(?,?,?,?)", (replay_tag, source, payload, json.dumps(summary)))
            created = cur.rowcount > 0
        return self.one("SELECT id FROM replays WHERE replay_tag=?", (replay_tag,))["id"], created

    def update_replay(self, rid: int, payload: str, summary: dict) -> None:
        with self.tx() as c:
            c.execute("UPDATE replays SET payload=?, summary=? WHERE id=?", (payload, json.dumps(summary), rid))

    def replays(self, limit: int = 200) -> list[dict]:
        rows = self.q("SELECT id,replay_tag,source,summary,imported_at FROM replays ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["summary"] = json.loads(r["summary"])
        return rows

    def replay(self, rid: int) -> dict | None:
        return self.one("SELECT * FROM replays WHERE id=?", (rid,))

    def get_analysis(self, rid: int, side: int, engine: str, version: int, settings: str):
        r = self.one("SELECT result FROM analyses WHERE replay_id=? AND side=? AND engine=? AND version=? AND settings=?", (rid, side, engine, version, settings))
        return json.loads(r["result"]) if r else None

    def save_analysis(self, rid: int, side: int, engine: str, version: int, settings: str, result: dict) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO analyses(replay_id,side,engine,version,settings,result) VALUES(?,?,?,?,?,?)", (rid, side, engine, version, settings, json.dumps(result)))

    def analyzed(self, rid: int) -> list[dict]:
        return self.q("SELECT side,engine,version,settings,created_at FROM analyses WHERE replay_id=?", (rid,))

    def link_battle(self, battle_id: int, replay_id: int) -> None:
        with self.tx() as c:
            c.execute("UPDATE battles SET replay_id=? WHERE id=?", (replay_id, battle_id))
