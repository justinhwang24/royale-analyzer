import json

import httpx
from fastapi.testclient import TestClient

from rfa.config import Settings
from rfa.crapi import CRClient
from rfa.db import DB
from rfa.main import create_app
from pathlib import Path


def make(handler=None, token="s3cr3t-value"):
    cfg = Settings(token, "https://api.test/v1", "#2VP922YLP", Path("/nonexistent.pt"), "cpu", Path(":memory:"), "", "")
    client = CRClient(token, cfg.cr_base, transport=httpx.MockTransport(handler or (lambda r: httpx.Response(200, json=[]))))
    return TestClient(create_app(cfg, DB(":memory:"), client))


def test_health_never_leaks_token():
    r = make().get("/api/health")
    assert r.status_code == 200 and "s3cr3t-value" not in r.text and r.json()["capabilities"]["official_api_replays"] is False


def test_refresh_dedupes():
    battle = {"battleTime": "T1", "type": "x", "team": [{"crowns": 1, "cards": []}], "opponent": [{"tag": "#O", "crowns": 0, "cards": []}]}
    c = make(lambda r: httpx.Response(200, json=[battle]))
    assert c.post("/api/players/%232VP922YLP/refresh").json()["new"] == 1
    assert c.post("/api/players/%232VP922YLP/refresh").json() == {"tag": "#2VP922YLP", "fetched": 1, "new": 0, "duplicates": 1}
    assert len(c.get("/api/players/%232VP922YLP/battles").json()) == 1


def test_api_failure_is_surfaced():
    r = make(lambda req: httpx.Response(403, json={"reason": "accessDenied.invalidIp"}), "s3cr3t-value").get("/api/players/%232VP922YLP")
    assert r.status_code == 403 and r.json()["error"] == "forbidden"


def test_missing_token_message():
    r = make(token="").get("/api/players/%232VP922YLP")
    assert r.status_code == 503 and r.json()["error"] == "api_token_missing"


def test_import_validation(good_replay):
    c = make()
    bad = c.post("/api/replays/import", json={"text": "{}", "name": "x"})
    assert bad.status_code == 422 and bad.json()["error"] == "bad_replay"
    assert c.post("/api/replays/import", json={"text": "not json"}).status_code == 422
    ok = c.post("/api/replays/import", json={"text": good_replay, "name": "t"}).json()
    again = c.post("/api/replays/import", json={"text": good_replay, "name": "t"}).json()
    assert ok["created"] and not again["created"] and ok["id"] == again["id"]


def test_parquet_path_restricted():
    assert make().post("/api/replays/import-parquet", json={"path": "/etc/passwd"}).status_code == 403


def test_card_image_key_validated():
    assert make().get("/api/cards/image/..%2Fetc").status_code in (400, 404)
