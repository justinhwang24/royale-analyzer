"""Optional remote Linux/CUDA worker.

Run `uvicorn rfa.remote:worker_app` on the GPU box (same repo + vendor checkout, `scripts/setup.sh`, RFA_DEVICE=cuda,
RFA_REMOTE_WORKER_TOKEN set). The main app then forwards analyses to it when RFA_REMOTE_WORKER_URL is set.
The replay JSON is sent to the worker; no credentials or player-API data are.
"""
from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel


class Req(BaseModel):
    payload: str
    side: int
    settings: dict = {}


def remote_analyze(url: str, token: str, payload: str, side: int, settings: dict) -> dict:
    try:
        r = httpx.post(url + "/analyze", json={"payload": payload, "side": side, "settings": settings}, headers={"Authorization": f"Bearer {token}"}, timeout=1800)
    except httpx.HTTPError as e:
        raise RuntimeError(f"remote worker unreachable: {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"remote worker error {r.status_code}: {r.text[:300]}")
    return r.json()


worker_app = FastAPI(title="RoyaleFish remote worker")
_policy = None


@worker_app.post("/analyze")
def analyze_endpoint(req: Req, authorization: str = Header(default="")):
    expected = os.environ.get("RFA_REMOTE_WORKER_TOKEN", "")
    if not expected or authorization != f"Bearer {expected}":
        raise HTTPException(401, "bad token")
    global _policy
    from .config import Settings  # noqa: PLC0415
    from .engine.analyze import Settings as AS, analyze  # noqa: PLC0415
    from .engine.policy import Policy  # noqa: PLC0415

    s = Settings.load()
    if _policy is None:
        _policy = Policy(s.checkpoint, s.device)
    return analyze(req.payload, req.side, _policy, AS(**req.settings))
