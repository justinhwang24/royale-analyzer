"""Official Clash Royale API client (https://developer.clashroyale.com).

The battle log carries results, decks and trophy changes only - never the card placements. Full replays are not
available from the official API; see FEASIBILITY.md. The token lives in .env and is only used server-side.
"""
from __future__ import annotations

import re
from urllib.parse import quote

import httpx

TAG_RE = re.compile(r"^[0289PYLQGRJCUV]{3,15}$")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def normalize_tag(tag: str) -> str:
    t = tag.strip().upper().lstrip("#").replace("O", "0")
    if not TAG_RE.match(t):
        raise ApiError(400, "bad_tag", f"'{tag}' is not a valid player tag (letters 0289PYLQGRJCUV, 3-15 characters)")
    return "#" + t


class CRClient:
    def __init__(self, token: str, base: str, transport: httpx.BaseTransport | None = None):
        self.token, self.base = token, base
        self._transport = transport

    def _get(self, path: str):
        if not self.token:
            raise ApiError(503, "api_token_missing", "CR_API_TOKEN is not set. Create a key at developer.clashroyale.com for this machine's public IP and put it in .env")
        try:
            with httpx.Client(timeout=15, transport=self._transport) as c:
                r = c.get(self.base + path, headers={"Authorization": f"Bearer {self.token}", "Accept": "application/json"})
        except httpx.HTTPError as e:
            raise ApiError(502, "network", f"could not reach the Clash Royale API: {e}") from e
        if r.status_code == 200:
            return r.json()
        msg = {}
        try:
            msg = r.json()
        except ValueError:
            pass
        detail = msg.get("message") or msg.get("reason") or r.text[:200]
        table = {400: ("bad_request", "bad request"), 403: ("forbidden", f"API key rejected ({detail}). Keys only work from the IP addresses registered for them"),
                 404: ("not_found", "player not found"), 429: ("rate_limited", "rate limited by the Clash Royale API, try again shortly"),
                 503: ("maintenance", "Clash Royale API is under maintenance")}
        code, text = table.get(r.status_code, ("api_error", f"API error {r.status_code}: {detail}"))
        raise ApiError(r.status_code if r.status_code in table else 502, code, text)

    def player(self, tag: str) -> dict:
        return self._get("/players/" + quote(tag, safe=""))

    def battlelog(self, tag: str) -> list[dict]:
        return self._get("/players/" + quote(tag, safe="") + "/battlelog")


def _deck(cards: list[dict]) -> list[dict]:
    out = []
    for c in cards or []:
        icons = c.get("iconUrls") or {}
        out.append({"id": c.get("id"), "name": c.get("name"), "level": c.get("level"), "maxLevel": c.get("maxLevel"), "elixir": c.get("elixirCost"),
                    "icon": icons.get("medium"), "evo_icon": icons.get("evolutionMedium"), "evolutionLevel": c.get("evolutionLevel")})
    return out


def normalize_battle(b: dict) -> dict:
    me, opp = (b.get("team") or [{}])[0], (b.get("opponent") or [{}])[0]
    c0, c1 = me.get("crowns", 0), opp.get("crowns", 0)
    return {"battle_time": b.get("battleTime", ""), "opp_tag": opp.get("tag", ""), "type": b.get("type"), "game_mode": (b.get("gameMode") or {}).get("name"),
            "arena": (b.get("arena") or {}).get("name"), "result": "win" if c0 > c1 else "loss" if c0 < c1 else "draw", "crowns": c0, "opp_crowns": c1,
            "trophy_change": me.get("trophyChange"), "opp_name": opp.get("name"), "deck": _deck(me.get("cards")), "opp_deck": _deck(opp.get("cards")), "raw": b}
