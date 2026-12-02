import httpx
import pytest

from rfa import stats
from rfa.crapi import ApiError, CRClient, normalize_battle, normalize_tag
from rfa.db import DB

BATTLE = {
    "type": "pathOfLegend", "battleTime": "20261201T120000.000Z", "gameMode": {"name": "Ranked1v1_NewArena2"}, "arena": {"name": "Legendary"},
    "team": [{"tag": "#ME", "crowns": 2, "trophyChange": 30, "cards": [{"name": "Knight", "id": 1, "level": 14, "elixirCost": 3, "iconUrls": {"medium": "http://x/k.png"}}]}],
    "opponent": [{"tag": "#OPP", "name": "Rival", "crowns": 1, "cards": [{"name": "Giant", "id": 2, "level": 14}]}],
}


def test_tag_normalisation():
    assert normalize_tag("2vp922ylp") == "#2VP922YLP"
    assert normalize_tag(" #2VP922YLP ") == "#2VP922YLP"
    with pytest.raises(ApiError) as e:
        normalize_tag("#ZZZ!")
    assert e.value.code == "bad_tag"


def test_normalize_battle():
    b = normalize_battle(BATTLE)
    assert b["result"] == "win" and b["trophy_change"] == 30 and b["opp_tag"] == "#OPP" and b["deck"][0]["icon"] == "http://x/k.png"


def test_battles_are_deduplicated():
    db = DB(":memory:")
    nb = normalize_battle(BATTLE)
    assert db.save_battles("#ME", [nb]) == (1, 1)
    assert db.save_battles("#ME", [nb]) == (0, 1)
    assert len(db.battles("#ME")) == 1


def test_stats():
    nb = normalize_battle(BATTLE)
    loss = normalize_battle({**BATTLE, "battleTime": "20261201T130000.000Z", "team": [{**BATTLE["team"][0], "crowns": 0}]})
    s = stats.compute([nb, loss])
    assert s["battles"] == 2 and s["win_rate"] == 0.5 and s["by_deck"][0]["battles"] == 2


def _client(status, body):
    return CRClient("tok", "https://api.test/v1", transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))


@pytest.mark.parametrize("status,code", [(403, "forbidden"), (404, "not_found"), (429, "rate_limited"), (503, "maintenance")])
def test_api_errors_are_explicit(status, code):
    with pytest.raises(ApiError) as e:
        _client(status, {"reason": "x"}).battlelog("#ME")
    assert e.value.code == code


def test_missing_token():
    with pytest.raises(ApiError) as e:
        CRClient("", "https://api.test/v1").player("#ME")
    assert e.value.code == "api_token_missing"


def test_token_sent_only_in_header():
    seen = {}

    def h(req):
        seen["auth"], seen["url"] = req.headers.get("authorization"), str(req.url)
        return httpx.Response(200, json=[])

    CRClient("sekrit", "https://api.test/v1", transport=httpx.MockTransport(h)).battlelog("#2VP922YLP")
    assert seen["auth"] == "Bearer sekrit" and "sekrit" not in seen["url"] and "%232VP922YLP" in seen["url"]
