"""Card list (RoyaleAPI keys) with cost and type, and the local card-art cache used by the video detector and the UI.

The key list is every card that appears in the IL_Replay_1115 decks (123 base cards); costs and types come from the
engine's own card catalog (FirstLight_CR `card_specs`), so they agree with what the simulator will do.
"""
from __future__ import annotations

from pathlib import Path

import httpx

from .config import DATA_DIR

# key: (type, elixir).  type is one of troop / building / spell / hero (champion).
CARDS: dict[str, tuple[str, int]] = {
    "archer-queen": ("hero", 5), "archers": ("troop", 3), "arrows": ("spell", 3), "baby-dragon": ("troop", 4), "balloon": ("troop", 5),
    "bandit": ("troop", 3), "barbarian-barrel": ("spell", 2), "barbarian-hut": ("building", 6), "barbarians": ("troop", 5), "bats": ("troop", 2),
    "battle-healer": ("troop", 4), "battle-ram": ("troop", 4), "berserker": ("troop", 2), "bomb-tower": ("building", 4), "bomber": ("troop", 2),
    "boss-bandit": ("hero", 6), "bowler": ("troop", 5), "cannon": ("building", 3), "cannon-cart": ("troop", 5), "clone": ("spell", 3),
    "dark-prince": ("troop", 4), "dart-goblin": ("troop", 3), "earthquake": ("spell", 3), "electro-dragon": ("troop", 5), "electro-giant": ("troop", 7),
    "electro-spirit": ("troop", 1), "electro-wizard": ("troop", 4), "elite-barbarians": ("troop", 6), "elixir-collector": ("building", 6),
    "elixir-golem": ("troop", 3), "executioner": ("troop", 5), "fire-spirit": ("troop", 1), "fireball": ("spell", 4), "firecracker": ("troop", 3),
    "fisherman": ("troop", 3), "flying-machine": ("troop", 4), "freeze": ("spell", 4), "furnace": ("building", 4), "giant": ("troop", 5),
    "giant-skeleton": ("troop", 6), "giant-snowball": ("spell", 2), "goblin-barrel": ("spell", 3), "goblin-cage": ("building", 4),
    "goblin-curse": ("spell", 2), "goblin-demolisher": ("troop", 4), "goblin-drill": ("building", 4), "goblin-gang": ("troop", 3),
    "goblin-giant": ("troop", 6), "goblin-hut": ("building", 4), "goblin-machine": ("troop", 5), "goblins": ("troop", 2), "goblinstein": ("hero", 5),
    "golden-knight": ("hero", 4), "golem": ("troop", 8), "graveyard": ("spell", 5), "guards": ("troop", 3), "heal-spirit": ("spell", 1),
    "hog-rider": ("troop", 4), "hunter": ("troop", 4), "ice-golem": ("troop", 2), "ice-spirit": ("troop", 1), "ice-wizard": ("troop", 3),
    "inferno-dragon": ("troop", 4), "inferno-tower": ("building", 5), "knight": ("troop", 3), "lava-hound": ("troop", 7), "lightning": ("spell", 6),
    "little-prince": ("hero", 3), "lumberjack": ("troop", 4), "magic-archer": ("troop", 4), "mega-knight": ("troop", 7), "mega-minion": ("troop", 3),
    "mighty-miner": ("hero", 4), "miner": ("troop", 3), "mini-pekka": ("troop", 4), "minion-giant": ("troop", 4), "minion-horde": ("troop", 5),
    "minions": ("troop", 3), "mirror": ("spell", 1), "monk": ("hero", 5), "mortar": ("building", 4), "mother-witch": ("troop", 4),
    "musketeer": ("troop", 4), "night-witch": ("troop", 4), "pekka": ("troop", 7), "phoenix": ("troop", 4), "poison": ("spell", 4),
    "prince": ("troop", 5), "princess": ("troop", 3), "rage": ("spell", 2), "ram-rider": ("troop", 5), "rascals": ("troop", 5), "rocket": ("spell", 6),
    "ronin": ("troop", 5), "royal-delivery": ("spell", 3), "royal-ghost": ("troop", 3), "royal-giant": ("troop", 6), "royal-hogs": ("troop", 5),
    "royal-recruits": ("troop", 7), "rune-giant": ("troop", 4), "skeleton-army": ("troop", 3), "skeleton-barrel": ("troop", 3),
    "skeleton-dragons": ("troop", 4), "skeleton-king": ("hero", 4), "skeletons": ("troop", 1), "sparky": ("troop", 6), "spear-goblins": ("troop", 2),
    "spirit-empress": ("spell", 6), "suspicious-bush": ("troop", 2), "tesla": ("building", 4), "the-log": ("spell", 2), "three-musketeers": ("troop", 9),
    "tombstone": ("building", 3), "tornado": ("spell", 3), "valkyrie": ("troop", 4), "vines": ("spell", 3), "void": ("spell", 5),
    "wall-breakers": ("troop", 2), "witch": ("troop", 5), "wizard": ("troop", 5), "x-bow": ("building", 6), "zap": ("spell", 2), "zappies": ("troop", 4),
}
# Evolution (-ev1) and hero (-hero) forms seen in the dataset; their hand art differs from the base card.
VARIANTS = [
    "archers-ev1", "baby-dragon-ev1", "balloon-hero", "barbarian-barrel-hero", "barbarians-ev1", "bats-ev1", "battle-ram-ev1", "berserker-hero",
    "bomber-ev1", "bowler-hero", "cannon-ev1", "dark-prince-hero", "dart-goblin-ev1", "electro-dragon-ev1", "electro-giant-ev1",
    "electro-wizard-hero", "elite-barbarians-ev1", "executioner-ev1", "firecracker-ev1", "furnace-ev1", "giant-ev1", "giant-hero",
    "giant-snowball-ev1", "goblin-barrel-ev1", "goblin-cage-ev1", "goblin-drill-ev1", "goblin-giant-ev1", "goblins-hero", "hunter-ev1",
    "ice-golem-hero", "ice-spirit-ev1", "ice-wizard-hero", "inferno-dragon-ev1", "knight-ev1", "knight-hero", "lumberjack-ev1",
    "magic-archer-hero", "mega-knight-ev1", "mega-minion-hero", "mini-pekka-hero", "minion-horde-ev1", "mirror-ev1", "mortar-ev1",
    "musketeer-ev1", "musketeer-hero", "pekka-ev1", "princess-ev1", "royal-ghost-ev1", "royal-giant-ev1", "royal-hogs-ev1",
    "royal-recruits-ev1", "skeleton-army-ev1", "skeleton-barrel-ev1", "skeletons-ev1", "tesla-ev1", "tombstone-hero", "valkyrie-ev1",
    "valkyrie-hero", "wall-breakers-ev1", "witch-ev1", "wizard-ev1", "wizard-hero", "zap-ev1",
]
# Cards that may be deployed on the enemy half (besides spells), as in the engine's "S" mask.
ANYWHERE = {"miner", "goblin-drill", "goblin-barrel"}
OWN_HALF_SPELLS = {"royal-delivery", "heal-spirit"}  # spells that may only be cast on your own half

CDN = "https://cdn.royaleapi.com/static/img/cards-150/{key}.png"


def base_key(key: str) -> str:
    return key.removesuffix("-ev1").removesuffix("-hero")


def card_type(key: str) -> str:
    return CARDS.get(base_key(key), ("troop", 0))[0]


def cost(key: str) -> int:
    return CARDS.get(base_key(key), ("troop", 0))[1]


def can_deploy_anywhere(key: str) -> bool:
    k = base_key(key)
    return (card_type(k) == "spell" and k not in OWN_HALF_SPELLS) or k in ANYWHERE


def art_dir() -> Path:
    return DATA_DIR / "cards"


def art_path(key: str) -> Path:
    return art_dir() / f"{key}.png"


def fetch_art(key: str, client: httpx.Client | None = None) -> Path | None:
    """Download one card image into the local cache (the same cache the UI's /api/cards/image uses)."""
    p = art_path(key)
    if p.exists():
        return p
    c = client or httpx.Client(timeout=10, headers={"User-Agent": "royalefish-analyzer"})
    try:
        r = c.get(CDN.format(key=key))
    except httpx.HTTPError:
        return None
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(r.content)
    return p


def fetch_all_art() -> dict:
    got, missing = [], []
    with httpx.Client(timeout=10, headers={"User-Agent": "royalefish-analyzer"}) as c:
        for k in list(CARDS) + VARIANTS:
            (got if fetch_art(k, c) else missing).append(k)
    return {"cached": len(got), "missing": missing}


def available_art() -> dict[str, Path]:
    return {k: art_path(k) for k in list(CARDS) + VARIANTS if art_path(k).exists()}
