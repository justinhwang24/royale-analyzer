import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


def pytest_configure(config):
    config.addinivalue_line("markers", "engine: needs the checkpoint, royalesim and the built 16.635 runtime (scripts/setup.sh)")


def _engine_ready() -> bool:
    return (ROOT / "vendor/RoyaleFish/models/B-general-12m-424k.pt").exists() and (ROOT / "build/native_runtime/native_runner").exists()


def pytest_collection_modifyitems(config, items):
    if _engine_ready():
        return
    skip = pytest.mark.skip(reason="engine prerequisites missing: run scripts/setup.sh")
    for it in items:
        if "engine" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def good_replay() -> str:
    return (FIX / "replay_good.json").read_text()


@pytest.fixture(scope="session")
def tower_troop_replay() -> str:
    return (FIX / "replay_tower_troop.json").read_text()


@pytest.fixture(scope="session")
def policy():
    from rfa.engine.policy import Policy

    return Policy(ROOT / "vendor/RoyaleFish/models/B-general-12m-424k.pt", "cpu")
