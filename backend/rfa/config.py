"""Paths and settings. Secrets come from .env and never leave the backend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor"
DATA_DIR = Path(os.environ.get("RFA_DATA_DIR", ROOT / "data"))

# 16.635 card table, mandatory for the 12M checkpoints (vendor/RoyaleFish/conversion/README.md).
RF_TABLE = "client160635007_20261103"
# Command delay the converter and the replay data use: the replay tick is the tick a card lands, the player
# decided DELAY ticks (1.0 s) earlier.
COMMAND_DELAY_TICKS = 20


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    cr_token: str
    cr_base: str
    default_tag: str
    checkpoint: Path
    device: str
    db_path: Path
    remote_url: str
    remote_token: str

    @staticmethod
    def load() -> "Settings":
        ck = Path(os.environ.get("RFA_CHECKPOINT") or "vendor/RoyaleFish/models/B-general-12m-424k.pt")
        if not ck.is_absolute():
            ck = ROOT / ck
        return Settings(
            cr_token=os.environ.get("CR_API_TOKEN", "").strip(),
            cr_base=os.environ.get("CR_API_BASE", "https://api.clashroyale.com/v1").rstrip("/"),
            default_tag=os.environ.get("DEFAULT_PLAYER_TAG", "#2VP922YLP"),
            checkpoint=ck,
            device=os.environ.get("RFA_DEVICE", "auto"),
            db_path=Path(os.environ.get("RFA_DB", DATA_DIR / "royalefish.sqlite3")),
            remote_url=os.environ.get("RFA_REMOTE_WORKER_URL", "").rstrip("/"),
            remote_token=os.environ.get("RFA_REMOTE_WORKER_TOKEN", ""),
        )


def native_runtime() -> Path:
    """Folder that contains the V4 framework's `native_runner` package (pure Python parts are used only)."""
    if os.environ.get("NATIVE_RUNTIME"):
        return Path(os.environ["NATIVE_RUNTIME"])
    built = ROOT / "build" / "native_runtime"
    return built if (built / "native_runner").exists() else VENDOR / "FirstLight_CR"
