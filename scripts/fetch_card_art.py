"""Cache card art (base + evolution/hero forms) under data/cards/ for the video detector. Public images, ~190 small PNGs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from rfa.cards import fetch_all_art  # noqa: E402

print(json.dumps(fetch_all_art(), indent=1))
