#!/usr/bin/env python3
"""Build build/native_runtime/native_runner: a patched COPY of vendor/FirstLight_CR/native_runner for card data 16.635.

Steps (vendor/ is never modified):
  1. copy native_runner/ (pure-Python replay adapter + card catalogue loaders)
  2. apply vendor/RoyaleFish/patches/native_runner_16635.diff   (RoyaleFish's documented 16.635 source patch)
  3. overlay vendor/RoyaleFish/data_16635/* onto native_runner/data/competitive/

NOTE: that upstream patch relaxes several integrity checks (SHA-256 verification of the card tables is switched
off, `# fl16`). It is only used for replay-to-card-id mapping here; no game binary, probe or native engine
is built or loaded (patches/probe_x86_64_16635.diff is deliberately not applied).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "vendor" / "FirstLight_CR" / "native_runner"
PATCH = ROOT / "vendor" / "RoyaleFish" / "patches" / "native_runner_16635.diff"
DATA = ROOT / "vendor" / "RoyaleFish" / "data_16635"
OUT = ROOT / "build" / "native_runtime"


def main() -> int:
    for p in (SRC, PATCH, DATA):
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 1
    if OUT.exists():
        shutil.rmtree(OUT)
    dst = OUT / "native_runner"
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__", "probe", "tests", "*.ps1", "*.sh"))
    r = subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-d", str(dst), "-i", str(PATCH)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    rejects = sorted(dst.rglob("*.rej"))
    # Hunks that only touch the PPO training code (training/) are irrelevant for replay conversion.
    # (`Oops.rej` is the one hunk for a head-to-head evaluation script that does not exist in this checkout.)
    fatal = [x for x in rejects if "training" not in x.relative_to(dst).parts and not (x.name == "Oops.rej" and "resume identity" in x.read_text())]
    if fatal or (r.returncode != 0 and not rejects):
        print(r.stdout, r.stderr, file=sys.stderr)
        print("patch failed: " + ", ".join(str(x) for x in fatal), file=sys.stderr)
        return 1
    for x in rejects:
        x.unlink()
    comp = dst / "data" / "competitive"
    for f in DATA.iterdir():
        shutil.copy2(f, comp / f.name)
    (OUT / "BUILT_FROM").write_text(f"{SRC}\n{PATCH}\n{DATA}\n")
    print(f"built {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
