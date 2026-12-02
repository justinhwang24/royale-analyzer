#!/usr/bin/env bash
# One-shot setup: Python 3.12 venv, dependencies, 16.635 native_runner copy, frontend build.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
[ -f .env ] || { cp .env.example .env; echo "created .env - add CR_API_TOKEN"; }
for f in vendor/RoyaleFish/models/B-general-12m-424k.pt vendor/RoyaleFish/data_16635/manifest.json vendor/FirstLight_CR/native_runner/royaleapi_replay.py; do
  [ -e "$f" ] || { echo "missing $f (vendor checkout incomplete)"; exit 1; }
done
.venv/bin/python scripts/build_native_runtime.py
if command -v npm >/dev/null; then (cd frontend && npm install && npm run build); else echo "npm not found: frontend not built"; fi
.venv/bin/python -c "import sys; sys.path.insert(0,'backend'); from rfa.engine.policy import Policy; from rfa.config import Settings; s=Settings.load(); print(Policy(s.checkpoint,'cpu').info())"
echo "setup ok. run: scripts/run.sh   test: scripts/test.sh   sample data: scripts/fetch_sample.sh"
