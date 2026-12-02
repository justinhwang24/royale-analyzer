#!/usr/bin/env bash
# backend on :8000 and Vite dev server on :5173 (proxying /api)
cd "$(dirname "$0")/.."
.venv/bin/python backend/run.py & BE=$!
trap "kill $BE" EXIT
(cd frontend && npm run dev)
