# RoyaleFish Analyzer

Local, Stockfish-style post-game review for Clash Royale: battle history from the official API, an interactive replay viewer,
and move evaluation with the RoyaleFish 12M checkpoint and RoyaleSim rollouts. Read **[FEASIBILITY.md](FEASIBILITY.md)** first: it states what is and is not possible.

**[Live demo](https://justinhwang24.github.io/royale-analyzer/)**: the real UI with a pre-computed coaching report for one anonymised sample game.
The engine needs your machine, so upload and analysis only work when you run it locally.

> **Important limits.** The official API gives battle *summaries*, not card placements, so your own battles (default `#2VP922YLP`) can be listed and summarised but not reviewed move-by-move.
> Move-level review needs a replay JSON (`royaleapi-battle-replay.v1`) - e.g. the public IL_Replay_1115 research dataset (anonymised). Opening hands/seed are not in such replays and are inferred.
> Engine numbers are **policy scores** or **simulator-measured tower-HP swings against a ghost opponent**, never win probabilities.
> Offline analysis only. Do not use RoyaleFish for live/ranked play.

## Setup (macOS ARM64, tested; Linux should work)

Prereqs: [uv](https://docs.astral.sh/uv/), Node 18+, the `vendor/` checkouts (RoyaleFish incl. `models/`, RoyaleSim, FirstLight_CR).
They are git submodules: `git clone --recurse-submodules https://github.com/justinhwang24/royale-analyzer`
(or `git submodule update --init` in an existing clone).

```bash
scripts/setup.sh                 # venv (Python 3.12), deps, patched native_runner copy under build/, frontend build, model smoke test
cp .env.example .env             # (setup does it) then edit CR_API_TOKEN
scripts/fetch_sample.sh          # optional: 14 MB public sample shard, checksum verified
scripts/run.sh                   # http://127.0.0.1:8000  (serves the built UI)
scripts/dev.sh                   # backend + Vite dev server on :5173
scripts/test.sh                  # 38 tests; engine tests are skipped if setup has not been run (RFA_VIDEO_TESTS=1 adds the real-video test)
```

### Clash Royale API key
Create a key at <https://developer.clashroyale.com>, registered for the **public IP of this machine**, and put it in `.env` as `CR_API_TOKEN`. It is read only by the backend and sent only in the `Authorization` header to the API host; the frontend never sees it.
Without a key the UI shows a clear "token missing" message; replay import and analysis still work. A 403 means the IP is not registered for the key.

### Review a video (what did I do wrong?)
`scripts/fetch_card_art.py` once (caches ~190 card images under `data/cards/`). Then **Review** page: upload a recording (or copy it into
`data/videos/`), choose whether you are the bottom or top player, click Review. One job reads the video, imports it as a replay, runs the
engine analysis and opens the viewer with a **Coach** panel (habits to fix ranked by measured tower-HP cost, each moment explained from the
board state, a practice drill, and how far to trust it). Everything runs locally; the coach is a rule engine (`rfa/coach.py`), not an LLM.
For video reviews the board shows **your actual recording**: clicking a moment pauses it just before your card lands and draws where you
played and the engine's better play (with its card) on the real frame. "Watch it slowly" plays the few seconds around it at 0.5×, and the
Simulation tab shows the reconstructed game instead. Keep the file in `data/videos/`, since the report streams it from there.

What the reader needs: a **portrait recording of a battle replay or spectator view** (Battle log > replay, TV Royale), where both hands, the
elixir bars and the clock are visible. Edited clips (intros, sped-up parts) are fine: timing comes from the clock. A live-battle recording only
shows your own hand and is rejected with that explanation. How it works (`rfa/video/`):
* game panel detected inside letterbox/blur bars; arena tile grid fitted from the floor tiles (river fixes the phase);
* battle clock read from digit glyph templates (`video/assets/clock_digits.npz`, rebuilt with `scripts/build_clock_templates.py`) -> piecewise video->game time;
* hand cards (4 slots + next, both players) matched against card art (grayscale + edges, multi-scale), decks voted from sparse frames,
  evolution/hero forms from their art;
* plays = changes of each player's "next" card; the played card is cross-checked with the cycle rule (it is "next" again three plays later);
  plays hidden in unreadable stretches are re-inserted from hand-slot changes / the five-distinct rule;
* placement = where new things (and the deploy marker in the player's colour) appear in the ~0.7 s after the card left the hand.
On the sample recording (2:15 edited clip, 51 plays) every play with a cycle check agreed; placements are approximate (about +-1 tile).
Not read from video: tower troop (simulated as Tower Princess), card levels (a setting, default 15), plays before the clip starts,
the final result. These are listed as caveats with every review.

### Random sample game
**Review** page > *Analyse a random sample game*: picks a random game the simulator supports from any shard under `data/datasets/`
(`scripts/fetch_sample.sh`), imports it and analyses the losing side (API: `POST /api/sample/review`).

### Using it
1. **History**: enter a tag (default `#2VP922YLP`), Refresh. Battles are stored in `data/royalefish.sqlite3` and deduplicated by (player, battle time, opponent).
2. **Replays**: import a replay JSON, or import N replays from a parquet shard under `data/` (e.g. `data/datasets/il1115/part-000000.parquet`). Choose which side to analyse (either player, including the loser) and start the analysis. Results are cached per (replay, side, checkpoint, settings).
3. **Viewer**: timeline playback, tower-HP balance graph (measured), moment panel with actual vs recommended move (card, cell, time), ranked alternatives, mistakes, fidelity banner.

### Engine settings
`.env`: `RFA_CHECKPOINT` (default `vendor/RoyaleFish/models/B-general-12m-424k.pt`), `RFA_DEVICE=auto|cpu|mps|cuda`.
Analysis knobs (UI/API): `max_moments` (8), `k` rollouts per candidate (4), `horizon` ticks (400 = 20 s). A default analysis takes ~2 minutes on an M-series Mac.
If you change the checkpoint, use one that matches `royalefish12m/meta.json` (the 12.67M family).

### Remote Linux CUDA worker (optional, untested)
On the GPU machine: same repo + `scripts/setup.sh`, `RFA_DEVICE=cuda RFA_REMOTE_WORKER_TOKEN=... uvicorn rfa.remote:worker_app --app-dir backend --host 0.0.0.0`. Locally set `RFA_REMOTE_WORKER_URL` / `RFA_REMOTE_WORKER_TOKEN`. Only the replay JSON is sent. Put it behind TLS/VPN; the token is a bearer secret.

## Layout
```
backend/rfa/engine/  simcompat (RoyaleSim adapter), reconstruct (replay -> sim, either side), encode + policy (NetB inference, masks),
                     rollout (alternative-action evaluation), analyze (pipeline)
backend/rfa/video/   screen-recording reader: layout, clock OCR, card matching, play/cycle decoding, placement, payload
backend/rfa/         main (FastAPI), crapi, db (SQLite), stats, replays (import + random sample), jobs, remote, cards, coach
frontend/            React + TypeScript + Vite
scripts/             setup / run / dev / test / fetch_sample / build_native_runtime.py
```

## Known blockers (not hidden)
* No official full-replay source for your own games; the video reader is the workaround (replay/spectator recordings only, see below).
* Public RoyaleSim wheel lacks `set_tower_troops` / `set_king_levels`: replays with Dagger Duchess / Cannoneer / Royal Chef towers are refused; Mirror-evolution decks are refused by the sim.
* `B-general-12m-424k` was trained with a command-delay bug (RoyaleFish README); its recommendations under a real 1 s delay are out of distribution.
* The upstream 16.635 `native_runner` patch disables card-table checksum checks; it is applied to a copy in `build/` only.
* Licences: RoyaleFish/FirstLight Apache-2.0, RoyaleSim MIT; the replay dataset's own LICENSE applies. Not affiliated with Supercell.

## Demo site
`scripts/export_demo.py` writes one analysed sample game (by default the most faithful reconstruction) to `frontend/demo-public/demo/`, with
local paths and your player tag scrubbed. It refuses video reviews, since those are your own recordings. `npm run build:demo` in `frontend/` builds the
static site, and `.github/workflows/pages.yml` deploys it on every push to `main` that touches `frontend/`.

