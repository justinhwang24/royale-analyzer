# Feasibility audit

Audit of `vendor/RoyaleFish`, `vendor/RoyaleSim`, `vendor/FirstLight_CR` (inspected before any implementation) and what was
verified by running code on macOS ARM64 (Python 3.12, torch 2.15 with MPS, RoyaleSim 0.1.59 wheel).
Status keys: **VERIFIED** = run here; **BLOCKED** = cannot be done with available components; **PARTIAL** = works with stated limits.

## 1. Bottom line

| Goal | Status |
|---|---|
| Load `B-general-12m-424k.pt` (12.67M params, tau 0.3439) and run inference on CPU/MPS | **VERIFIED** (CPU ~0.15 s single decision, batched cheaper; MPS used for batches) |
| Reconstruct replay states in the simulator for either player (winner or loser) | **VERIFIED**, **PARTIAL** (see 4) |
| Legal-action masking, recurrent state | **VERIFIED** (see 5) |
| Evaluate human action vs alternatives by simulator rollouts | **VERIFIED** (see 6) |
| Fetch the user's battle history from the official API | Implemented and tested against mocked HTTP; **not run live** (no API key in this environment) |
| Get the full replay (card placements) of the user's own battles | **BLOCKED** (see 3) |
| Native Clash Royale battle engine | **BLOCKED / not bundled**; not needed, RoyaleSim is used |
| Reconstruct actions from screen recordings | **PARTIAL**: replay/spectator recordings (both hands visible), see README; live-battle recordings are refused |
| Remote Linux CUDA worker | Implemented (`rfa/remote.py`), **untested** (no CUDA machine here) |

## 2. What the three repositories are

**RoyaleFish** - checkpoints + converter + RL code. `royalefish12m/model.py::NetB` is a ~12.67M-parameter transformer
(d=384, 6 layers, 8 heads) over tokens `[CLS+global, 4 hand cards + next, 3 ability buttons, play-history memory (<=160), entities (<=64)]`.
Heads: 5 card logits (wait + 4 slots), 3 ability logits (masked by a "ready" bitmask), and an 18x32 cell head conditioned on the chosen slot.
The checkpoint also holds a critic (`value.*`) and a wait/play threshold `tau`. Inputs are produced by `conversion/prepare_dataset.py::encode`
(entities: 20 features; globals: 25) and `training/league.py::encode` (history, hand, legality masks A/S). `royalefish12m/meta.json` pins vocabulary (149) and unit rows (244).
`load.py` loads the net but **not** the critic and **not** the action head logic (that is in `training/league_common.py::RLB`); the app re-implements both.

**RoyaleSim** - deterministic, integer-only Rust battle engine, MIT, exposed through the `royalesim` PyPI wheel (prebuilt `macosx_11_0_arm64`; no Rust toolchain on this machine,
so the vendored crate was not compiled). Provides `Battle.reset/step/state_json/save/load/check_deploy/set_command_delay_ticks`, 20 ticks/s, 18x32 tiles.
This is what makes reconstruction and rollouts possible without the real game.

**FirstLight_CR** - the V4 framework (Windows + Android emulator + native probe). Only its **pure-Python** `native_runner/royaleapi_replay.py` is used (replay schema
adapter, card-key resolution, hand/queue inference). No APK, probe, emulator or Supercell binary is used or required.

## 3. Replay sources (authorized / honest)

* **Official Clash Royale API** (`developer.clashroyale.com`): `/players/{tag}` and `/battlelog` (last ~25 battles): decks, crowns, trophy change, opponents. **No card placements, no timing, no replay ids.** Requires a key bound to the caller's public IP. Private/in-game replay endpoints are not part of the API and are not touched.
  => The user's own battles (`#2VP922YLP`) can be listed and analysed *statistically*, but **cannot be move-by-move reviewed from official data**. This is the central limitation.
* **Public research dataset `A1A2CV3/IL_Replay_1115`** (Hugging Face, 156,160 anonymised ranked replays, 20 Hz discrete actions, Apache-2.0 original contributions). Verified: a 14 MB shard was downloaded and its SHA-256 matched the published `SHA256SUMS`. It is **anonymised** (players are `player-1/2`, no tags, no timestamps), so a user's own battle cannot be located in it. It is used as the authorised sample for engine tests and as demonstration material.
* **User-supplied replay JSON** in `royaleapi-battle-replay.v1` (the dataset's `payload_json` shape) can be imported via the UI/API (validated; invalid files are rejected with the reason).
* The dataset's own limitations apply and are surfaced in the UI: **opening hands, card cycle and RNG seed are not in the data**. `prepare_collected_replay` chooses a deal compatible with every observed play, so the reconstructed hand/elixir state is *inferred*, not observed (`fidelity.deal_is_inferred`).
* **Screen recordings**: `rfa/video/` reads replay/spectator recordings (clock OCR, hand-card matching, cycle-checked play detection, placement from arena changes). Verified on one real 1080x1920 recording: decks and all cycle-checked plays correct, placements approximate. Tower troop, card levels, pre-clip plays and the result are not observed and are reported as caveats; a play without a detectable placement is put at a default spot and flagged. Not validated on other devices/UI skins.

## 4. Replay reconstruction: requirements and measured behaviour

Requirements found: `royalesim` with the 16.635 card table (`RF_TABLE=client160635007_20261103`, built into the 0.1.55-0.1.59 wheels); `native_runner` patched for 16.635
(`patches/native_runner_16635.diff` + `data_16635/`; `scripts/build_native_runtime.py` builds a **patched copy** under `build/`, `vendor/` stays pristine;
note that this upstream patch switches off the SHA-256 checks of the card tables, and 2 hunks that only touch training/eval scripts do not apply and are dropped).
Without the patch, 16.635 cards (e.g. Minion Giant) do not resolve and replays are rejected.

**Gaps found in the public RoyaleSim wheel** (0.1.55 and 0.1.59 alike): `Battle.set_tower_troops` and `Battle.set_king_levels`, which `convert_replay.py` calls, do not exist. `rfa/engine/simcompat.py` handles the default Tower Princess setup
and **refuses** replays with Dagger Duchess / Cannoneer / Royal Chef (`UnsupportedReplay`), and records that king-tower level tags are ignored. Mirror-evolution decks are refused by the simulator.
RoyaleFish documents RoyaleSim 0.1.55; 0.1.59 was used here and produced identical vocabulary and unit tables (verified), but byte-for-byte equality with the training-time simulator is **not** established.

Measured on the first 25 games of one shard, both sides (50 attempts): 23 reproduce every play and the crown result (`exact`), 13 reproduce all/most plays but not the crown result (`partial`), 6 `diverged`,
8 refused (6 non-Princess tower troop, 2 Mirror evolution). The UI shows this grade for every analysis; moments after the first unreproducible play are excluded from evaluation.

**Analysing either player.** `convert_replay.convert(item, win_side)` already treats the analysed side as "team 0 / bottom" and mirrors the arena when needed; the winner is not special in the code, only in the training use. `rfa/engine/reconstruct.py` generalises it, keeps both sides' recorded plays for the simulator, and records the state needed for the model at every decision.

**Command delay.** Replay ticks are the tick a card *lands*; the player decided `COMMAND_DELAY_TICKS = 20` (1.0 s) earlier (converter's `DELAY`, RoyaleSim's measured 21-22 ticks). Observations are taken at `landing - 20`; rollouts use RoyaleSim's real command delay (20 ticks) for the analysed side.
**Caveat (from RoyaleFish's own README):** the 12M checkpoints, including `B-general-12m-424k`, were trained with a bug that made RL commands land after ~1 tick instead of ~1 s. Imitation on replays is unaffected, but the policy's behaviour under a real 1 s delay is out of its training distribution. Newer checkpoints (e.g. `H-minion-giant-28-lightning-v3634`) trained with a real 1.5 s delay but are deck specialists. The UI states this next to every recommendation.

## 5. Inference requirements and action masking

Inputs to `NetB.forward(E, N, G, H, M, ready)` and masks `A` (4 affordable slots) and `S` (slots that may land on the enemy half: spells, Goblin Barrel, Miner, Drill) are rebuilt in `rfa/engine/encode.py` from simulator snapshots, copying the encoders of `prepare_dataset.py` and `league.py`. Verified: vocabulary equal to `meta.json`, 244 unit rows, checkpoint loads strict.
Masks implemented: unaffordable card -> logit -1e4; ability buttons not ready -> -1e4 (inside the net); cells: own half unless slot in `S`; plus an **exact legality pass by the simulator** (`check_deploy`) over the cells carrying the probability mass before any candidate is rolled out. Tested.
Recurrent state: the model is not an RNN; "memory" is the explicit play history (<=160 plays, own plays always, opponent plays once they are >=20 ticks old), rebuilt per decision exactly as in `league.encode`.

## 6. Evaluation method and what it does and does not mean

Policy probabilities and the critic are **training artefacts, not calibrated** (the RL critic is trained on shaped rewards; `tau` is a gate threshold). The app never shows them as win probabilities:
policy numbers are tagged POLICY, the raw critic is hidden by default and labelled "raw critic (uncalibrated, NOT a win probability)".

The "measured" evaluation is: restore the exact simulator state at the human's decision tick, apply a candidate (actual move, wait, top policy alternatives passing legality), let the **opponent replay its recorded plays (ghost)**, let the **same engine policy continue** for the analysed side with shared random seeds, and compare
**tower-HP swing after `horizon` ticks** (default 20 s after landing, 4 rollouts per candidate). Limits: the ghost opponent does not react to your changed move; the continuation is the engine, not you; k=4 is small (confidence shown via paired SEM and fraction of better rollouts); tower HP is a proxy for position, not a game-theoretic evaluation; the simulator is close but not identical to the game.
Verdicts (`mistake`/`blunder`) require a gap >= 400 HP, >= 75% of paired rollouts better and gap > 2 SEM; weaker differences are labelled unconfirmed. Heuristics (full-elixir seconds etc.) are labelled HEURISTIC.
Cost measured: ~16 s per evaluated moment on MPS; a default analysis (8 moments) takes about 2 minutes. Not every decision is rolled out; moments are chosen where the engine's policy disagrees most with the human.

## 7. Platform

macOS ARM64: torch CPU/MPS verified, royalesim wheel prebuilt. Linux CUDA: same pure-Python stack; `RFA_DEVICE=cuda` and `rfa.remote:worker_app` provided but untested. `native_runner` imports no Windows-only code on the paths used.

## 8. Not done / out of scope

No training. No live-game automation (RoyaleFish's README forbids online use and so does this project). No native engine. Video reading only for replay/spectator recordings. No live official-API run (requires the user's key).
