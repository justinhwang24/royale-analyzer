"""Alternative-action evaluation by simulator rollouts.

Protocol (all of it is *measured in the simulator*, none of it is a win probability):
  1. Restore the exact simulator state at the decision tick `d` (the tick the human decided; the card landed at
     `d + 20`, the command delay of the replay data).
  2. Apply a candidate action at `d` under the real 20-tick command delay (or do nothing for the 'wait' candidate).
  3. The opponent is a *ghost*: it repeats its recorded plays at their recorded landing ticks (card identity decides
     the hand slot; plays that cannot be made are skipped). It does not react to the changed situation.
  4. The analysed side continues with the engine policy (same checkpoint, sampled at T=0.5, legality masked
     by the simulator), identical for every candidate, so candidates differ only in the action at `d`.
  5. After `horizon` ticks past the landing, score = enemy tower HP lost - own tower HP lost (relative to `d`).
Candidates share random seeds (common random numbers) so differences between candidates are paired.
"""
from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from ..config import COMMAND_DELAY_TICKS
from . import simcompat
from .encode import build_obs, tables
from .policy import Policy
from .reconstruct import Decision, Reconstruction, _name_of, _snapshot, base_key, plan_command

DELAY = COMMAND_DELAY_TICKS
DECISION_TICKS = 10
CELL_W, CELL_H = 18, 32


@dataclass
class Candidate:
    cid: str
    kind: str  # 'card' | 'wait' | 'ability'
    slot: int = -1
    card: str | None = None
    cell: tuple[int, int] | None = None  # (x, y) tile
    policy_prob: float = 0.0  # joint policy probability (uncalibrated)
    is_actual: bool = False

    def label(self) -> str:
        if self.kind == "wait":
            return "wait"
        if self.kind == "ability":
            return f"ability {self.slot}"
        return f"{self.card} @ ({self.cell[0]},{self.cell[1]})"


@dataclass
class Outcome:
    score: float
    own_lost: int
    enemy_lost: int
    crowns_for: int
    crowns_against: int
    model_plays: int
    valid: bool = True


class _Run:
    def __init__(self, rec: Reconstruction, dec: Decision, cand: Candidate, seed: int, horizon: int, rs, ghost_items):
        self.rec, self.dec, self.cand, self.rs = rec, dec, cand, rs
        self.b = simcompat.acquire(rec.names)  # reused battles: load() replaces the whole state
        self.b.load(dec.blob)
        self.SUB = rs.SUBTILE_PER_MILLITILE
        self.end_tick = dec.d + DELAY + horizon
        self.rng = np.random.default_rng(seed)
        self.queue = [deque(), deque()]
        self.ghost = ghost_items  # dict tick -> list of play tuples
        self.history = [h for h in rec.history if h[0] <= dec.d]
        self.stats = Counter()
        self.model_plays = 0
        self.valid = True
        self.done = False
        self.deferred = None
        self.NAME_OF = _name_of()
        self.key_of = {n: base_key(n) for n in rec.names}
        self.ef = {n: i for i, n in enumerate(rs.ENTITY_FIELDS)}
        for team, items in dec.pending_ghost:
            for it in items:
                self.queue[team].append(it)
        self.own_hp0 = sum(max(0, v) for v in dec.snap["players"][0][3])
        self.enemy_hp0 = sum(max(0, v) for v in dec.snap["players"][1][3])
        self.crowns0 = None
        self.next_model_tick = dec.d  # first decision is the candidate itself

    # -- helpers ---------------------------------------------------------------------------------------------
    def play_form(self, st_player, card_idx: int, name: str) -> int:
        if self.rec.my_forms.get(name) == 2:
            return 2
        for row in st_player["evo"]:
            if row[0] == card_idx and row[2]:
                return 1
        return 0

    def legal_cells(self, slot: int, cell_prob: np.ndarray, mass: float = 0.995, limit: int = 120):
        """Sim-legal cells with their policy mass (masking illegal placements; renormalised by the caller)."""
        order = np.argsort(-cell_prob)
        out, tot = [], 0.0
        for c in order[:limit]:
            p = float(cell_prob[c])
            if p <= 0:
                break
            x, y = int(c) % CELL_W, int(c) // CELL_W
            if self.rs.DEPLOY_REASONS[self.b.check_deploy(0, slot, (x * 1000 + 500) * self.SUB, (y * 1000 + 500) * self.SUB)] == "OK":
                out.append((int(c), p))
            tot += p
            if tot >= mass and out:
                break
        return out

    def issue_card(self, slot: int, cell: tuple[int, int]):
        """Queue a card command for the next tick (real command delay applies)."""
        x, y = (cell[0] * 1000 + 500) * self.SUB, (cell[1] * 1000 + 500) * self.SUB
        return (0, slot, x, y)

    # -- stepping --------------------------------------------------------------------------------------------
    def tick_step(self, t: int, model_cmd):
        """Advance one tick. model_cmd: a (team, slot, x, y) command to send now under the command delay, or None."""
        rs, SUB = self.rs, self.SUB
        for x in self.ghost.get(t, []):
            self.queue[x[1]].append((t, x))
        cmds, meta = [], []
        need_state = bool(self.queue[0] or self.queue[1])
        st = json.loads(self.b.state_json()) if need_state else None
        own_ghost = False
        for team in (0, 1):
            while self.queue[team] and t - self.queue[team][0][0] > 60:
                self.queue[team].popleft()
                self.stats["ghost_dropped"] += 1
            if not self.queue[team]:
                continue
            origin, x = self.queue[team][0]
            pc = plan_command(rs, self.b, SUB, self.rec.names, self.NAME_OF, self.key_of, team, x, st["players"][team], self.stats)
            if pc is None:
                continue
            cmds.append(pc[0]); meta.append(("ghost", team) + pc[1][1:])
            own_ghost = own_ghost or team == 0
        mc = model_cmd
        if mc is not None and own_ghost:
            self.deferred = mc  # one-tick conflict: send the model command on the next tick
            mc = None
        if mc is not None:
            cmds.append(mc); meta.append(("model", 0))
        self.b.set_command_delay_ticks(0 if own_ghost else DELAY, 0)
        res = self.b.step(cmds, 1) if cmds else self.b.step([], 1)
        for m, q, r in zip(meta, cmds, res or []):
            ok = r[1] == 0
            if m[0] == "ghost":
                if ok:
                    self.queue[m[1]].popleft()
                    if q[1] < 4 and st is not None:  # card play: remember it for the model's history
                        h = st["players"][m[1]]["hand"][q[1]]
                        nm = self.rec.names[h]
                        self.history.append((t - DELAY, m[1], nm, self.play_form(st["players"][m[1]], h, nm), q[2] // SUB, q[3] // SUB))
            else:
                if ok:
                    self.model_plays += 1
                else:
                    self.stats["model_refused"] += 1
                    if t == self.dec.d:
                        self.valid = False
        return res

    def finish(self) -> Outcome:
        st = json.loads(self.b.state_json())
        own = sum(max(0, v) for v in st["players"][0]["tower_hp"])
        en = sum(max(0, v) for v in st["players"][1]["tower_hp"])
        own_lost, en_lost = max(0, self.own_hp0 - own), max(0, self.enemy_hp0 - en)
        c0, c1 = st["players"][0].get("crowns", 0), st["players"][1].get("crowns", 0)
        return Outcome(float(en_lost - own_lost), int(own_lost), int(en_lost), int(c0), int(c1), self.model_plays, self.valid)


def _ghost_items(rec: Reconstruction, d: int):
    """Scripted plays still to happen from tick d: all of the opponent's, and only those of our side that were
    already committed before d (landing before d + DELAY)."""
    out: dict[int, list] = {}
    for land, plays in rec.ghost:
        if land < d:
            continue
        for p in plays:
            if p[1] == 1 or land < d + DELAY:
                out.setdefault(land, []).append(p)
    return out


def run_candidates(rec: Reconstruction, dec: Decision, cands: list[Candidate], policy: Policy, k: int = 4, horizon: int = 400,
                   seed: int = 0, progress=None) -> dict[str, list[Outcome]]:
    """Lockstep rollouts for every (candidate, seed). Returns outcomes per candidate id (ordered by seed index)."""
    return run_many(rec, [(dec, cands, seed)], policy, k, horizon, progress)[0]


def run_many(rec: Reconstruction, jobs: list[tuple[Decision, list[Candidate], int]], policy: Policy, k: int = 4, horizon: int = 400,
             progress=None) -> list[dict[str, list[Outcome]]]:
    """Rollouts for several decisions at once: every (decision, candidate, seed) run advances in lockstep, so the
    policy is asked once per decision step for all of them (one big batch instead of many small ones). Each run is
    independent and seeded exactly as if its decision were evaluated alone."""
    for dec, _, _ in jobs:
        if dec.blob is None:
            raise ValueError("decision has no simulator snapshot")
    rs = simcompat.royalesim()
    tables()
    runs: list[tuple[int, Candidate, int, _Run]] = []
    for ji, (dec, cands, seed) in enumerate(jobs):
        ghost = _ghost_items(rec, dec.d)
        for cand in cands:
            for si in range(k):
                runs.append((ji, cand, si, _Run(rec, dec, cand, seed * 1000 + si, horizon, rs, ghost)))
    span = DELAY + horizon
    pending_cmd: dict[int, object] = {}
    try:
        for r in range(span):
            # --- decisions (model continuation) --------------------------------------------------------------
            want, obs_list = [], []
            for idx, (ji, cand, si, run) in enumerate(runs):
                if run.done:
                    continue
                if run.deferred is not None:
                    pending_cmd[idx], run.deferred = run.deferred, None
                    continue
                t = run.dec.d + r
                if r == 0:
                    if cand.kind == "card":
                        pending_cmd[idx] = run.issue_card(cand.slot, cand.cell)
                        form = rec.my_forms.get(cand.card, 0) if rec.my_forms.get(cand.card) == 2 else _form_from_snap(run.dec, rec, cand.slot)
                        run.history.append((t, 0, cand.card, form, cand.cell[0] * 1000 + 500, cand.cell[1] * 1000 + 500))
                    elif cand.kind == "ability":
                        pending_cmd[idx] = (0, 4 + cand.slot, 0, 0)
                    continue
                if r % DECISION_TICKS != 0:
                    continue
                snap, st = _snapshot(run.b, run.ef, run.SUB, rec.utypes)
                if st["game_over"]:
                    run.done = True
                    continue
                me = st["players"][0]
                if me["pending"]:
                    continue
                can = any(c * 1000 <= me["elixir_milli"] for c in me["hand_costs"]) or any(a[0] and a[2] * 1000 <= me["elixir_milli"] for a in me["abilities"])
                if not can:
                    continue
                want.append((idx, snap, st, t))
                obs_list.append(build_obs(snap, rec.names, rec.my_forms, run.history, list(me["hand_costs"])))
            if obs_list:
                outs = policy.infer(obs_list)
                for (idx, snap, st, t), o in zip(want, outs):
                    ji, cand, si, run = runs[idx]
                    kind, i, cell = policy.sample(o, run.rng)
                    if kind == "card":
                        legal = run.legal_cells(i, o.cell_prob[i])
                        if not legal:
                            continue
                        ps = np.array([p for _, p in legal], np.float64)
                        c = legal[int(run.rng.choice(len(legal), p=ps / ps.sum()))][0]
                        pending_cmd[idx] = run.issue_card(i, (c % CELL_W, c // CELL_W))
                        nm = rec.names[st["players"][0]["hand"][i]]
                        run.history.append((t, 0, nm, run.play_form(st["players"][0], st["players"][0]["hand"][i], nm), (c % CELL_W) * 1000 + 500, (c // CELL_W) * 1000 + 500))
                    elif kind == "ability":
                        if st["players"][0]["abilities"][i][0]:
                            pending_cmd[idx] = (0, 4 + i, 0, 0)
            # --- advance every run one tick -------------------------------------------------------------------
            for idx, (ji, cand, si, run) in enumerate(runs):
                if not run.done:
                    run.tick_step(run.dec.d + r, pending_cmd.pop(idx, None))
            if progress:
                progress(r, span)
        out: list[dict[str, list[Outcome]]] = [{c.cid: [] for c in cands} for _, cands, _ in jobs]
        for ji, cand, si, run in runs:
            out[ji][cand.cid].append(run.finish())
        return out
    finally:
        for _, _, _, run in runs:
            simcompat.release(run.b, rec.names)


def _form_from_snap(dec: Decision, rec: Reconstruction, slot: int) -> int:
    pl = dec.snap["players"][0]
    h = pl[1][slot]
    name = rec.names[h]
    if rec.my_forms.get(name) == 2:
        return 2
    for row in pl[4]:
        if row[0] == h and row[2]:
            return 1
    return 0


def summarize(outcomes: dict[str, list[Outcome]], actual_id: str | None) -> dict[str, dict]:
    res = {}
    base = [o.score for o in outcomes.get(actual_id, [])] if actual_id else []
    for cid, outs in outcomes.items():
        sc = np.array([o.score for o in outs], np.float64)
        d = {"n": len(outs), "mean": float(sc.mean()), "sd": float(sc.std(ddof=1)) if len(sc) > 1 else 0.0,
             "own_lost": float(np.mean([o.own_lost for o in outs])), "enemy_lost": float(np.mean([o.enemy_lost for o in outs])),
             "invalid": int(sum(1 for o in outs if not o.valid)), "scores": [float(x) for x in sc]}
        d["sem"] = d["sd"] / np.sqrt(len(sc)) if len(sc) > 1 else 0.0
        if base and cid != actual_id and len(base) == len(sc):
            diff = sc - np.array(base)
            d["diff_vs_actual"] = float(diff.mean())
            d["diff_sem"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
            d["frac_better"] = float((diff > 0).mean())
        res[cid] = d
    return res
