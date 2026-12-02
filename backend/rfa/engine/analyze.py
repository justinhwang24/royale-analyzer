"""Full analysis of one replay for one side.

Two kinds of output are kept strictly apart (`kind` field in every result item):
  * 'measured'  - numbers produced by simulator rollouts (tower-HP swing, paired over shared seeds) or read from the
                  reconstructed simulator state;
  * 'policy'    - raw outputs of the checkpoint (action probabilities at T=0.5, raw critic value). These are NOT
                  win probabilities and are not calibrated;
  * 'heuristic' - rules of thumb computed by this app (elixir leaks, ...), never from the engine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import COMMAND_DELAY_TICKS
from .encode import build_obs
from .policy import Policy
from .reconstruct import Decision, Reconstruction, reconstruct
from .rollout import Candidate, run_many, summarize

ANALYSIS_VERSION = 6  # 6: towers forced to the video HP; 5: every play rated; 4: video sync check (fidelity.video_sync, decisions/moments 'synced')
MISTAKE_HP = 400  # about one tower hit; smaller measured differences are reported but not called mistakes


@dataclass
class Settings:
    max_moments: int = 8  # with all_plays: how many "you should have played here" waits to test as well
    all_plays: bool = True  # rate every play, not only the ones the engine finds surprising
    batch: int = 6  # decisions whose rollouts run together (bigger policy batches)
    k: int = 4
    horizon: int = 400
    top_alternatives: int = 4
    min_gap_ticks: int = 60


def _cell_xy(c: int) -> tuple[int, int]:
    return c % 18, c // 18


def top_actions(rec: Reconstruction, dec: Decision, o, n: int = 5) -> list[dict]:
    """Top joint (card, cell) policy actions, cells at least 2 tiles apart per card."""
    res = []
    for slot in range(4):
        ps = o.p_slot[slot]
        if ps < 0.01:
            continue
        cp = o.cell_prob[slot]
        picked: list[int] = []
        for c in np.argsort(-cp)[:80]:
            x, y = _cell_xy(int(c))
            if all(abs(x - _cell_xy(q)[0]) + abs(y - _cell_xy(q)[1]) >= 3 for q in picked):
                picked.append(int(c))
            if len(picked) >= 2:
                break
        for c in picked:
            res.append({"type": "card", "slot": slot, "card": dec.hand_names[slot], "cell": list(_cell_xy(c)), "p": float(ps * cp[c])})
    for i, p in enumerate(o.p_button):
        if p >= 0.01:
            res.append({"type": "ability", "button": i, "p": float(p)})
    res.sort(key=lambda r: -r["p"])
    return res[:n]


def actual_prob(dec: Decision, o) -> float | None:
    a = dec.action
    if a is None:
        return float(o.p_wait)
    if a["type"] == "card":
        slot = dec.hand_names.index(a["card"]) if a["card"] in dec.hand_names else None
        if slot is None:
            return None
        cx, cy = a["cell"]
        return float(o.p_slot[slot] * o.cell_prob[slot][cy * 18 + cx])
    return float(o.p_button[a["button"]]) if a["button"] < 3 else None


def analyze(payload_text: str, side: int, policy: Policy, settings: Settings | None = None, progress: Callable[[str, float], None] | None = None) -> dict:
    st = settings or Settings()
    prog = progress or (lambda *_: None)
    t0 = time.time()
    prog("reconstructing replay", 0.02)
    rec = reconstruct(payload_text, side)
    trust_until = rec.fidelity["first_dropped_tick"]
    vs = rec.fidelity.get("video_sync") or {}
    sync_until = int(vs["diverged_at_s"] * 20) if vs.get("diverged_at_s") is not None else None  # board differs from the video after this
    prog("running policy over every decision", 0.15)
    obs = [build_obs(d.snap, rec.names, rec.my_forms, [h for h in rec.history if h[0] <= d.d], d.hand_costs) for d in rec.decisions]
    outs = policy.infer(obs)
    dec_rows, scored = [], []
    for d, o in zip(rec.decisions, outs):
        ta = top_actions(rec, d, o)
        pa = actual_prob(d, o)
        trusted = trust_until is None or d.d < trust_until
        row = {"d": d.d, "land": d.land, "kind": d.kind, "trusted": trusted, "synced": sync_until is None or d.d < sync_until, "actual": d.action, "p_actual": pa, "p_wait": o.p_wait,
               "top": ta[:3], "critic_raw": o.value, "elixir": d.snap["players"][0][0] / 1000, "hand": d.hand_names}
        dec_rows.append(row)
        if not trusted:
            continue
        # How surprising is the human's choice for the engine? 1 - p(actual) for plays, p(play) for waits.
        if d.kind == "act":
            surprise = 1.0 - (pa or 0.0) if pa is not None else 0.5
        else:
            surprise = (1.0 - o.p_wait) * 0.8
        if (st.all_plays and d.kind == "act") or (surprise > 0.5 and (d.kind == "act" or ta)):
            scored.append((surprise, d, o, row))
    scored.sort(key=lambda x: -x[0])
    chosen: list[tuple] = []
    if st.all_plays:
        chosen = [x for x in scored if x[1].kind == "act"]
        for item in (x for x in scored if x[1].kind != "act"):
            if sum(c[1].kind != "act" for c in chosen) >= st.max_moments:
                break
            if all(abs(item[1].d - c[1].d) >= st.min_gap_ticks for c in chosen):
                chosen.append(item)
    else:
        for item in scored:
            if all(abs(item[1].d - c[1].d) >= st.min_gap_ticks for c in chosen):
                chosen.append(item)
            if len(chosen) >= st.max_moments:
                break
    chosen.sort(key=lambda x: x[1].d)
    moments = []
    if chosen:
        prog("re-running reconstruction with simulator snapshots", 0.3)
        rec2 = reconstruct(payload_text, side, blob_ticks={c[1].d for c in chosen})
        by_d = {d.d: d for d in rec2.decisions}
        import json as _json  # noqa: PLC0415

        from . import simcompat  # noqa: PLC0415

        rs = simcompat.royalesim()
        SUB = rs.SUBTILE_PER_MILLITILE
        jobs = []
        for mi, (surprise, d0, o, row) in enumerate(chosen):
            d = by_d[d0.d]
            cands = []
            if d.action and d.action["type"] == "card":
                a = d.action
                cands.append(Candidate("actual", "card", a["slot"], a["card"], tuple(a["cell"]), actual_prob(d, o) or 0.0, True))
            elif d.action and d.action["type"] == "ability":
                cands.append(Candidate("actual", "ability", d.action["button"], None, None, 0.0, True))
            else:
                cands.append(Candidate("actual", "wait", policy_prob=o.p_wait, is_actual=True))
            seen = {(cands[0].kind, cands[0].slot, cands[0].cell)}
            if cands[0].kind != "wait":
                cands.append(Candidate("wait", "wait", policy_prob=o.p_wait))
            # legality gate: the simulator's own deploy check at the decision state, and the elixir mask
            chk = simcompat.acquire(rec2.names)
            try:
                chk.load(d.blob)
                for a in top_actions(rec2, d, o, n=st.top_alternatives + 3):
                    if a["type"] == "card":
                        key = ("card", a["slot"], tuple(a["cell"]))
                        if key in seen or d.hand_costs[a["slot"]] * 1000 > d.snap["players"][0][0]:
                            continue
                        ok = rs.DEPLOY_REASONS[chk.check_deploy(0, a["slot"], (a["cell"][0] * 1000 + 500) * SUB, (a["cell"][1] * 1000 + 500) * SUB)] == "OK"
                        if not ok:
                            continue
                        seen.add(key)
                        cands.append(Candidate(f"alt{len(cands)}", "card", a["slot"], a["card"], tuple(a["cell"]), a["p"]))
                    if len(cands) >= st.top_alternatives + 2:
                        break
            finally:
                simcompat.release(chk, rec2.names)
            jobs.append((d, cands, mi, surprise, o))
        results = []
        for bi in range(0, len(jobs), max(1, st.batch)):
            grp = jobs[bi:bi + max(1, st.batch)]
            prog(f"rollouts for plays {bi + 1}-{bi + len(grp)} of {len(jobs)}", 0.3 + 0.65 * bi / len(jobs))
            results += run_many(rec2, [(d, cands, mi) for d, cands, mi, _, _ in grp], policy, k=st.k, horizon=st.horizon)
        for (d, cands, mi, surprise, o), out in zip(jobs, results):
            summ = summarize(out, "actual")
            alts = []
            for c in cands:
                s = summ[c.cid]
                alts.append({"id": c.cid, "label": c.label(), "type": c.kind, "card": c.card, "cell": list(c.cell) if c.cell else None, "slot": c.slot,
                             "is_actual": c.is_actual, "policy_prob": c.policy_prob, "measured": {k: v for k, v in s.items()}})
            non_actual = [a for a in alts if not a["is_actual"]]
            non_actual.sort(key=lambda a: -a["measured"]["mean"])
            ranked = sorted(alts, key=lambda a: -a["measured"]["mean"])
            best = non_actual[0] if non_actual else None
            verdict, gap = "no_clear_difference", 0.0
            if best is not None and "diff_vs_actual" in best["measured"]:
                m = best["measured"]
                gap = m["diff_vs_actual"]
                if gap >= MISTAKE_HP and m["frac_better"] >= 0.75 and gap > 2 * m["diff_sem"]:
                    verdict = "blunder" if gap >= 1000 else "mistake"
                elif gap >= MISTAKE_HP / 2:
                    verdict = "inaccuracy_unconfirmed"
            moments.append({"d": d.d, "land": d.land, "t": d.land / 20, "kind": "measured", "actual": next(a for a in alts if a["is_actual"]),
                            "recommended": ranked[0], "ranked": ranked, "verdict": verdict, "gap_hp": gap,
                            "engine_surprise": surprise, "p_wait": o.p_wait, "n_rollouts": st.k, "horizon_s": st.horizon / 20,
                            "synced": sync_until is None or d.d < sync_until})
    prog("summarising", 0.97)
    frames = rec.frames
    series = []
    for f in frames:
        own, opp = sum(max(0, v) for v in f["p"][0]["towers"]), sum(max(0, v) for v in f["p"][1]["towers"])
        series.append({"tick": f["tick"], "own_hp": own, "opp_hp": opp, "balance": own - opp, "own_elixir": f["p"][0]["elixir"], "opp_elixir": f["p"][1]["elixir"]})
    critic = [{"tick": r["d"], "critic_raw": r["critic_raw"]} for r in dec_rows]
    summary = aggregate(rec, moments, dec_rows)
    return {
        "version": ANALYSIS_VERSION, "tag": rec.tag, "side": side, "mirrored": rec.mirrored, "elapsed_s": round(time.time() - t0, 1),
        "engine": {**policy.info(), "command_delay_ticks": COMMAND_DELAY_TICKS, "rollouts": {"k": st.k, "horizon_ticks": st.horizon, "protocol": "ghost opponent, engine-policy continuation, tower-HP swing"}},
        "fidelity": rec.fidelity, "result": rec.result, "decks": rec.decks, "forms": rec.forms, "levels": rec.levels,
        "frames": frames, "plays": rec.plays, "series": series, "critic": critic, "decisions": dec_rows, "moments": moments, "summary": summary,
        "labels": {"measured": "simulator rollouts / reconstructed state", "policy": "raw checkpoint output, uncalibrated, not a win probability",
                   "heuristic": "rule of thumb computed by this app"},
    }


def aggregate(rec: Reconstruction, moments: list[dict], dec_rows: list[dict]) -> dict:
    acts = [r for r in dec_rows if r["kind"] == "act" and r["trusted"]]
    agree = [r for r in acts if r["top"] and r["actual"] and r["actual"]["type"] == "card" and r["top"][0].get("card") == r["actual"]["card"]]
    # heuristic: elixir leak = ticks at (near) full elixir with no play
    leak = sum(1 for f in rec.frames if f["p"][0]["elixir"] >= 9.9) * 10 / 20
    mistakes = [m for m in moments if m["verdict"] in ("mistake", "blunder")]
    return {
        "measured": {"moments_evaluated": len(moments), "mistakes": len(mistakes), "blunders": sum(1 for m in moments if m["verdict"] == "blunder"),
                     "total_gap_hp": float(sum(m["gap_hp"] for m in mistakes)),
                     "final_tower_hp": rec.result["sim_tower_hp"], "plays": rec.fidelity["plays_reproduced"]},
        "policy": {"decisions_with_play": len(acts), "same_card_as_engine_top1": len(agree)},
        "heuristic": {"seconds_at_full_elixir": leak},
    }
