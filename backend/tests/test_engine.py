"""Engine tests on the public IL_Replay_1115 sample (fixtures). Skipped when scripts/setup.sh has not been run."""
import json

import numpy as np
import pytest

from rfa.engine.reconstruct import ReplayError, reconstruct
from rfa.engine.simcompat import UnsupportedReplay

pytestmark = pytest.mark.engine


def test_schema_rejected():
    with pytest.raises(ReplayError):
        reconstruct(json.dumps({"schema_version": "nope"}), 0)


def test_unsupported_tower_troop_is_explicit(tower_troop_replay):
    with pytest.raises(UnsupportedReplay, match="tower troop"):
        reconstruct(tower_troop_replay, 0)


@pytest.mark.parametrize("side", [0, 1])
def test_reconstruct_either_side(good_replay, side):
    rec = reconstruct(good_replay, side)
    assert rec.fidelity["sequence_matches"] and rec.fidelity["plays_missing"] == 0
    assert rec.fidelity["deal_is_inferred"] is True
    acts = [d for d in rec.decisions if d.kind == "act"]
    cards = [d for d in acts if d.action and d.action["type"] == "card"]
    assert len(cards) == rec.fidelity["plays_reproduced"][0] and all(d.land - d.d == 20 for d in acts)
    assert all(d.action is not None for d in acts), "every planned play was reproduced, so every act decision has an action"


def test_sides_are_mirrors_of_each_other(good_replay):
    a, b = reconstruct(good_replay, 0), reconstruct(good_replay, 1)
    assert a.mirrored != b.mirrored
    assert [x["card"] for x in a.plays if x["team"] == 0] == [x["card"] for x in b.plays if x["team"] == 1]


def test_policy_obs_and_masks(good_replay, policy):
    from rfa.engine.encode import build_obs

    rec = reconstruct(good_replay, 1)
    obs = [build_obs(d.snap, rec.names, rec.my_forms, [h for h in rec.history if h[0] <= d.d], d.hand_costs) for d in rec.decisions[:20]]
    outs = policy.infer(obs)
    for d, o, ob in zip(rec.decisions, outs, obs):
        assert o.p_wait + sum(o.p_slot) + sum(o.p_button) == pytest.approx(1.0, abs=1e-3)
        for s in range(4):
            if not ob.A[s]:
                assert o.p_slot[s] < 1e-6, "unaffordable card got probability"
            assert o.cell_prob[s].sum() == pytest.approx(1.0, abs=1e-3)
            if not ob.S[s]:  # non-spell cards: only own half
                assert o.cell_prob[s][15 * 18:].sum() < 1e-6


def test_rollouts_paired_and_deterministic(good_replay, policy):
    from rfa.engine.rollout import Candidate, run_candidates

    rec = reconstruct(good_replay, 0)
    d0 = next(d for d in rec.decisions if d.kind == "act" and d.d > 200)
    rec = reconstruct(good_replay, 0, blob_ticks={d0.d})
    d = next(x for x in rec.decisions if x.d == d0.d)
    a = d.action
    cands = [Candidate("actual", "card", a["slot"], a["card"], tuple(a["cell"]), is_actual=True), Candidate("wait", "wait")]
    r1 = run_candidates(rec, d, cands, policy, k=2, horizon=200, seed=3)
    r2 = run_candidates(rec, d, cands, policy, k=2, horizon=200, seed=3)
    assert [o.score for o in r1["actual"]] == [o.score for o in r2["actual"]]
    assert all(o.valid for o in r1["actual"]) and len(r1["wait"]) == 2


def test_policy_value_is_not_exposed_as_probability(good_replay, policy):
    from rfa.engine.analyze import analyze, Settings

    res = analyze(good_replay, 0, policy, Settings(max_moments=1, k=1, horizon=120))
    assert "critic_raw" in res["critic"][0] and "win" not in json.dumps(res["labels"]).lower().replace("not a win probability", "")
    assert res["fidelity"]["grade"] in ("exact", "partial", "diverged")
    for m in res["moments"]:
        assert m["kind"] == "measured" and m["actual"]["is_actual"]
