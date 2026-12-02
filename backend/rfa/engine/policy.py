"""Checkpoint loading and batched policy inference for RoyaleFish 12M ("model B") checkpoints.

Follows `royalefish12m/load.py` for the network and `training/league_common.py::RLB.forward/_act` for the action
head: wait-vs-play gate (threshold `tau`), card softmax at temperature T=0.5, then a 18x32 cell logit map for the
chosen slot masked to the own half (rows 0..14) or the whole arena for spells / Barrel / Miner / Drill slots.

NOTE: probabilities returned here are *policy* probabilities at T=0.5. They are not win probabilities, and the
critic value is a raw, uncalibrated training signal (see FEASIBILITY.md).
"""
from __future__ import annotations

import json
import math
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import VENDOR
from .encode import Obs, tables

T_POLICY = 0.5
WAIT_LOG = math.log(4.0)  # the imitation data kept 25% of the waits
D = 384


def _import_netb():
    p = str(VENDOR / "RoyaleFish")
    if p not in sys.path:
        sys.path.insert(0, p)
    from royalefish12m.model import NetB  # noqa: PLC0415

    return NetB


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CheckpointError(RuntimeError):
    pass


@dataclass
class PolicyOut:
    p_wait: float
    p_slot: list[float]  # 4 hand slots
    p_button: list[float]  # 3 ability buttons
    cell_prob: np.ndarray  # (4, 576) softmax over legal cells, per slot; zeros for illegal slots
    value: float  # RAW critic output, uncalibrated


class Policy:
    def __init__(self, path: Path, device: str = "auto"):
        self.path = Path(path)
        if not self.path.exists():
            raise CheckpointError(f"checkpoint not found: {self.path}")
        NetB = _import_netb()
        meta = json.loads((VENDOR / "RoyaleFish" / "royalefish12m" / "meta.json").read_text())
        T = tables()
        if meta["vocab"] != T.vocab:
            raise CheckpointError("simulator card catalogue does not match the checkpoint vocabulary (wrong RoyaleSim build?)")
        if meta["units"] != T.n_units:
            raise CheckpointError(f"unit embedding rows differ: checkpoint {meta['units']}, simulator table {T.n_units}")
        ck = torch.load(self.path, map_location="cpu", weights_only=True)
        self.device = pick_device(device)
        self.net = NetB(len(meta["vocab"]), meta["units"], meta["g_w"])
        missing = self.net.load_state_dict({k[4:]: v.float() for k, v in ck.items() if k.startswith("net.")}, strict=True)
        self.value_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.value_head.load_state_dict({k[6:]: v.float() for k, v in ck.items() if k.startswith("value.")}, strict=True)
        self.tau = float(ck["tau"])
        self.net.eval().to(self.device)
        self.value_head.eval().to(self.device)
        self.name = self.path.stem
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self._lock = threading.Lock()
        self._own = torch.zeros(576, dtype=torch.bool)
        self._own[: 15 * 18] = True

    def info(self) -> dict:
        return {"checkpoint": self.name, "path": str(self.path), "params_millions": round(self.n_params / 1e6, 2), "tau": self.tau,
                "device": str(self.device)}

    @torch.no_grad()
    def infer(self, obs: list[Obs]) -> list[PolicyOut]:
        if not obs:
            return []
        out: list[PolicyOut] = []
        for q in range(0, len(obs), 64):
            out.extend(self._infer(obs[q : q + 64]))
        return out

    def _infer(self, obs: list[Obs]) -> list[PolicyOut]:
        n = len(obs)
        dev = self.device
        ne = max(1, max(len(o.E) for o in obs))
        nh = max(1, max(len(o.M) for o in obs))
        E = np.zeros((n, ne, 20), np.float32)
        M = np.zeros((n, nh, 7), np.float32)
        for i, o in enumerate(obs):
            E[i, : len(o.E)] = o.E
            M[i, : len(o.M)] = o.M
        N = torch.tensor([len(o.E) for o in obs], dtype=torch.long, device=dev)
        G = torch.tensor(np.stack([o.G for o in obs]), device=dev)
        H = torch.tensor(np.stack([o.H for o in obs]).astype(np.int64), device=dev)
        R = torch.tensor([o.R for o in obs], dtype=torch.long, device=dev)
        A = torch.tensor(np.stack([o.A for o in obs]), device=dev)
        S = torch.tensor(np.stack([o.S for o in obs]), device=dev)
        with self._lock:
            h, lg = self.net(torch.tensor(E, device=dev), N, G, H, torch.tensor(M, device=dev), R)
            lg = lg.float().clone()
            lg[:, 1:5] = lg[:, 1:5].masked_fill(~A, -1e4)
            act = lg[:, 1:]
            z = torch.logsumexp(act, -1) - (lg[:, 0] + WAIT_LOG)
            t = self.tau
            x = (z - math.log(t / (1 - t))) / T_POLICY
            lp = torch.cat([F.logsigmoid(-x)[:, None], F.logsigmoid(x)[:, None] + F.log_softmax(act / T_POLICY, -1)], 1)
            v = self.value_head(h[:, 0]).squeeze(-1).float()
            probs = lp.exp().cpu().numpy()
            own = self._own.to(dev)
            cells = np.zeros((n, 4, 576), np.float32)
            for slot in range(4):
                mask = own[None].expand(n, -1).clone()
                mask[S[:, slot]] = True
                logits = (self.net.pos_logits(h, torch.full((n,), slot, device=dev)).float() / T_POLICY).masked_fill(~mask, -1e9)
                cells[:, slot] = F.softmax(logits, -1).cpu().numpy()
        res = []
        for i in range(n):
            res.append(PolicyOut(float(probs[i, 0]), [float(p) for p in probs[i, 1:5]], [float(p) for p in probs[i, 5:8]], cells[i], float(v[i])))
        return res

    def sample(self, o: PolicyOut, rng: np.random.Generator, greedy: bool = False):
        """Sample (kind, index, cell). kind: 'wait' | 'card' | 'ability'."""
        p = np.array([o.p_wait] + o.p_slot + o.p_button, np.float64)
        p = np.clip(p, 0, None)
        p /= p.sum()
        c = int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=p))
        if c == 0:
            return ("wait", 0, -1)
        if c <= 4:
            cp = o.cell_prob[c - 1].astype(np.float64)
            cp /= cp.sum()
            cell = int(np.argmax(cp)) if greedy else int(rng.choice(576, p=cp))
            return ("card", c - 1, cell)
        return ("ability", c - 5, -1)
