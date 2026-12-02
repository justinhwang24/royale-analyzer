"""Read the players' levels from the Princess Towers' hit-point labels at the start of the battle.

A full-health Princess Tower shows a fixed number per level (3052 = level 11, 4424 = level 15). The label uses the same
game font as the battle clock, so the clock's digit templates read it; a reading only counts if it is one of the known
full-health values, which rules out stray text and damaged towers.
"""
from __future__ import annotations

import collections
from pathlib import Path

import cv2
import numpy as np

from .clock import glyph_vec, templates
from .frames import frames_at
from .layout import Layout

# Princess Tower hit points at full health by level, from RoyaleSim (the simulator the analysis runs on)
PRINCESS_HP = {3: 1624, 4: 1750, 5: 1890, 6: 2030, 7: 2184, 8: 2352, 9: 2534, 10: 2786, 11: 3052, 12: 3346, 13: 3668,
               14: 4032, 15: 4424, 16: 4858}
LEVEL_OF_HP = {hp: lv for lv, hp in PRINCESS_HP.items()}
TOWERS = {"bottom": ((3.5, 6.5), (14.5, 6.5)), "top": ((3.5, 25.5), (14.5, 25.5))}
MAX_DIST = 0.45  # glyph distance; true reads are <= ~0.33, stray text >= ~0.6


def read_numbers(region: np.ndarray, digit_h: float) -> list[tuple[int, float]]:
    """Every horizontal run of 3-5 white / light-blue digits about digit_h tall: [(value, worst glyph distance)]."""
    b, g, r = (region[:, :, i].astype(np.int16) for i in range(3))
    m = ((b > 200) & (g > 200) & (r > 165)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    comps = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i][:4])
        if not (0.55 * digit_h <= h <= 1.5 * digit_h) or w > 4 * h:
            continue
        k = max(1, round(w / (0.72 * h)))  # touching digits merge into one blob: split it evenly
        comps += [(x + w * j // k, y, w // k, h) for j in range(k)]
    comps.sort()
    vecs, labels = templates()
    if len(vecs) == 0:
        return []
    out, used = [], set()
    for i, c in enumerate(comps):
        if i in used:
            continue
        grp = [c]
        for j in range(i + 1, len(comps)):
            d, last = comps[j], grp[-1]
            if abs(d[1] - last[1]) <= 0.25 * digit_h and abs(d[3] - last[3]) <= 0.25 * digit_h and 0 <= d[0] - (last[0] + last[2]) <= 0.5 * digit_h:
                grp.append(d)
                used.add(j)
        if 3 <= len(grp) <= 5:
            digits, worst = [], 0.0
            for bx in grp:
                v = glyph_vec(m, bx)
                dist = np.linalg.norm(vecs - v, axis=1) / np.sqrt(v.size)
                k = int(np.argmin(dist))
                digits.append(str(int(labels[k])))
                worst = max(worst, float(dist[k]))
            out.append((int("".join(digits)), worst))
    return out


def tower_regions(lay: Layout, player: str) -> list[tuple[int, int, int, int]]:
    """Search boxes around a player's Princess Towers (the label sits below the bottom towers, above the top ones)."""
    out = []
    for tx, ty in TOWERS[player]:
        x, y = lay.to_px(tx, ty)
        out.append((int(max(0, x - 2.5 * lay.tile_w)), int(max(0, y - 4.6 * lay.tile_h)), int(x + 2.5 * lay.tile_w), int(y + 3 * lay.tile_h)))
    return out


def levels_from_frames(imgs: list[np.ndarray], lay: Layout) -> dict[str, int | None]:
    """Level per player: the full-health value read most often (at least twice) across both towers and all frames."""
    out = {}
    for p in TOWERS:
        votes = collections.Counter()
        for f in imgs:
            for x1, y1, x2, y2 in tower_regions(lay, p):
                for val, dist in read_numbers(f[y1:y2, x1:x2], 0.62 * lay.tile_h):
                    if dist <= MAX_DIST and val in LEVEL_OF_HP:
                        votes[LEVEL_OF_HP[val]] += 1
        best = votes.most_common(1)
        out[p] = best[0][0] if best and best[0][1] >= 2 else None
    return out


def read_levels(path: Path, lay: Layout, battle_start_s: float, n: int = 6) -> dict[str, int | None]:
    """Sample the first ~10 s of the battle (towers are still at full health) at full resolution."""
    imgs = [f for f in frames_at(path, [battle_start_s + 0.5 + 2.0 * i for i in range(n)]) if f is not None]
    return levels_from_frames(imgs, lay) if imgs else {p: None for p in TOWERS}


# label search boxes per tower: (tile x, tile y, half-width, tiles above, tiles below); king labels show once it is damaged
SPOTS = {("bottom", "king"): (9.0, 2.5, 3.0, 4.0, 4.0), ("bottom", "left"): (3.5, 6.5, 2.5, 4.6, 3.0), ("bottom", "right"): (14.5, 6.5, 2.5, 4.6, 3.0),
         ("top", "king"): (9.0, 29.5, 3.0, 4.0, 4.0), ("top", "left"): (3.5, 25.5, 2.5, 4.6, 3.0), ("top", "right"): (14.5, 25.5, 2.5, 4.6, 3.0)}


def tower_hp(f: np.ndarray, lay: Layout, max_hp: dict[str, dict[str, int]]) -> dict:
    """{player: {king|left|right: hp | None}} read from one full-resolution frame (None = no readable label)."""
    out = {p: {} for p in TOWERS}
    for (p, t), (tx, ty, w, up, down) in SPOTS.items():
        x, y = lay.to_px(tx, ty)
        reg = f[int(max(0, y - up * lay.tile_h)):int(y + down * lay.tile_h), int(max(0, x - w * lay.tile_w)):int(x + w * lay.tile_w)]
        cap = max_hp[p][t]
        vals = [v for v, d in read_numbers(reg, 0.62 * lay.tile_h) if d <= MAX_DIST and 0 < v <= cap]
        out[p][t] = max(vals) if vals else None
    return out


KING_HP = {3: 2736, 4: 2904, 5: 3096, 6: 3312, 7: 3528, 8: 3768, 9: 4008, 10: 4392, 11: 4824, 12: 5304, 13: 5832, 14: 6408, 15: 7032, 16: 7728}


def track_towers(path: Path, lay: Layout, times: list[tuple[float, float]], levels: dict[str, int]) -> list[list]:
    """Real tower hit points at the given (video_t, game_s) moments: [[game_s, {player: {tower: hp | None}}], ...]."""
    cap = {p: {"king": KING_HP.get(levels[p], 7728), "left": PRINCESS_HP.get(levels[p], 4858), "right": PRINCESS_HP.get(levels[p], 4858)}
           for p in TOWERS}
    imgs = frames_at(path, [v for v, _ in times])
    return [[round(float(g), 2), tower_hp(f, lay, cap)] for (_, g), f in zip(times, imgs) if f is not None]
