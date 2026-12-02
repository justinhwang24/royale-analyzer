"""Read the battle clock ("Time left: m:ss" / "Overtime m:ss") from a frame.

Digits are segmented from the white (or, in the last 30 s, red) fill and classified against glyph templates
(backend/rfa/video/assets/clock_digits.npz, cut from labelled frames of a real recording; the game uses the same font
on every device, glyphs are size-normalised). Returns None when the clock is not readable (menus, transitions, end
screen), so callers know a frame is not a battle frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "assets"
GLYPH = (16, 24)
REGULAR_S, OVERTIME_S = 180, 120


def fill_mask(bgr: np.ndarray) -> np.ndarray:
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    white = (b > 185) & (g > 185) & (r > 185)
    red = (r > 190) & (g < 110) & (b < 110)
    return (white | red).astype(np.uint8)


def segment(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h = mask.shape[0]
    comps = sorted((int(x), int(y), int(w), int(hh)) for x, y, w, hh, a in st[1:n] if a >= max(10, h * h // 60))
    merged: list[list[int]] = []
    for x, y, w, hh in comps:
        if merged and x < merged[-1][0] + merged[-1][2] - 1:
            m = merged[-1]
            x2, y2 = max(m[0] + m[2], x + w), max(m[1] + m[3], y + hh)
            m[0], m[1] = min(m[0], x), min(m[1], y)
            m[2], m[3] = x2 - m[0], y2 - m[1]
        else:
            merged.append([x, y, w, hh])
    return [tuple(m) for m in merged]


def glyph_vec(mask: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    g = mask[y:y + h, x:x + w].astype(np.float32)
    side = max(h, int(w * GLYPH[1] / GLYPH[0]))  # keep the aspect ratio: pad into a GLYPH-shaped canvas
    cw = int(side * GLYPH[0] / GLYPH[1])
    canvas = np.zeros((side, max(cw, w)), np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (canvas.shape[1] - w) // 2:(canvas.shape[1] - w) // 2 + w] = g
    return cv2.resize(canvas, GLYPH, interpolation=cv2.INTER_AREA).ravel()


@lru_cache(maxsize=1)
def templates() -> tuple[np.ndarray, np.ndarray]:
    p = ASSETS / "clock_digits.npz"
    if not p.exists():
        return np.zeros((0, GLYPH[0] * GLYPH[1]), np.float32), np.zeros(0, np.int8)
    d = np.load(p)
    return d["vecs"], d["labels"]


@dataclass
class ClockRead:
    remaining_s: int
    overtime: bool
    confidence: float

    @property
    def elapsed_s(self) -> int:
        return REGULAR_S - self.remaining_s if not self.overtime else REGULAR_S + OVERTIME_S - self.remaining_s


def is_overtime(label_bgr: np.ndarray) -> bool:
    """The label box turns red with orange 'Overtime' text."""
    b, g, r = (label_bgr[:, :, i].astype(np.float32).mean() for i in range(3))
    return r > 120 and r > 1.6 * b and r > 1.4 * g


def read_clock(digits_bgr: np.ndarray, label_bgr: np.ndarray | None = None) -> ClockRead | None:
    mask = fill_mask(digits_bgr)
    boxes = segment(mask)
    h = mask.shape[0]
    tall = [b for b in boxes if b[3] >= 0.45 * h]
    if len(tall) != 3:
        return None
    # minute digit, colon, two second digits: the colon makes the first gap clearly wider than the second
    gap1 = tall[1][0] - (tall[0][0] + tall[0][2])
    gap2 = tall[2][0] - (tall[1][0] + tall[1][2])
    if gap1 < gap2 + 0.12 * h:
        return None
    vecs, labels = templates()
    if len(vecs) == 0:
        return None
    digits, conf = [], 1.0
    for b in tall:
        v = glyph_vec(mask, b)
        d = np.linalg.norm(vecs - v, axis=1) / np.sqrt(v.size)
        i = int(np.argmin(d))
        srt = np.sort(d)
        second = next((x for x, lab in zip(srt, labels[np.argsort(d)]) if lab != labels[i]), 1.0)
        conf = min(conf, float(second - d[i]))
        if d[i] > 0.40:  # glyph rendering varies with sub-pixel position at ~450 px panel width
            return None
        digits.append(int(labels[i]))
    m, s1, s2 = digits
    if s1 > 5:
        return None
    ot = bool(label_bgr is not None and is_overtime(label_bgr))
    rem = m * 60 + s1 * 10 + s2
    if rem > (OVERTIME_S if ot else REGULAR_S):
        return None
    return ClockRead(rem, ot, conf)


def build_templates(samples: list[tuple[np.ndarray, str]]) -> dict:
    """samples: (digits_bgr, 'm:ss') -> saves clock_digits.npz. Used once to create the shipped asset."""
    vecs, labels = [], []
    for img, text in samples:
        mask = fill_mask(img)
        boxes = [b for b in segment(mask) if b[3] >= 0.45 * mask.shape[0]]
        digits = text.replace(":", "")
        if len(boxes) != len(digits):
            continue
        for b, ch in zip(boxes, digits):
            vecs.append(glyph_vec(mask, b))
            labels.append(int(ch))
    ASSETS.mkdir(exist_ok=True)
    np.savez_compressed(ASSETS / "clock_digits.npz", vecs=np.array(vecs, np.float32), labels=np.array(labels, np.int8))
    templates.cache_clear()
    return {"glyphs": len(vecs), "digits": sorted(set(labels))}
