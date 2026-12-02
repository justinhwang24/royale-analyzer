"""Identify hand cards by template matching against the cached card art.

The in-game hand shows the same artwork as the RoyaleAPI card images, but with a different frame colour, an elixir
badge at the bottom, and (for unaffordable cards) desaturated with a fill wipe. So only the central art region is
matched, on grayscale and on gradient magnitude (zero-mean normalised cross-correlation), over three scales and a small
positional search (selected cards are raised, champion / evolution frames are taller).
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ..cards import available_art

ART_CARD_W = 126.0  # width of a normal card frame inside a 150x180 art image (alpha bbox 12..137)
ART_X, ART_Y = (30, 120), (28, 118)  # central art region (art px) shared by normal, champion and evolution frames
SCALES = (0.9, 1.0, 1.1)


def prep(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = g.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return g, cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (3, 3), 0)


@lru_cache(maxsize=1)
def _art() -> dict[str, np.ndarray]:
    out = {}
    for k, p in available_art().items():
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 3 and im.shape[2] == 4:
            a = im[:, :, 3:4] / 255.0
            im = (im[:, :, :3] * a + 40 * (1 - a)).astype(np.uint8)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        out[k] = g[ART_Y[0]:ART_Y[1], ART_X[0]:ART_X[1]]
    return out


class Matcher:
    def __init__(self, card_px: float):
        """card_px: on-screen width of a resting hand card (video px)."""
        self.card_px = card_px
        self.art = _art()
        if not self.art:
            raise RuntimeError("no card art cached; run scripts/fetch_card_art.py")
        self._t: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def keys(self) -> list[str]:
        return list(self.art)

    def _tmpl(self, key: str, s: float):
        t = self._t.get((key, s))
        if t is None:
            a = self.art[key]
            f = self.card_px / ART_CARD_W * s
            t = prep(cv2.resize(a, (max(8, round(a.shape[1] * f)), max(8, round(a.shape[0] * f))), interpolation=cv2.INTER_AREA))
            self._t[(key, s)] = t
        return t

    def region(self, gray: np.ndarray, x: float, y: float, size: float = 1.0):
        """Search window around a card box whose top-left is (x, y); returns prepared (gray, edges)."""
        cw = self.card_px * size
        ch = cw * 137 / 110
        mx, mt, mb = 0.11 * cw, 0.36 * cw, 0.18 * cw
        h, w = gray.shape
        reg = gray[max(0, int(y - mt)):min(h, int(y + ch + mb)), max(0, int(x - mx)):min(w, int(x + cw + mx))]
        return prep(reg)

    def score(self, reg, key: str, size: float = 1.0) -> float:
        rg, re = reg
        best = -1.0
        for s in SCALES:
            tg, te = self._tmpl(key, s * size)
            if tg.shape[0] > rg.shape[0] or tg.shape[1] > rg.shape[1]:
                continue
            v = (cv2.matchTemplate(rg, tg, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(re, te, cv2.TM_CCOEFF_NORMED)) / 2
            best = max(best, float(v.max()))
        return best

    def rank(self, reg, keys, size: float = 1.0, top: int = 3) -> list[tuple[float, str]]:
        res = sorted(((self.score(reg, k, size), k) for k in keys), reverse=True)
        return res[:top]

    def rank_fast(self, gray: np.ndarray, x: float, y: float, size: float = 1.0, keys=None, top: int = 3, shortlist: int = 8):
        """All-card search: coarse pass at half resolution, single scale, then the full scorer on a shortlist."""
        keys = keys or self.keys
        if self.card_px >= 40:  # coarse pass at half resolution (3x faster, same shortlist at ~55 px cards)
            f = 0.5
            small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            half = Matcher.__new__(Matcher)
            half.card_px, half.art, half._t = self.card_px * f, self.art, self.__dict__.setdefault("_half_t", {})
        else:
            f, small, half = 1.0, gray, self
        rg = half.region(small, x * f, y * f, size)
        coarse = []
        for k in keys:
            tg, te = half._tmpl(k, size)
            if tg.shape[0] > rg[0].shape[0] or tg.shape[1] > rg[0].shape[1]:
                continue
            v = (cv2.matchTemplate(rg[0], tg, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(rg[1], te, cv2.TM_CCOEFF_NORMED)) / 2
            coarse.append((float(v.max()), k))
        coarse.sort(reverse=True)
        reg = self.region(gray, x, y, size)
        return self.rank(reg, [k for _, k in coarse[:shortlist]], size, top)
