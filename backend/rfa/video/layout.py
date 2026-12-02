"""Screen geometry of a Clash Royale replay / spectator recording (portrait, both hands visible).

Every position is expressed in units of the game panel width (reference: an 886 px wide panel inside a 1080x1920 video,
the panel being the un-blurred game area between letterbox/blur bars). Top elements are anchored to the top of the
panel, bottom elements to its bottom. The arena grid is then refined per video from the floor-tile grout lines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REF_W = 886.0
# hand slots (reference px): card box 110x137, slot pitch 117.4, first slot 118 px from panel left
SLOT_X0, SLOT_PITCH, CARD_W, CARD_H = 118.0, 117.4, 110.0, 137.0
HAND_EDGE = 145.0  # top of a resting card from the top edge (top player) / bottom of a resting card from the bottom (bottom player) ... see slot_box
NEXT_X, NEXT_SCALE = 27.0, 0.5
NEXT_TOP, NEXT_BOTTOM = 172.0, 265.0
# clock digits row (right side of the panel, under "Time left:")
CLOCK_BOX = (734.0, 305.0, 886.0, 362.0)
CLOCK_LABEL = (742.0, 285.0, 880.0, 312.0)
# elixir bars (reference px): fill runs from ELIXIR_X[0] (0 elixir) to ELIXIR_X[1] (10); centre row of each bar
ELIXIR_X = (80.2, 856.9)
ELIXIR_TOP_Y = 107.4  # from the panel top (top player), moves with top_dy
ELIXIR_BOTTOM_Y = 78.2  # from the panel bottom (bottom player), moves with bottom_dy
# The top HUD (opponent hand + clock) and the bottom hand move vertically between devices (status-bar / home-indicator
# safe areas) and views (a live battle has no opponent hand, so its clock sits ~150 px higher). Layout.top_dy / bottom_dy
# (reference px) are found per video by scan.calibrate_hud.
LIVE_HUD_DY = -150.0
# arena (reference px, panel-relative x; y measured from the panel bottom)
TILE_W, TILE_H = 43.8, 35.5
ARENA_X0 = 52.3  # x of tile column 0's left edge
ARENA_Y0_FROM_BOTTOM = 346.5  # y of tile row 0's bottom edge, measured from the panel bottom


@dataclass
class Layout:
    width: int  # video frame size
    height: int
    x0: float  # game panel left edge in video px
    pw: float  # game panel width in video px
    # arena grid in video px (refined by fit_grid)
    tile_w: float = 0.0
    tile_h: float = 0.0
    ax0: float = 0.0  # video x of the arena's left edge (tile x = 0)
    ay0: float = 0.0  # video y of the arena's bottom edge (tile y = 0); y grows downwards on screen
    notes: list[str] = field(default_factory=list)
    top_dy: float = 0.0  # vertical shift of the top HUD (opponent hand, clock), reference px
    bottom_dy: float = 0.0  # vertical shift of the bottom hand, reference px
    elixir_dy: tuple[float, float] = (0.0, 0.0)  # (top, bottom) shift of the elixir bars, reference px (scan.fit_elixir_rows)

    def __post_init__(self):
        s = self.s
        if not self.tile_w:
            self.tile_w, self.tile_h = TILE_W * s, TILE_H * s
            self.ax0 = self.x0 + ARENA_X0 * s
            self.ay0 = self.height - ARENA_Y0_FROM_BOTTOM * s

    @property
    def s(self) -> float:
        return self.pw / REF_W

    # ---- hand -----------------------------------------------------------------------------------------------
    def slot_box(self, player: str, slot: int | str) -> tuple[float, float, float]:
        """(x, y, size) of the card box's top-left corner for player 'bottom'/'top'; slot 0..3 or 'next'. size = scale factor."""
        s = self.s
        if slot == "next":
            x = self.x0 + NEXT_X * s
            y = (NEXT_TOP + self.top_dy) * s if player == "top" else self.height - (NEXT_BOTTOM - self.bottom_dy) * s
            return x, y, NEXT_SCALE
        x = self.x0 + (SLOT_X0 + SLOT_PITCH * int(slot)) * s
        y = (HAND_EDGE + self.top_dy) * s if player == "top" else self.height - (HAND_EDGE + CARD_H - self.bottom_dy) * s
        return x, y, 1.0

    def elixir_row(self, player: str) -> tuple[int, float, float]:
        """(video y of the bar's centre row, x of 0 elixir, x of 10 elixir)."""
        s = self.s
        y = (ELIXIR_TOP_Y + self.top_dy + self.elixir_dy[0]) * s if player == "top" else self.height - (ELIXIR_BOTTOM_Y - self.bottom_dy - self.elixir_dy[1]) * s
        return int(round(y)), self.x0 + ELIXIR_X[0] * s, self.x0 + ELIXIR_X[1] * s

    def clock_box(self, dy: float = 0.0) -> tuple[int, int, int, int]:
        """Clock digits box, shifted by top_dy plus dy (reference px)."""
        s, dy = self.s, dy + self.top_dy
        x1, y1, x2, y2 = CLOCK_BOX
        return int(self.x0 + x1 * s), int(max(0.0, (y1 + dy) * s)), int(min(self.width, self.x0 + x2 * s)), int(max(1.0, (y2 + dy) * s))

    def label_box(self, dy: float = 0.0) -> tuple[int, int, int, int]:
        s, dy = self.s, dy + self.top_dy
        x1, y1, x2, y2 = CLOCK_LABEL
        return int(self.x0 + x1 * s), int(max(0.0, (y1 + dy) * s)), int(min(self.width, self.x0 + x2 * s)), int(max(1.0, (y2 + dy) * s))

    # ---- arena ----------------------------------------------------------------------------------------------
    def to_tile(self, px: float, py: float) -> tuple[float, float]:
        """video px -> continuous tile coords, (0,0) = bottom-left corner of the arena as seen on screen."""
        return (px - self.ax0) / self.tile_w, (self.ay0 - py) / self.tile_h

    def to_px(self, tx: float, ty: float) -> tuple[float, float]:
        return self.ax0 + tx * self.tile_w, self.ay0 - ty * self.tile_h

    def arena_box(self) -> tuple[int, int, int, int]:
        x1, y2 = self.to_px(0, 0)
        x2, y1 = self.to_px(18, 32)
        return int(x1), int(y1), int(x2), int(y2)

    def scaled(self, f: float) -> "Layout":
        """The same layout for frames resized by factor f."""
        return Layout(round(self.width * f), round(self.height * f), self.x0 * f, self.pw * f, self.tile_w * f, self.tile_h * f,
                      self.ax0 * f, self.ay0 * f, list(self.notes), self.top_dy, self.bottom_dy, self.elixir_dy)

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "panel_x0": round(self.x0, 1), "panel_width": round(self.pw, 1),
                "tile_px": [round(self.tile_w, 2), round(self.tile_h, 2)], "arena_origin_px": [round(self.ax0, 1), round(self.ay0, 1)], "notes": self.notes,
                "hud_offsets_ref_px": [self.top_dy, self.bottom_dy]}


def detect_panel(frames_gray: list[np.ndarray]) -> tuple[float, float]:
    """Find the game panel inside a letterboxed / blur-padded video: the two strongest vertical edges whose interior
    has much more texture than the outside. Falls back to the full width."""
    h, w = frames_gray[0].shape
    if w < 200:
        return 0.0, float(w)
    energy = np.zeros(w - 1)
    for g in frames_gray:
        d = np.abs(np.diff(g.astype(np.float32), axis=1))
        energy += np.median(d, axis=0)  # a real panel edge runs the full frame height -> high median
    energy /= len(frames_gray)
    lo, hi = int(w * 0.02), int(w * 0.98)  # the outermost columns often carry encoder edge artefacts
    left = lo + int(np.argmax(energy[lo: w // 3]))
    right = 2 * w // 3 + int(np.argmax(energy[2 * w // 3: hi]))
    typical = float(np.median(energy[lo:hi])) + 1e-3
    if energy[left] > 6 * typical and energy[right] > 6 * typical and energy[left] > 15 and energy[right] > 15:
        return float(left + 1), float(right - left)
    return 0.0, float(w)


def fit_grid(lay: Layout, frame_gray: np.ndarray) -> Layout:
    """Refine tile size/phase from the floor's grout lines near the prior (each floor tile is one arena tile; the river
    occupies rows 15-16, which fixes the half-tile ambiguity because the prior is within a quarter tile)."""
    g = frame_gray.astype(np.float32)
    x1, y1, x2, y2 = lay.arena_box()
    x1, x2 = max(0, x1), min(g.shape[1] - 1, x2)
    y1, y2 = max(0, y1), min(g.shape[0] - 1, y2)
    if x2 - x1 < 100 or y2 - y1 < 100:
        return lay
    cx = int(lay.to_px(9, 0)[0])
    band = g[y1:y2, max(x1, cx - int(3 * lay.tile_w)):cx - int(1 * lay.tile_w)]  # between the lanes, left of centre
    prof_y = np.abs(np.diff(band, axis=0)).mean(1)
    rows = g[int(lay.to_px(0, 9)[1]):int(lay.to_px(0, 3)[1]), x1:x2]  # own half, behind the towers
    prof_x = np.abs(np.diff(rows, axis=1)).mean(0)

    def best(prof, prior_per, prior_phase, ks, sign):
        """Grout line k sits at profile index phase + sign*per*k. Search per within 3 %, phase within a quarter tile."""
        top = (-1.0, prior_per, prior_phase)
        for per in np.arange(prior_per * 0.97, prior_per * 1.03, prior_per * 0.002):
            for ph in np.arange(prior_phase - per * 0.25, prior_phase + per * 0.25, 0.5):
                idx = [int(round(ph + sign * per * k)) for k in ks]
                if min(idx) < 0 or max(idx) >= len(prof):
                    continue
                v = float(sum(prof[i] for i in idx)) / len(idx)
                if v > top[0]:
                    top = (v, per, ph)
        return top

    vx, per_x, ph_x = best(prof_x, lay.tile_w, lay.ax0 - x1, range(1, 18), +1)
    # rows: boundaries at ay0 - per*k (screen y grows downward); skip the river and bridges (rows 15-17)
    vy, per_y, ph_y = best(prof_y, lay.tile_h, lay.ay0 - y1, [k for k in range(1, 31) if k not in (15, 16, 17)], -1)
    base_x, base_y = prof_x.mean(), prof_y.mean()
    if vx > 1.3 * base_x and vy > 1.3 * base_y:
        lay.tile_w, lay.ax0 = float(per_x), float(x1 + ph_x)
        lay.tile_h, lay.ay0 = float(per_y), float(y1 + ph_y)
        lay.notes.append("arena grid refined from floor tiles")
    else:
        lay.notes.append("arena grid from layout prior (floor tiles not detected)")
    return lay
