"""100% Color-Agnostic Single-Channel Monochrome Geometry Frontend.

STRICT INVARIANT:
  - Operates ONLY on single-channel luminance (grayscale). Zero RGB indexing.
  - Zero KiCad symbol library lookups, zero paper-size / 25 mil lattice priors,
    zero chip/model hardcoding.
  - All geometric tolerances derive strictly from adaptive page scale
    (estimated stroke width and character height).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from page_units import wire_width, unit, with_pitch
from math import hypot
from typing import Any

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


@dataclass(frozen=True)
class PageScale:
    width: int
    height: int
    bg_level: float
    stroke_w: float
    char_h: float
    inverted: bool
    bg_mad: float = 0.0
    w_stroke: float = 0.
    h_char: float = 0.
    p_pitch: float | None = None

    @property
    def raster_unit(self):
        return unit(self.w_stroke or self.stroke_w, self.h_char or self.char_h, self.p_pitch)

    def px(self, length):
        return max(1, round(length * self.raster_unit))

    def area(self, area):
        return max(1, round(area * self.raster_unit**2))


def _bg_noise_mad(gray: np.ndarray, bg: float) -> float:
    """MAD of off-white background pixels (bg-40..bg): ~0 on clean PNG (uniform fills),
    ~3-8 on JPEG Q=80 ringing. Used to widen ink thresholds noise-adaptively."""
    samp = gray[::4, ::4].astype(np.float32)
    off = samp[(samp < bg) & (samp >= bg - 40.0)]
    if off.size < 64:
        return 0.0
    return float(np.median(np.abs(off - np.median(off))))


def to_monochrome(image: Image.Image) -> tuple[np.ndarray, bool]:
    """Convert any input image to white-background dark-ink uint8 grayscale."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    inverted = bool(np.median(gray[::8, ::8]) < 128)
    if inverted:
        gray = (255 - gray).astype(np.uint8)
    return gray, inverted


def estimate_scale(gray: np.ndarray, inverted: bool = False) -> PageScale:
    """Estimate background level, line stroke width, and median text height."""
    h, w = gray.shape
    bg = float(np.percentile(gray[::4, ::4], 88))
    bg_mad = _bg_noise_mad(gray, bg)
    noise_margin = 2.5 * bg_mad
    strong = (gray.astype(np.int16) < int(bg) - max(42.0, 42.0 + noise_margin)).astype(np.uint8)
    soft = (gray.astype(np.int16) < int(bg) - max(24.0, 24.0 + noise_margin)).astype(np.uint8)

    # Estimate stroke width via distance transform on thin foreground pixels
    dist = cv2.distanceTransform(strong, cv2.DIST_L2, 3)
    thin_vals = dist[(dist > 0.4) & (dist <= 9.0)]
    if thin_vals.size >= 32:
        stroke_w = float(np.clip(2.0 * np.percentile(thin_vals, 60), 1.0, 10.0))
    else:
        stroke_w = max(2.0, min(h, w) / 1000.0)

    # Erase long orthogonal lines to isolate character-like components for char_h
    w_stroke = wire_width(strong, stroke_w)
    min_line = max(3, round(12 * max(stroke_w, w_stroke)))
    h_open = cv2.morphologyEx(soft, cv2.MORPH_OPEN, np.ones((1, min_line), np.uint8))
    v_open = cv2.morphologyEx(soft, cv2.MORPH_OPEN, np.ones((min_line, 1), np.uint8))
    no_lines = soft & ~(cv2.dilate(h_open | v_open, np.ones((3, 3), np.uint8)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(no_lines, connectivity=8)

    # A heavy pen can outline small lettering. Do not force its glyph
    # height to increase linearly with the entire foreground thickness.
    min_ch = max(3, round(2.4 * stroke_w), round(7 * min(1., w_stroke/2)))
    max_ch = max(min_ch, round(.032 * max(h,w)))
    heights = []
    for x, y, cw, ch, area in stats[1:].tolist():
        if min_ch <= ch <= max_ch and 0.12 <= cw / max(1, ch) <= 2.4:
            density = area / max(1, cw * ch)
            if 0.08 <= density <= 0.85:
                heights.append(ch)
    if len(heights) >= 12:
        char_h = float(np.percentile(heights, 55))
    else:
        char_h = w_stroke * 7.5

    return PageScale(width=w, height=h, bg_level=bg, stroke_w=stroke_w, char_h=char_h,
                     inverted=inverted, bg_mad=bg_mad, w_stroke=w_stroke,
                     h_char=float(np.median(heights)) if len(heights)>=12 else char_h)


def _despeckle(mask: np.ndarray, scale: PageScale) -> np.ndarray:
    """Remove isolated 1-2px compression ringing specks (JPEG), keeping genuine ink."""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= scale.area(2):
            x, y, w, h = stats[i, :4]
            out[y:y+h, x:x+w][lbl[y:y+h, x:x+w] == i] = False
    return out


def build_ink_masks(gray: np.ndarray, scale: PageScale) -> tuple[np.ndarray, np.ndarray]:
    """Return (soft_ink, strong_ink) boolean masks capturing dark + pale-gray strokes while skipping light fills.
    Ink margins widen noise-adaptively with background MAD so JPEG ringing is not ink; clean PNG (bg_mad~0) is unchanged."""
    diff = scale.bg_level - gray.astype(np.float32)
    margin = 2.5 * scale.bg_mad
    soft_ink = diff >= max(24.0, 24.0 + margin)
    strong_ink = diff >= max(42.0, 42.0 + margin)
    if scale.bg_mad > 1.0:
        soft_ink = _despeckle(soft_ink, scale)
        strong_ink = _despeckle(strong_ink, scale)
    return soft_ink, strong_ink


def detect_sheet_inner_bounds(strong_ink: np.ndarray, scale: PageScale) -> tuple[int, int, int, int]:
    """Find inner working area excluding outer schematic frame lines if present."""
    h, w = strong_ink.shape
    margin_x = max(scale.px(16), int(round(0.05 * w)))
    margin_y = max(scale.px(16), int(round(0.05 * h)))

    row_cov = strong_ink.mean(axis=1)
    col_cov = strong_ink.mean(axis=0)
    top_lines = np.flatnonzero(row_cov[:margin_y] > 0.55)
    bot_lines = np.flatnonzero(row_cov[h - margin_y :] > 0.55)
    left_lines = np.flatnonzero(col_cov[:margin_x] > 0.55)
    right_lines = np.flatnonzero(col_cov[w - margin_x :] > 0.55)

    pad = max(scale.px(3), int(round(scale.stroke_w * 1.5)))
    x0 = int(left_lines[-1]) + pad if left_lines.size else 0
    y0 = int(top_lines[-1]) + pad if top_lines.size else 0
    x1 = (w - margin_x + int(right_lines[0]) - pad) if right_lines.size else w
    y1 = (h - margin_y + int(bot_lines[0]) - pad) if bot_lines.size else h
    if x1 - x0 < w * 0.5 or y1 - y0 < h * 0.5:
        return 0, 0, w, h
    return x0, y0, x1, y1


def detect_filled_bodies(
    gray: np.ndarray,
    strong_ink: np.ndarray,
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """Detect device bodies as uniform luminance-fill regions enclosed by a continuous
    ink perimeter. Works for any fill shade (light or dark) on any background, since
    only the single-channel deviation from the page background is used."""
    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    min_dim = max(scale.px(9), int(round(0.6 * scale.char_h)))
    min_long = max(scale.px(40), int(round(2.4 * scale.char_h)))
    max_dim = int(round(0.62 * max(h, w)))
    non_ink = (~strong_ink).astype(np.uint8)
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(non_ink, connectivity=4)
    found: list[dict[str, Any]] = []
    border = max(scale.px(2), int(round(1.2 * scale.stroke_w)))
    for x, y, bw, bh, area in stats[1:].tolist():
        u, v = x + bw, y + bh
        if min(bw, bh) < min_dim or max(bw, bh) < min_long or max(bw, bh) > max_dim:
            continue
        if x <= ix0 + 2 or y <= iy0 + 2 or u >= ix1 - 2 or v >= iy1 - 2:
            continue
        if area < bw * bh * 0.45:
            continue
        region = gray[y:v, x:u][lbl[y:v, x:u] == lbl[y, x]]
        med = float(np.median(region))
        if abs(med - scale.bg_level) < 2.5 or float(np.std(region)) > 8.0:
            continue
        perim = [
            strong_ink[max(0, y - border) : y + 1, x:u].any(axis=0).mean(),
            strong_ink[v : min(h, v + border + 1), x:u].any(axis=0).mean(),
            strong_ink[y:v, max(0, x - border) : x + 1].any(axis=1).mean(),
            strong_ink[y:v, u : min(w, u + border + 1)].any(axis=1).mean(),
        ]
        enclosed = min(perim) >= 0.8
        if not enclosed:
            # Non-rectangular fills (e.g. slanted connector outlines) fail a bbox-side
            # perimeter test; verify enclosure along the actual fill contour instead.
            rx0, ry0 = max(0, x - border), max(0, y - border)
            rx1, ry1 = min(w, u + border), min(h, v + border)
            comp = (lbl[ry0:ry1, rx0:rx1] == lbl[y, x]).astype(np.uint8)
            erosion = cv2.erode(comp, np.ones((3, 3), np.uint8))
            boundary = (comp > 0) & (erosion == 0)
            if boundary.any():
                near_ink = cv2.dilate(
                    strong_ink[ry0:ry1, rx0:rx1].astype(np.uint8),
                    np.ones((2 * border + 3, 2 * border + 3), np.uint8),
                )
                enclosed = float(near_ink[boundary].mean()) >= 0.75
        if enclosed:
            found.append({"box": [int(x - border), int(y - border), int(u + border), int(v + border)], "method": "fill_box"})
    return found


def _border_extension(strong_ink: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """Longest continuous ink run continuing straight past a candidate box corner.
    Real device outlines terminate at their corners; wire/pin-grid cells are bounded
    by strokes that keep running along a wire, bus, or connector side."""
    h, w = strong_ink.shape
    x, y, u, v = box

    def hrun(yc: int, x0: int, step: int) -> int:
        best = 0
        for dy in range(-2, 3):
            yy = yc + dy
            if not (0 <= yy < h):
                continue
            xx = x0
            n = 0
            while 0 <= xx < w and strong_ink[yy, xx]:
                n += 1
                xx += step
            if n > best:
                best = n
        return best

    def vrun(xc: int, y0: int, step: int) -> int:
        best = 0
        for dx in range(-2, 3):
            xx = xc + dx
            if not (0 <= xx < w):
                continue
            yy = y0
            n = 0
            while 0 <= yy < h and strong_ink[yy, xx]:
                n += 1
                yy += step
            if n > best:
                best = n
        return best

    return max(
        hrun(y, x - 1, -1), hrun(y, u + 1, 1),
        hrun(v, x - 1, -1), hrun(v, u + 1, 1),
        vrun(x, y - 1, -1), vrun(x, v + 1, 1),
        vrun(u, y - 1, -1), vrun(u, v + 1, 1),
    )


def detect_closed_bodies(
    strong_ink: np.ndarray,
    soft_ink: np.ndarray,
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """Detect closed rectangular/polygonal IC, connector, and module bodies purely in grayscale.

    Combines two color-agnostic mechanisms:
      1. Interior background flood-fill bounded by continuous perimeter strokes.
      2. Straight border-bar rectangle assembly (handles bodies containing internal logos/graphics
         that would otherwise break interior area ratio).
    """
    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    min_dim = max(scale.px(18), int(round(1.15 * scale.char_h)))
    min_long = max(scale.px(55), int(round(2.8 * scale.char_h)))
    max_dim = int(round(0.62 * max(h, w)))
    candidates: list[tuple[int, int, int, int, str]] = []

    # Mechanism 1: Interior connected components bounded on all 4 sides
    inv = (~strong_ink).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for x, y, bw, bh, area in stats[1:].tolist():
        u, v = x + bw, y + bh
        if min(bw, bh) < min_dim or max(bw, bh) < min_long or max(bw, bh) > max_dim:
            continue
        if x <= ix0 + 4 or y <= iy0 + 4 or u >= ix1 - 4 or v >= iy1 - 4:
            continue
        if area < bw * bh * 0.35:
            continue
        # Verify continuous ink perimeter on all 4 edges (within +/- 2 px)
        perim = [
            strong_ink[max(0, y - 2) : y + 1, x:u].any(axis=0).mean(),
            strong_ink[v : min(h, v + 3), x:u].any(axis=0).mean(),
            strong_ink[y:v, max(0, x - 2) : x + 1].any(axis=1).mean(),
            strong_ink[y:v, u : min(w, u + 3)].any(axis=1).mean(),
        ]
        if min(perim) >= 0.72:
            candidates.append((x, y, u, v, "flood_box"))

    # Mechanism 2: Orthogonal border-bar rectangles (resilient to internal logos/graphics)
    bar_min = max(scale.px(32), int(round(1.6 * scale.char_h)))
    max_thick = max(scale.px(7), int(round(3.2 * scale.stroke_w)))
    ink_u8 = strong_ink.astype(np.uint8)
    h_bars_mask = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, np.ones((1, bar_min), np.uint8))
    v_bars_mask = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, np.ones((bar_min, 1), np.uint8))
    _, _, hstats, _ = cv2.connectedComponentsWithStats(h_bars_mask, connectivity=8)
    _, _, vstats, _ = cv2.connectedComponentsWithStats(v_bars_mask, connectivity=8)

    hbars = []
    for x, y, bw, bh, _ in hstats[1:].tolist():
        if bh <= max_thick and bar_min <= bw <= max_dim:
            yc = y + bh // 2
            if iy0 + 4 < yc < iy1 - 4 and x > ix0 + 2 and x + bw < ix1 - 2:
                hbars.append((yc, x, x + bw))
    vbars = []
    for x, y, bw, bh, _ in vstats[1:].tolist():
        if bw <= max_thick and bar_min <= bh <= max_dim:
            xc = x + bw // 2
            if ix0 + 4 < xc < ix1 - 4 and y > iy0 + 2 and y + bh < iy1 - 2:
                vbars.append((xc, y, y + bh))

    hbars.sort()
    vbars.sort()
    tol = max(scale.px(5), int(round(2.0 * scale.stroke_w)))

    for idx, (top, x1, x2) in enumerate(hbars):
        bw = x2 - x1
        for bot, a1, a2 in hbars[idx + 1 :]:
            bh = bot - top
            if bh > max_dim:
                break
            if bh < min_dim or max(bw, bh) < min_long:
                continue
            if abs(x1 - a1) > tol or abs(x2 - a2) > tol:
                continue
            lx = (x1 + a1) // 2
            rx = (x2 + a2) // 2
            if rx - lx < min_dim:
                continue
            # Require ink on left and right vertical edges
            l_cov = strong_ink[top : bot + 1, max(0, lx - tol) : min(w, lx + tol + 1)].any(axis=1).mean()
            r_cov = strong_ink[top : bot + 1, max(0, rx - tol) : min(w, rx + tol + 1)].any(axis=1).mean()
            if l_cov >= 0.85 and r_cov >= 0.85:
                # Reject title blocks touching bottom-right frame region with huge aspect or multi-cells
                if rx > ix1 - int(round(0.02 * w)) and bot > iy1 - int(round(0.02 * h)):
                    continue
                # Reject tiny global-label frames (handled separately)
                if bh < 1.85 * scale.char_h and (rx - lx) > bh * 1.4:
                    continue
                candidates.append((lx, top, rx, bot, "bar_rect"))

    ext_tol = max(scale.px(6), 0.7 * scale.char_h)
    candidates = [c for c in candidates
                  if _border_extension(strong_ink, (c[0], c[1], c[2], c[3])) <= ext_tol]

    # Deduplicate overlapping boxes (prefer larger enclosing body unless it wraps multiple distinct bodies)
    candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    kept: list[dict[str, Any]] = []
    for x, y, u, v, method in candidates:
        area = (u - x) * (v - y)
        merged = False
        for item in kept:
            ax, ay, au, av = item["box"]
            ix = max(0, min(u, au) - max(x, ax))
            iy = max(0, min(v, av) - max(y, ay))
            inter = ix * iy
            smaller = min(area, (au - ax) * (av - ay))
            if inter > 0.72 * smaller:
                # Keep tighter exact border if near-identical size
                if abs(area - (au - ax) * (av - ay)) < 0.25 * smaller:
                    merged = True
                    break
                # Skip huge outer grouping frames (dashed/solid boxes enclosing >1 real components)
                if area > 4.0 * (au - ax) * (av - ay):
                    merged = True
                    break
        if not merged:
            # Verify the box actually has external stems or internal ink (not an empty decorative box)
            band = max(scale.px(4), int(round(2.5 * scale.stroke_w)))
            outer_hits = (
                int(strong_ink[max(0, y - band) : y, x:u].sum())
                + int(strong_ink[v : min(h, v + band), x:u].sum())
                + int(strong_ink[y:v, max(0, x - band) : x].sum())
                + int(strong_ink[y:v, u : min(w, u + band)].sum())
            )
            if outer_hits >= max(scale.px(4), int(round(scale.stroke_w * 2))):
                kept.append({"box": [int(x), int(y), int(u), int(v)], "method": method})
    return kept


def _merge_1d_segments(runs: list[tuple[int, int, int]], max_axis_diff: int, max_gap: int) -> list[tuple[int, int, int]]:
    """Merge collinear segments along axis (coord, start, end)."""
    if not runs:
        return []
    runs = sorted(runs, key=lambda r: (r[0], r[1]))
    groups: list[list[tuple[int, int, int]]] = []
    for coord, s, e in runs:
        if groups and abs(coord - groups[-1][-1][0]) <= max_axis_diff:
            groups[-1].append((coord, s, e))
        else:
            groups.append([(coord, s, e)])
    merged: list[tuple[int, int, int]] = []
    for grp in groups:
        grp.sort(key=lambda r: r[1])
        cur_c_list = [grp[0][0]]
        cur_s, cur_e = grp[0][1], grp[0][2]
        for c, s, e in grp[1:]:
            if s <= cur_e + max_gap:
                cur_e = max(cur_e, e)
                cur_c_list.append(c)
            else:
                merged.append((int(round(float(np.median(cur_c_list)))), cur_s, cur_e))
                cur_c_list = [c]
                cur_s, cur_e = s, e
        merged.append((int(round(float(np.median(cur_c_list)))), cur_s, cur_e))
    return merged


def extract_wires_and_junctions(
    gray: np.ndarray,
    strong_ink: np.ndarray,
    bodies: list[dict[str, Any]],
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    neural_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Extract orthogonal wire segments, solid junctions, non-junction crossings, and hanging tips."""
    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    work = np.zeros_like(strong_ink, dtype=np.uint8)
    work[iy0:iy1, ix0:ix1] = strong_ink[iy0:iy1, ix0:ix1].astype(np.uint8)

    # Mask out closed-body interiors + borders (keep exterior pins/wires intact)
    pad_b = max(1, int(round(0.6 * scale.stroke_w)))
    for b in bodies:
        x, y, u, v = b["box"]
        work[max(0, y - pad_b) : min(h, v + pad_b + 1), max(0, x - pad_b) : min(w, u + pad_b + 1)] = 0

    min_len = max(scale.px(11), int(round(0.68 * scale.char_h)))
    max_thick = max(scale.px(6), int(round(2.8 * scale.stroke_w)))

    h_mask = cv2.morphologyEx(work, cv2.MORPH_OPEN, np.ones((1, min_len), np.uint8))
    v_mask = cv2.morphologyEx(work, cv2.MORPH_OPEN, np.ones((min_len, 1), np.uint8))

    # Filter out thick filled bars and extract clean 1D runs
    h_runs: list[tuple[int, int, int]] = []
    v_runs: list[tuple[int, int, int]] = []
    h_clean = np.zeros_like(work)
    v_clean = np.zeros_like(work)

    _, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for idx, (x, y, bw, bh, _) in enumerate(h_stats[1:].tolist(), start=1):
        if bh <= max_thick and bw >= min_len:
            h_runs.append((y + bh // 2, x, x + bw - 1))
            h_clean[y:y + bh, x:x + bw][h_lbl[y:y + bh, x:x + bw] == idx] = 1

    _, v_lbl, v_stats, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for idx, (x, y, bw, bh, _) in enumerate(v_stats[1:].tolist(), start=1):
        if bw <= max_thick and bh >= min_len:
            v_runs.append((x + bw // 2, y, y + bh - 1))
            v_clean[y:y + bh, x:x + bw][v_lbl[y:y + bh, x:x + bw] == idx] = 1

    # Optionally validate faint/broken runs or suppress false text bars using neural wire map
    prob = neural_maps["prob"] if neural_maps is not None else None
    step = int(neural_maps["step"]) if neural_maps is not None else 4

    def _neural_at(ch: int, x: float, y: float, radius: int = 1) -> float:
        if prob is None:
            return -1.0
        gx = int(np.clip(round(x / step), 0, prob.shape[2] - 1))
        gy = int(np.clip(round(y / step), 0, prob.shape[1] - 1))
        patch = prob[ch, max(0, gy - radius) : gy + radius + 1, max(0, gx - radius) : gx + radius + 1]
        return float(patch.max()) if patch.size else 0.0

    axis_tol = max(scale.px(2), int(round(0.8 * scale.stroke_w)))
    gap_tol = max(scale.px(3), int(round(1.2 * scale.stroke_w)))
    h_merged = _merge_1d_segments(h_runs, axis_tol, gap_tol)
    v_merged = _merge_1d_segments(v_runs, axis_tol, gap_tol)

    segments: list[list[int]] = []
    for y, x1, x2 in h_merged:
        segments.append([x1, y, x2, y])
    for x, y1, y2 in v_merged:
        segments.append([x, y1, x, y2])

    # Detect intersections: distinguish corners, T-joints, solid junctions, and non-junction crossings
    end_tol = max(scale.px(4), int(round(1.6 * scale.stroke_w)))
    dot_r = max(scale.px(3), int(round(1.5 * scale.stroke_w)))
    junctions: list[list[int]] = []
    crossings: list[list[int]] = []
    seg_links: list[tuple[int, int]] = []

    h_indices = [i for i, s in enumerate(segments) if s[1] == s[3]]
    v_indices = [i for i, s in enumerate(segments) if s[0] == s[2]]

    for hi in h_indices:
        hx1, hy, hx2, _ = segments[hi]
        for vi in v_indices:
            vx, vy1, _, vy2 = segments[vi]
            if not (hx1 - end_tol <= vx <= hx2 + end_tol and vy1 - end_tol <= hy <= vy2 + end_tol):
                continue
            ext_l = vx - hx1 > end_tol
            ext_r = hx2 - vx > end_tol
            ext_u = hy - vy1 > end_tol
            ext_d = vy2 - hy > end_tol
            arms = int(ext_l) + int(ext_r) + int(ext_u) + int(ext_d)
            if arms <= 3:
                # L-corner or T-joint -> electrically connected
                seg_links.append((hi, vi))
                if arms == 3:
                    junctions.append([vx, hy])
            else:
                # 4-way crossing: check diagonal ink density for a solid junction dot
                y_lo, y_hi = max(0, hy - dot_r), min(h, hy + dot_r + 1)
                x_lo, x_hi = max(0, vx - dot_r), min(w, vx + dot_r + 1)
                patch = strong_ink[y_lo:y_hi, x_lo:x_hi]
                # Measure 4 diagonal quadrants excluding central cross strip
                half = max(1, int(round(0.65 * scale.stroke_w)))
                yy, xx = np.ogrid[y_lo - hy : y_hi - hy, x_lo - vx : x_hi - vx]
                diag_mask = (np.abs(xx) >= half) & (np.abs(yy) >= half) & (xx * xx + yy * yy <= dot_r * dot_r)
                diag_cov = float(patch[diag_mask].mean()) if diag_mask.any() else 0.0

                nj = _neural_at(2, vx, hy, radius=2)
                nc = _neural_at(3, vx, hy, radius=2)
                is_junction = diag_cov >= 0.42
                if nj >= 0.0:
                    if nj >= 0.55 and nj > nc + 0.12:
                        is_junction = True
                    elif nc >= 0.55 and nc > nj + 0.12 and diag_cov < 0.65:
                        is_junction = False

                if is_junction:
                    seg_links.append((hi, vi))
                    junctions.append([vx, hy])
                else:
                    crossings.append([vx, hy])

    # Build wire groups via Union-Find
    parent = list(range(len(segments)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in seg_links:
        union(a, b)

    # Also connect collinear segments whose endpoints nearly touch
    for idx_list in (h_indices, v_indices):
        for p_i in range(len(idx_list)):
            i = idx_list[p_i]
            s1 = segments[i]
            for p_j in range(p_i + 1, len(idx_list)):
                j = idx_list[p_j]
                s2 = segments[j]
                if s1[1] == s1[3]:  # horizontal
                    if abs(s1[1] - s2[1]) <= axis_tol and min(s1[2], s2[2]) + end_tol >= max(s1[0], s2[0]):
                        union(i, j)
                else:  # vertical
                    if abs(s1[0] - s2[0]) <= axis_tol and min(s1[3], s2[3]) + end_tol >= max(s1[1], s2[1]):
                        union(i, j)

    raw_groups = [find(i) for i in range(len(segments))]
    remap: dict[int, int] = {}
    groups = [remap.setdefault(g, len(remap)) for g in raw_groups]

    # Identify hanging wire tips (endpoints not touching any perpendicular segment)
    hanging_tips: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(segments):
        is_h = y1 == y2
        ends = [((x1, y1), (-1, 0)), ((x2, y2), (1, 0))] if is_h else [((x1, y1), (0, -1)), ((x2, y2), (0, 1))]
        other_list = v_indices if is_h else h_indices
        for (ex, ey), (dx, dy) in ends:
            attached = False
            for oi in other_list:
                ox1, oy1, ox2, oy2 = segments[oi]
                if ox1 - end_tol <= ex <= ox2 + end_tol and oy1 - end_tol <= ey <= oy2 + end_tol:
                    attached = True
                    break
            if not attached:
                hanging_tips.append({
                    "x": int(ex),
                    "y": int(ey),
                    "dir": [dx, dy],
                    "seg": idx,
                    "group": groups[idx],
                    "len": int(abs(x2 - x1) + abs(y2 - y1)),
                })

    wire_mask = (h_clean | v_clean).astype(bool)
    return {
        "segments": segments,
        "groups": groups,
        "junctions": junctions,
        "crossings": crossings,
        "hanging_tips": hanging_tips,
        "wire_mask": wire_mask,
    }


def extract_framed_labels(
    strong_ink: np.ndarray,
    wires: dict[str, Any],
    bodies: list[dict[str, Any]],
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    attach_points: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect small framed global/hierarchical net labels purely from grayscale geometry.
    A frame is accepted when an end touches a hanging wire tip OR a learned attachment
    peak (prob[5]) sits at/near one of its ends."""
    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    min_h = max(scale.px(14), int(round(1.1 * scale.char_h)))
    max_h = max(scale.px(36), int(round(3.4 * scale.char_h)))
    max_w = int(round(28.0 * scale.char_h))
    min_bar = max(scale.px(12), int(round(1.0 * scale.char_h)))
    max_thick = max(scale.px(6), int(round(2.5 * scale.stroke_w)))

    work = np.zeros_like(strong_ink, dtype=np.uint8)
    work[iy0:iy1, ix0:ix1] = strong_ink[iy0:iy1, ix0:ix1].astype(np.uint8)
    for b in bodies:
        x, y, u, v = b["box"]
        work[y:v, x:u] = 0

    found: list[dict[str, Any]] = []
    wire_mask = wires.get("wire_mask")
    if wire_mask is not None:
        wire_mask = wire_mask.astype(np.uint8)
    for rotated in (False, True):
        plane = np.rot90(work, -1) if rotated else work
        wplane = (np.rot90(wire_mask, -1) if rotated else wire_mask) if wire_mask is not None else None
        ph, pw = plane.shape
        horiz = cv2.morphologyEx(plane, cv2.MORPH_OPEN, np.ones((1, min_bar), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
        bars = []
        for x, y, bw, bh, _ in stats[1:].tolist():
            if not (bh <= max_thick and min_bar <= bw <= max_w):
                continue
            cyb = y + bh // 2
            # A genuine label frame border is drawn outline ink, not a circuit wire run.
            if wplane is not None:
                band = wplane[max(0, cyb - 2):cyb + 3, x:x + bw]
                if band.size and float(band.any(axis=0).mean()) > 0.6:
                    continue
            bars.append((cyb, x, x + bw - 1))
        bars.sort()
        for i, (top, x1, x2) in enumerate(bars):
            for bot, a1, a2 in bars[i + 1 :]:
                fh = bot - top
                if fh > max_h:
                    break
                if fh < min_h or max(abs(x1 - a1), abs(x2 - a2)) > 0.65 * fh:
                    continue
                lx, rx = (x1 + a1) // 2, (x2 + a2) // 2
                fw = rx - lx
                if fw < fh * 1.05:
                    continue
                margin = max(scale.px(2), int(round(0.12 * fh)))
                inside = plane[top + margin : bot - margin + 1, lx + margin : rx - margin + 1]
                if not inside.size:
                    continue
                yi, xi = np.where(inside > 0)
                if len(xi) < scale.char_h * 0.8:
                    continue
                span_x = int(xi.max() - xi.min()) + 1
                span_y = int(yi.max() - yi.min()) + 1
                if span_x < 0.25 * fw or not (0.28 * fh <= span_y <= 0.82 * fh) or inside.mean() > 0.55:
                    continue
                # Check for pointed flag/border closure on left or right side
                cy = (top + bot) // 2
                ends_plane = []
                for side_x, direction in ((lx, -1), (rx, 1)):
                    col = side_x + direction * max(scale.px(2), int(round(0.18 * fh)))
                    if 0 <= col < pw:
                        band = plane[max(0, cy - int(round(0.38 * fh))) : min(ph, cy + int(round(0.38 * fh)) + 1), col]
                        if band.sum() >= max(2, int(round(scale.stroke_w * 0.8))):
                            ends_plane.append([int(round(side_x + direction * 0.42 * fh)), cy])
                        else:
                            ends_plane.append([side_x, cy])

                # Map coordinates back to native image frame
                tbox = [lx + margin + int(xi.min()), top + margin + int(yi.min()), lx + margin + int(xi.max()) + 1, top + margin + int(yi.max()) + 1]
                fbox = [lx, top, rx, bot]
                if rotated:
                    # plane was rotated 90 CW from work: (px, py) -> native (py, h - 1 - px)
                    def _unrot_pt(px: int, py: int) -> list[int]:
                        return [int(py), int(h - 1 - px)]

                    def _unrot_box(bx: list[int]) -> list[int]:
                        pts = [_unrot_pt(bx[0], bx[1]), _unrot_pt(bx[2], bx[3])]
                        return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]

                    tbox_n = _unrot_box(tbox)
                    fbox_n = _unrot_box(fbox)
                    ends_n = [_unrot_pt(ep[0], ep[1]) for ep in ends_plane]
                else:
                    tbox_n, fbox_n, ends_n = tbox, fbox, ends_plane

                # Accept when an end touches a hanging wire tip or a learned attachment peak
                tip_tol = max(scale.px(10), int(round(0.95 * scale.char_h)))
                best_tip = None
                best_d = 1e9
                for ep in ends_n:
                    for tip in wires["hanging_tips"]:
                        d = hypot(ep[0] - tip["x"], ep[1] - tip["y"])
                        if d < best_d:
                            best_d = d
                            best_tip = tip
                attach_hit = None
                if attach_points:
                    for ep in ends_n:
                        for ap in attach_points:
                            d = hypot(ep[0] - ap["x"], ep[1] - ap["y"])
                            if d <= tip_tol and (attach_hit is None or d < attach_hit[0]):
                                attach_hit = (d, ep, ap)
                if best_tip is not None and best_d <= tip_tol:
                    found.append({
                        "box": tbox_n,
                        "frame": fbox_n,
                        "ends": ends_n,
                        "rotated": rotated,
                        "group": best_tip["group"],
                        "tip_xy": [best_tip["x"], best_tip["y"]],
                    })
                elif attach_hit is not None:
                    ep = attach_hit[1]
                    grp = None
                    attach_tol = max(scale.px(12), 1.0 * scale.char_h)
                    if "path_tree" in wires:
                        d, idx = wires["path_tree"].query([ep[0], ep[1]])
                        if d <= attach_tol:
                            grp = int(wires["path_groups"][idx])
                    else:
                        bd = attach_tol
                        for seg, g in zip(wires["segments"], wires["groups"], strict=True):
                            x1, y1, x2, y2 = seg
                            if y1 == y2:
                                d = abs(ep[1] - y1) if x1 <= ep[0] <= x2 else min(hypot(ep[0] - x1, ep[1] - y1), hypot(ep[0] - x2, ep[1] - y2))
                            else:
                                d = abs(ep[0] - x1) if y1 <= ep[1] <= y2 else min(hypot(ep[0] - x1, ep[1] - y1), hypot(ep[0] - x2, ep[1] - y2))
                            if d < bd:
                                bd, grp = d, g
                    if grp is not None:
                        found.append({
                            "box": tbox_n,
                            "frame": fbox_n,
                            "ends": ends_n,
                            "rotated": rotated,
                            "group": grp,
                            "tip_xy": [int(ep[0]), int(ep[1])],
                        })
    return found


def extract_text_candidates(
    gray: np.ndarray,
    soft_ink: np.ndarray,
    wires: dict[str, Any],
    bodies: list[dict[str, Any]],
    framed_labels: list[dict[str, Any]],
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """Extract horizontal & vertical text boxes purely from single-channel ink, with overbar detection."""
    h, w = soft_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    text_ink = np.zeros_like(soft_ink, dtype=np.uint8)
    text_ink[iy0:iy1, ix0:ix1] = soft_ink[iy0:iy1, ix0:ix1].astype(np.uint8)

    # Erase long straight wire strokes carefully (1px dilation preserves nearby letters)
    wire_erase = cv2.dilate(wires["wire_mask"].astype(np.uint8), np.ones((3, 3), np.uint8))
    text_ink[wire_erase > 0] = 0

    # Erase closed-body outlines & interiors (body edge pin reader handles body pins separately)
    pad_b = max(scale.px(2), int(round(scale.stroke_w)))
    for b in bodies:
        x, y, u, v = b["box"]
        text_ink[max(0, y - pad_b) : min(h, v + pad_b + 1), max(0, x - pad_b) : min(w, u + pad_b + 1)] = 0

    # Erase framed label interiors (already extracted as dedicated framed labels)
    for fl in framed_labels:
        x, y, u, v = fl["frame"]
        text_ink[max(0, y - 2) : min(h, v + 3), max(0, x - 2) : min(w, u + 3)] = 0

    # Filter connected components to character-like blobs
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(text_ink, connectivity=8)
    min_h = max(scale.px(5), int(round(0.24 * scale.char_h)))
    max_h = max(scale.px(32), int(round(2.4 * scale.char_h)))
    max_w = max(scale.px(40), int(round(3.2 * scale.char_h)))

    char_mask = np.zeros_like(text_ink)
    for idx, (x, y, cw, ch, area) in enumerate(stats[1:].tolist(), start=1):
        if min_h <= ch <= max_h and scale.px(2) <= cw <= max_w:
            if area >= max(4, int(round(scale.stroke_w * 2))) and area / max(1, cw * ch) <= 0.92:
                char_mask[y:y + ch, x:x + cw][lbl[y:y + ch, x:x + cw] == idx] = 1

    # Overbar checks must ignore circuit wires: a wire running just above a local net
    # label is not an active-low bar.
    overbar_ink = soft_ink.astype(np.uint8).copy()
    wm = wires.get("wire_mask")
    if wm is not None:
        overbar_ink[wm.astype(bool)] = 0
    boxes: list[dict[str, Any]] = []

    def _cluster_orientation(mask: np.ndarray, rotated: bool) -> None:
        mh, mw = mask.shape
        dx = max(scale.px(4), int(round(0.42 * scale.char_h)))
        dy = max(1, int(round(0.08 * scale.char_h)))
        joined = cv2.dilate(mask, np.ones((dy * 2 + 1, dx * 2 + 1), np.uint8))
        _, _, cstats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for x, y, cw, ch, _ in cstats[1:].tolist():
            x0, y0 = x + dx, y + dy
            x1, y1 = x + cw - dx, y + ch - dy
            bw, bh = x1 - x0, y1 - y0
            if bw <= scale.px(2) or bh <= scale.px(2):
                continue
            if not (0.48 * scale.char_h <= bh <= 2.3 * scale.char_h):
                continue
            if bw > 34 * scale.char_h:
                continue
            # Require at least one horizontal-looking aspect when rotated to avoid re-reading horizontal words vertically
            if rotated and bw < 1.25 * bh:
                continue
            sub = mask[max(0, y0) : min(mh, y1), max(0, x0) : min(mw, x1)]
            if sub.sum() < max(scale.area(8), int(round(scale.char_h * 0.5))):
                continue
            # Tighten to actual ink pixels
            yy, xx = np.where(sub > 0)
            tx0, ty0 = max(0, x0) + int(xx.min()), max(0, y0) + int(yy.min())
            tx1, ty1 = max(0, x0) + int(xx.max()) + 1, max(0, y0) + int(yy.max()) + 1
            if rotated and (tx1 - tx0) < 1.25 * (ty1 - ty0):
                continue

            # Detect continuous active-low overbar immediately above text (including 100% full-width bars!)
            ob_plane = np.rot90(overbar_ink, -1) if rotated else overbar_ink
            ob_top = max(0, ty0 - max(scale.px(4), int(round(0.7 * scale.char_h))))
            ob_bot = max(ob_top, ty0 - 1)
            has_overbar = False
            if ob_bot > ob_top and (tx1 - tx0) >= int(round(1.2 * scale.char_h)):
                strip = ob_plane[ob_top:ob_bot, tx0:tx1]
                row_cov = strip.mean(axis=1)
                if row_cov.size and float(row_cov.max()) >= 0.70:
                    # Verify thin bar (not a solid thick block)
                    bar_rows = int((row_cov >= 0.65).sum())
                    if 1 <= bar_rows <= max(scale.px(5), int(round(2.5 * scale.stroke_w))):
                        # A true overbar spans only the text width; a circuit wire running
                        # above the text continues well past both ends -> not an overbar.
                        r = int(np.argmax(row_cov))
                        row = ob_plane[ob_top + r]
                        xs = np.flatnonzero(row)
                        if xs.size:
                            # contiguous run containing the text centre
                            cxm = (tx0 + tx1) // 2
                            splits = np.flatnonzero(np.diff(xs) > 1)
                            bounds = np.split(xs, splits + 1)
                            run = next((b for b in bounds if b[0] <= cxm <= b[-1]), None)
                            if run is not None:
                                ext = max(tx0 - int(run[0]), int(run[-1]) - tx1)
                                if ext <= max(scale.px(3), int(round(0.6 * scale.char_h))):
                                    has_overbar = True
                            else:
                                has_overbar = True

            if rotated:
                # 90 CW rotated plane -> native (x, y) = (py, h - 1 - px)
                pts = [(ty0, h - 1 - tx0), (ty1, h - 1 - tx1)]
                nbox = [int(min(p[0] for p in pts)), int(min(p[1] for p in pts)), int(max(p[0] for p in pts)), int(max(p[1] for p in pts))]
            else:
                nbox = [int(tx0), int(ty0), int(tx1), int(ty1)]

            boxes.append({
                "box": nbox,
                "rotated": rotated,
                "overbar": has_overbar,
                "mean_gray": float(gray[nbox[1] : nbox[3], nbox[0] : nbox[2]].mean()) if nbox[3] > nbox[1] and nbox[2] > nbox[0] else 255.0,
            })

    _cluster_orientation(char_mask, rotated=False)
    _cluster_orientation(cv2.rotate(char_mask, cv2.ROTATE_90_CLOCKWISE), rotated=True)

    # Deduplicate overlapping boxes across orientations (keep the tighter/more elongated word box)
    boxes.sort(key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]), reverse=True)
    kept: list[dict[str, Any]] = []
    for item in boxes:
        x, y, u, v = item["box"]
        area = max(1, (u - x) * (v - y))
        dup = False
        for prev in kept:
            ax, ay, au, av = prev["box"]
            inter = max(0, min(u, au) - max(x, ax)) * max(0, min(v, av) - max(y, ay))
            if inter > 0.65 * min(area, max(1, (au - ax) * (av - ay))):
                # Prefer the orientation where word length > word height
                cur_aspect = (v - y) / max(1, u - x) if item["rotated"] else (u - x) / max(1, v - y)
                prev_aspect = (av - ay) / max(1, au - ax) if prev["rotated"] else (au - ax) / max(1, av - ay)
                if cur_aspect > prev_aspect * 1.15:
                    prev.update(item)
                dup = True
                break
        if not dup:
            kept.append(item)
    return kept


WIRE_GATE_THR = 0.20
WIRE_HOLE_BRIDGE = 9


def _gate_wire_run(profile: np.ndarray, min_len: int, max_short_len: int) -> list[tuple[int, int]]:
    """Split a pixel-continuous ink run into semantic wire stretches using the learned
    wire heatmap as a gate. Short heatmap holes (1-2 grid cells) are bridged so a real
    wire never fragments; long low-probability stretches (text bars, frames) are cut."""
    from scipy import ndimage

    ok = profile >= WIRE_GATE_THR
    closed = ndimage.binary_closing(ok, structure=np.ones(WIRE_HOLE_BRIDGE, dtype=bool))
    lbl, n = ndimage.label(closed)
    stretches: list[tuple[int, int]] = []
    for i in range(1, n + 1):
        idx = np.flatnonzero(lbl == i)
        s, e = int(idx[0]), int(idx[-1])
        if e - s + 1 < min_len:
            continue
        if float(np.percentile(profile[s : e + 1], 70)) >= WIRE_GATE_THR:
            stretches.append((s, e))
    if not stretches and len(profile) <= max_short_len and float(profile.mean()) >= 0.12:
        stretches.append((0, len(profile) - 1))
    return stretches


def _orthogonal_links(
    segments: list[list[int]],
    strong_ink: np.ndarray,
    scale: PageScale,
    prob: np.ndarray | None,
    step: int,
) -> tuple[list[tuple[int, int]], list[list[int]], list[list[int]]]:
    """Connect corners/T-joints; arbitrate 4-way crossings with diagonal solid-dot ink
    plus the learned junction/crossing channels (no short across plain crossings)."""
    h, w = strong_ink.shape
    end_tol = max(scale.px(4), int(round(1.6 * scale.stroke_w)))
    dot_r = max(scale.px(3), int(round(1.5 * scale.stroke_w)))
    junctions: list[list[int]] = []
    crossings: list[list[int]] = []
    seg_links: list[tuple[int, int]] = []

    def _neural_at(ch: int, x: float, y: float, radius: int = 2) -> float:
        if prob is None:
            return -1.0
        gx = int(np.clip(round(x / step), 0, prob.shape[2] - 1))
        gy = int(np.clip(round(y / step), 0, prob.shape[1] - 1))
        patch = prob[ch, max(0, gy - radius) : gy + radius + 1, max(0, gx - radius) : gx + radius + 1]
        return float(patch.max()) if patch.size else 0.0

    h_indices = [i for i, s in enumerate(segments) if s[1] == s[3]]
    v_indices = [i for i, s in enumerate(segments) if s[0] == s[2]]
    for hi in h_indices:
        hx1, hy, hx2, _ = segments[hi]
        for vi in v_indices:
            vx, vy1, _, vy2 = segments[vi]
            if not (hx1 - end_tol <= vx <= hx2 + end_tol and vy1 - end_tol <= hy <= vy2 + end_tol):
                continue
            arms = int(vx - hx1 > end_tol) + int(hx2 - vx > end_tol) + int(hy - vy1 > end_tol) + int(vy2 - hy > end_tol)
            if arms <= 2:
                seg_links.append((hi, vi))
                continue
            y_lo, y_hi = max(0, hy - dot_r), min(h, hy + dot_r + 1)
            x_lo, x_hi = max(0, vx - dot_r), min(w, vx + dot_r + 1)
            patch = strong_ink[y_lo:y_hi, x_lo:x_hi]
            half = max(1, int(round(0.65 * scale.stroke_w)))
            yy, xx = np.ogrid[y_lo - hy : y_hi - hy, x_lo - vx : x_hi - vx]
            diag_mask = (np.abs(xx) >= half) & (np.abs(yy) >= half) & (xx * xx + yy * yy <= dot_r * dot_r)
            diag_cov = float(patch[diag_mask].mean()) if diag_mask.any() else 0.0
            nj = _neural_at(2, vx, hy)
            nc = _neural_at(3, vx, hy)
            is_junction = diag_cov >= 0.42
            if nj >= 0.0:
                if nj >= 0.55 and nj > nc + 0.12:
                    is_junction = True
                elif nc >= 0.55 and nc > nj + 0.12 and diag_cov < 0.65:
                    is_junction = False
            if arms == 3:
                # A T-joint needs positive dot/junction evidence: a crossing whose fourth
                # arm was lost to heatmap fragmentation must NOT be shorted into a T.
                if is_junction or nj >= 0.4:
                    seg_links.append((hi, vi))
                    junctions.append([vx, hy])
                else:
                    crossings.append([vx, hy])
            elif is_junction:
                seg_links.append((hi, vi))
                junctions.append([vx, hy])
            else:
                crossings.append([vx, hy])
    return seg_links, junctions, crossings


def hybrid_wire_paths(
    strong_ink: np.ndarray,
    bodies: list[dict[str, Any]],
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    prob: np.ndarray,
    step: int,
    wire_gate: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full-resolution pixel-continuous orthogonal ink runs gated by the learned wire
    heatmap. Ink continuity survives heatmap dropouts; the semantic gate rejects text
    bars, decorative frames and device internals. Junction/crossing arbitration and
    union-find grouping then yield highly connected wire groups and true hanging tips.

    wire_gate: optional unsupervised chroma wire-layer mask (Breakthrough B). On multi-color
    pages it removes text/symbol ink from wire extraction; on gray pages it is None."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    work = np.zeros_like(strong_ink, dtype=np.uint8)
    work[iy0:iy1, ix0:ix1] = strong_ink[iy0:iy1, ix0:ix1].astype(np.uint8)
    if wire_gate is not None:
        # Keep wire-layer ink plus a 1px halo so anti-aliased wire edges survive.
        gate = cv2.dilate(wire_gate.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        work[~gate] = 0
    pad_b = max(1, int(round(0.6 * scale.stroke_w)))
    for b in bodies:
        x, y, u, v = b["box"]
        work[max(0, y - pad_b) : min(h, v + pad_b + 1), max(0, x - pad_b) : min(w, u + pad_b + 1)] = 0

    min_len = max(scale.px(11), int(round(0.68 * scale.char_h)))
    max_thick = max(scale.px(8), int(round(3.6 * scale.stroke_w)))
    max_short = int(round(2.5 * scale.char_h))
    wmax = ndimage.maximum_filter(prob[4], size=3)

    h_mask = cv2.morphologyEx(work, cv2.MORPH_OPEN, np.ones((1, min_len), np.uint8))
    v_mask = cv2.morphologyEx(work, cv2.MORPH_OPEN, np.ones((min_len, 1), np.uint8))

    h_raw: list[tuple[int, int, int]] = []
    v_raw: list[tuple[int, int, int]] = []
    _, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for x, y, bw, bh, area in h_stats[1:].tolist():
        if bw >= min_len and area / max(1, bw) <= max_thick:
            h_raw.append((y + bh // 2, x, x + bw - 1))
    _, v_lbl, v_stats, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for x, y, bw, bh, area in v_stats[1:].tolist():
        if bh >= min_len and area / max(1, bh) <= max_thick:
            v_raw.append((x + bw // 2, y, y + bh - 1))

    def _profile(axis: int, coord: int, lo: int, hi: int) -> np.ndarray:
        if axis == 0:
            gy = int(np.clip(round(coord / step), 0, wmax.shape[0] - 1))
            gx = np.clip(np.round(np.arange(lo, hi + 1) / step).astype(int), 0, wmax.shape[1] - 1)
            return wmax[gy, gx]
        gx = int(np.clip(round(coord / step), 0, wmax.shape[1] - 1))
        gy = np.clip(np.round(np.arange(lo, hi + 1) / step).astype(int), 0, wmax.shape[0] - 1)
        return wmax[gy, gx]

    h_kept: list[tuple[int, int, int]] = []
    v_kept: list[tuple[int, int, int]] = []
    h_rej: list[tuple[int, int, int]] = []
    v_rej: list[tuple[int, int, int]] = []
    for axis, raw, kept, rej in ((0, h_raw, h_kept, h_rej), (1, v_raw, v_kept, v_rej)):
        for coord, lo, hi in raw:
            prof = _profile(axis, coord, lo, hi)
            stretches = _gate_wire_run(prof, min_len, max_short)
            covered = np.zeros(hi - lo + 1, dtype=bool)
            for s, e in stretches:
                kept.append((coord, lo + s, lo + e))
                covered[s : e + 1] = True
            lbl, n = ndimage.label(~covered)
            for i in range(1, n + 1):
                idx = np.flatnonzero(lbl == i)
                s, e = int(idx[0]), int(idx[-1])
                if e - s + 1 >= scale.px(6):
                    rej.append((coord, lo + s, lo + e))

    # Rescue pass: heatmap dropouts on real wires. A rejected interval is restored when
    # its ink is a thin collinear line (no component symbol bulk) and an endpoint anchors
    # to already-kept wire ink, a pin/endpoint peak, or a solid junction dot.
    pmax = ndimage.maximum_filter(np.maximum(prob[0], prob[1]), size=3)
    jmax = ndimage.maximum_filter(prob[2], size=3)
    anchor_r = max(scale.px(8), 0.7 * scale.char_h)
    gap_tol = max(scale.px(6), int(round(2.2 * scale.stroke_w)))
    end_tol = max(scale.px(4), int(round(1.6 * scale.stroke_w)))
    band = max_thick + 2
    max_rescue = max(scale.px(16), int(round(1.6 * scale.char_h)))

    def _thin_only(axis: int, coord: int, lo: int, hi: int) -> bool:
        if axis == 0:
            strip = strong_ink[max(0, coord - band) : coord + band + 1, lo : hi + 1]
            heights = strip.sum(axis=0)
        else:
            strip = strong_ink[lo : hi + 1, max(0, coord - band) : coord + band + 1]
            heights = strip.sum(axis=1)
        return float((heights <= max_thick).mean()) >= 0.8

    def _anchored(axis: int, coord: int, lo: int, hi: int, same_arr: tuple, other_arr: tuple) -> bool:
        for ex, ey in (((lo, coord), (hi, coord)) if axis == 0 else ((coord, lo), (coord, hi))):
            gx = int(np.clip(round(ex / step), 0, prob.shape[2] - 1))
            gy = int(np.clip(round(ey / step), 0, prob.shape[1] - 1))
            if pmax[gy, gx] >= 0.45 or jmax[gy, gx] >= 0.5:
                return True
            cs, ss, es = same_arr
            if cs.size and np.any((np.abs(cs - coord) <= axis_tol) & (ss - gap_tol <= ex) & (ex <= es + gap_tol)):
                return True
            cs, ss, es = other_arr
            if axis == 0:
                hit = (ss - end_tol <= ey) & (ey <= es + end_tol) & (lo - end_tol <= cs) & (cs <= hi + end_tol)
            else:
                hit = (ss - end_tol <= ex) & (ex <= es + end_tol) & (lo - end_tol <= cs) & (cs <= hi + end_tol)
            if cs.size and np.any(hit):
                return True
        return False

    axis_tol = max(scale.px(2), int(round(0.8 * scale.stroke_w)))
    for _ in range(2):
        h_arr = tuple(np.asarray(v, dtype=np.int32) for v in zip(*h_kept)) if h_kept else (np.empty(0, np.int32),) * 3
        v_arr = tuple(np.asarray(v, dtype=np.int32) for v in zip(*v_kept)) if v_kept else (np.empty(0, np.int32),) * 3
        for axis, rej, kept, other_arr in ((0, h_rej, h_kept, v_arr), (1, v_rej, v_kept, h_arr)):
            same_arr = h_arr if axis == 0 else v_arr
            still: list[tuple[int, int, int]] = []
            for coord, lo, hi in rej:
                # Only bridge short heat-map dropouts (a few cells). Restoring long missing
                # stretches would fuse distinct collinear nets into one over-merged group.
                if hi - lo + 1 > max_rescue:
                    still.append((coord, lo, hi))
                    continue
                if _thin_only(axis, coord, lo, hi) and _anchored(axis, coord, lo, hi, same_arr, other_arr):
                    kept.append((coord, lo, hi))
                else:
                    still.append((coord, lo, hi))
            rej[:] = still

    h_merged = _merge_1d_segments(h_kept, axis_tol, gap_tol)
    v_merged = _merge_1d_segments(v_kept, axis_tol, gap_tol)

    segments: list[list[int]] = []
    for y, x1, x2 in h_merged:
        segments.append([x1, y, x2, y])
    for x, y1, y2 in v_merged:
        segments.append([x, y1, x, y2])

    seg_links, junctions, crossings = _orthogonal_links(segments, strong_ink, scale, prob, step)

    parent = list(range(len(segments)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in seg_links:
        union(a, b)

    end_tol = max(scale.px(4), int(round(1.6 * scale.stroke_w)))
    h_indices = [i for i, s in enumerate(segments) if s[1] == s[3]]
    v_indices = [i for i, s in enumerate(segments) if s[0] == s[2]]
    for idx_list in (h_indices, v_indices):
        for p_i in range(len(idx_list)):
            i = idx_list[p_i]
            s1 = segments[i]
            for p_j in range(p_i + 1, len(idx_list)):
                j = idx_list[p_j]
                s2 = segments[j]
                if s1[1] == s1[3]:
                    if abs(s1[1] - s2[1]) <= axis_tol and min(s1[2], s2[2]) + end_tol >= max(s1[0], s2[0]):
                        union(i, j)
                else:
                    if abs(s1[0] - s2[0]) <= axis_tol and min(s1[3], s2[3]) + end_tol >= max(s1[1], s2[1]):
                        union(i, j)

    raw_groups = [find(i) for i in range(len(segments))]
    remap: dict[int, int] = {}
    groups = [remap.setdefault(g, len(remap) + 1) for g in raw_groups]

    hanging_tips: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(segments):
        is_h = y1 == y2
        ends = [((x1, y1), (-1, 0)), ((x2, y2), (1, 0))] if is_h else [((x1, y1), (0, -1)), ((x2, y2), (0, 1))]
        other_list = v_indices if is_h else h_indices
        for (ex, ey), (dx, dy) in ends:
            attached = False
            for oi in other_list:
                ox1, oy1, ox2, oy2 = segments[oi]
                if ox1 - end_tol <= ex <= ox2 + end_tol and oy1 - end_tol <= ey <= oy2 + end_tol:
                    attached = True
                    break
            if not attached:
                hanging_tips.append({
                    "x": int(ex), "y": int(ey), "dir": [dx, dy],
                    "seg": idx, "group": groups[idx],
                    "len": int(abs(x2 - x1) + abs(y2 - y1)),
                })

    # Dense sample points for fast nearest-wire queries (same interface as before)
    pts: list[tuple[float, float]] = []
    gids: list[int] = []
    sample_step = max(2, step // 2)
    for (x1, y1, x2, y2), g in zip(segments, groups, strict=True):
        length = abs(x2 - x1) + abs(y2 - y1)
        n = max(2, length // sample_step + 1)
        for t in np.linspace(0.0, 1.0, n):
            pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
            gids.append(g)
    points = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    groups_arr = np.asarray(gids, dtype=np.int32)

    wire_mask = np.zeros((h, w), dtype=bool)
    thick = max(scale.px(2), int(round(scale.stroke_w)))
    for x1, y1, x2, y2 in segments:
        if y1 == y2:
            wire_mask[max(0, y1 - thick // 2) : y1 + thick // 2 + 1, x1 : x2 + 1] = True
        else:
            wire_mask[y1 : y2 + 1, max(0, x1 - thick // 2) : x1 + thick // 2 + 1] = True
    return {
        "segments": segments,
        "groups": groups,
        "junctions": junctions,
        "crossings": crossings,
        "hanging_tips": hanging_tips,
        "wire_mask": wire_mask,
        "path_points": points,
        "path_groups": groups_arr,
        "path_tree": cKDTree(points),
        "step": step,
    }


def unified_mono_wire_paths(
    hybrid_wires: dict[str, Any],
    strong_ink: np.ndarray,
    bodies: list[dict[str, Any]],
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    text_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-trace gated monochrome wire ink through the SAME unified skeleton arbitration
    as the color layer path: true T-junctions always conduct, dotted 4-ways merge,
    undotted 4-ways keep straight-through separation, collinear gaps bridge. Color is
    an optional layer-separation signal, never a prerequisite for wire tracing.

    The mask copies the REAL ink along the semantically-kept runs (not a segment
    redraw), so junction dots, corner continuity and anti-aliased strokes survive
    thinning; component bodies and detected text are carved back out."""
    from layer_topology import layer_wire_paths

    h, w = strong_ink.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    mask = np.zeros((h, w), dtype=bool)
    band = max(scale.px(2), int(round(1.2 * scale.stroke_w)))
    for x1, y1, x2, y2 in hybrid_wires["segments"]:
        if y1 == y2:
            ya, yb = max(0, y1 - band), min(h, y1 + band + 1)
            mask[ya:yb, x1:x2 + 1] |= strong_ink[ya:yb, x1:x2 + 1]
        else:
            xa, xb = max(0, x1 - band), min(w, x1 + band + 1)
            mask[y1:y2 + 1, xa:xb] |= strong_ink[y1:y2 + 1, xa:xb]
    dot_r = max(scale.px(3), int(round(2.0 * scale.stroke_w)))
    for jx, jy in hybrid_wires.get("junctions", []):
        jx, jy = int(jx), int(jy)
        ya, yb = max(0, jy - dot_r), min(h, jy + dot_r + 1)
        xa, xb = max(0, jx - dot_r), min(w, jx + dot_r + 1)
        yy, xx = np.ogrid[ya - jy:yb - jy, xa - jx:xb - jx]
        disk = xx * xx + yy * yy <= dot_r * dot_r
        mask[ya:yb, xa:xb] |= strong_ink[ya:yb, xa:xb] & disk
    pad_b = max(1, int(round(0.6 * scale.stroke_w)))
    for b in bodies:
        x, y, u, v = b["box"]
        mask[max(0, y - pad_b):min(h, v + pad_b + 1), max(0, x - pad_b):min(w, u + pad_b + 1)] = False
    if text_boxes:
        for tb in text_boxes:
            x, y, u, v = tb["box"]
            mask[max(0, y):min(h, v), max(0, x):min(w, u)] = False
    work = np.zeros((h, w), dtype=bool)
    work[iy0:iy1, ix0:ix1] = mask[iy0:iy1, ix0:ix1]
    return layer_wire_paths(work, scale, inner_bounds, bridge_boxes=text_boxes)


def attachment_peaks(
    prob: np.ndarray,
    step: int,
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    thr: float = 0.5,
) -> list[dict[str, Any]]:
    """Local maxima of the learned attachment channel (power-symbol / net-label anchors)."""
    from scipy import ndimage

    p = prob[5]
    r = max(2, int(round(0.5 * scale.char_h / step)))
    peaks = (p >= thr) & (p >= ndimage.maximum_filter(p, size=2 * r + 1))
    ix0, iy0, ix1, iy1 = inner_bounds
    out: list[dict[str, Any]] = []
    for y, x in np.argwhere(peaks):
        px, py = (x + 0.5) * step, (y + 0.5) * step
        if ix0 <= px <= ix1 and iy0 <= py <= iy1:
            out.append({"x": float(px), "y": float(py), "score": float(p[y, x])})
    return out


def neural_pin_proposals(
    prob: np.ndarray,
    step: int,
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    strong_ink: np.ndarray,
) -> list[dict[str, Any]]:
    """Extract pin/endpoint contact proposals from learned single-channel heatmaps."""
    from scipy import ndimage

    ix0, iy0, ix1, iy1 = inner_bounds
    proposals: list[dict[str, Any]] = []
    nms_r = max(2, int(round(0.35 * scale.char_h / step)))
    for ch, kind, thr in ((0, "pin", 0.45), (1, "endpoint", 0.5)):
        p = prob[ch]
        peaks = (p >= thr) & (p >= ndimage.maximum_filter(p, size=2 * nms_r + 1))
        for y, x in np.argwhere(peaks):
            px, py = (x + 0.5) * step, (y + 0.5) * step
            if not (ix0 <= px <= ix1 and iy0 <= py <= iy1):
                continue
            proposals.append({"x": float(px), "y": float(py), "score": float(p[y, x]), "kind": kind})
    # Merge pin/endpoint duplicates (pin wins), greedy by score
    proposals.sort(key=lambda d: -d["score"])
    kept: list[dict[str, Any]] = []
    merge_r = max(scale.px(6), 0.5 * scale.char_h)
    for pr in proposals:
        if any(hypot(pr["x"] - k["x"], pr["y"] - k["y"]) <= merge_r for k in kept):
            continue
        kept.append(pr)
    return kept


def _quantized_roles(tone, sample, soft, wire, symbol, text, scale, *, achromatic=False):
    """Recover sharp boundaries when separate inks survive grayscale conversion.

    Repeated levels are page-local observations. Require both statistical
    separation and long physical runs before trusting the inferred roles.
    """
    bins = tone[sample]
    if len(bins) < 100:
        return None
    n = np.bincount(bins, minlength=256)
    common = n > .002 * len(bins)
    if n[common].sum() < .65 * len(bins) or common.sum() < 2:
        return None
    def mean(field):
        return np.bincount(bins, field[sample], minlength=len(n)) / np.maximum(1,n)
    pw, ps, pt = mean(wire), mean(symbol), mean(text)
    # Dense regions offer repeated centerline samples despite blurred edges.
    score = np.maximum(0, pw - .6*ps - .2*pt)
    wi = int(np.argmax(np.sqrt(n)*score**2*common))
    if achromatic:
        # Native tiles see patches of margin, table rules and lettering
        # with very weak responses. Distinguish the ink with sustained
        # wire support from a lighter edge with a higher peak response.
        eligible = common & (pw >= .20) & (pw > 1.18*ps) & (pw > 1.45*pt)
        if not eligible.any():
            return None
        wi = int(np.argmax(n**.75 * score * eligible))
    elif pw[wi] < .36 or pw[wi] < ps[wi] + .16:
        return None
    candidates = common & (pw < .78*pw[wi]) & (pt < .52) & (ps > .05)
    if not candidates.any():
        return None
    si = int(np.argmax(n * candidates * (ps+.08) / (pt+.15)))
    if n[si] < .015*len(bins) or n[wi] < .006*len(bins):
        return None
    wire_core = (tone == wi)
    symbol_core = (tone == si)
    line = np.ones((1, max(scale.px(4),round(scale.char_h))), np.uint8)
    core = wire_core.astype(np.uint8)
    straight = cv2.morphologyEx(core, cv2.MORPH_OPEN, line) | cv2.morphologyEx(core, cv2.MORPH_OPEN, line.T)
    if straight[sample].sum() < .2*n[wi]:
        return None
    # Associate antialias levels only when spatial adjacency agrees.
    k = np.ones((3,3),np.uint8)
    near_w = cv2.dilate(core,k).astype(bool)
    near_s = cv2.dilate(symbol_core.astype(np.uint8),k).astype(bool)
    aw, ass = mean(near_w), mean(near_s)
    w_extra = (aw > .45) & (aw > 2*ass) & (pw > ps)
    s_extra = (ass > .45) & (ass > 2*aw) & (pt < .55)
    # Thin lines may be sampled between pixel centers along their entire
    # length. Accept repeated supporting levels with directional evidence.
    weak = common & (pw > .58*pw[wi]) & (pw > ps+.15) & (pt < .5)
    if achromatic:
        # Fainter antialias levels must follow strokes of the winning
        # ink, never the side of an adjacent component outline.
        weak |= (common & (pw>.62*pw[wi]) & (pw>1.18*ps) &
                 (pt<.38) & (aw>ass) & (aw>.12))
        weak &= (ass<.5) | (aw>ass)
    thin = weak[tone].astype(np.uint8)
    span = np.ones((1,max(scale.px(3),round(.55*scale.char_h))),np.uint8)
    long = cv2.morphologyEx(thin,cv2.MORPH_OPEN,span) | cv2.morphologyEx(thin,cv2.MORPH_OPEN,span.T)
    supported = (mean(long) > .12) & weak
    wm = wire_core | (near_w & soft & w_extra[tone] & ~symbol_core)
    # Extra levels can also contain lettering. Bridge along existing
    # conductors only when a sustained straight run supports the added ink.
    wm |= supported[tone] & long.astype(bool) & ~near_s
    sm = symbol_core | (near_s & soft & s_extra[tone] & ~wire_core)
    return wm, sm & ~wm


def geometry_candidate(image, front, provider, geom5=None):
    """Trace one independent learned W/S split on physical ink."""
    from layer_topology import layer_wire_paths
    from text_detector import detect_text_boxes, raw_boxes
    from chroma_layers import hue_invariant_gray

    projection = hue_invariant_gray(image)
    if geom5 is None:
        geom5 = provider(image if getattr(provider, "accepts_color", False) else projection)
    if geom5 is None:
        return None
    if front["scale"].p_pitch is None:
        front = dict(front, scale=with_pitch(front["scale"], provider))
    cuts = provider.thresholds
    if front["chroma_multicolor"]:
        from layer_topology import parallel_terminal_rows
        rows = parallel_terminal_rows(front, geom5, cuts)
        if rows:
            trace, banks = rows
            return dict(front, wires=trace, terminal_rows=banks, geom_route="fused")
    wire, symbol, pin, junction, crossing = geom5
    scale, bounds = front["scale"], front["inner_bounds"]
    strong, soft = front["strong_ink"], front["soft_ink"]
    boxes = front.get("_projection_boxes")
    if boxes is None:
        boxes = raw_boxes(projection)
    text = np.zeros_like(strong, dtype=bool)
    for entry in boxes:
        x, y, u, v = entry["box"]
        text[max(0,y):v, max(0,x):u] = True
    pins = pin >= cuts["pin"]
    def grow(seed, support):
        count, labels = cv2.connectedComponents((seed | support).astype(np.uint8))
        keep = np.zeros(count, bool)
        keep[labels[seed]] = True
        return keep[labels]

    # Retain thin stubs connected to confident ink. Exclude lettering unless
    # a learned pin or a continuous line supports the overlap.
    seeds = strong & (wire >= .45)
    span = max(scale.px(3), int(round(3 * scale.stroke_w)))
    runs = seeds.astype(np.uint8)
    through = (cv2.morphologyEx(runs, cv2.MORPH_OPEN, np.ones((1, span), np.uint8)) |
               cv2.morphologyEx(runs, cv2.MORPH_OPEN, np.ones((span, 1), np.uint8))).astype(bool)
    wire_ok = ~text | pins | through
    wm = grow(seeds & wire_ok, soft & (wire >= .25) & (symbol < .65) & wire_ok)
    symbol_ok = ~text | pins
    sm = grow(strong & (symbol >= .60) & symbol_ok,
              soft & (symbol >= .30) & (wire < .65) & symbol_ok)
    # Pool learned evidence across repeated ink tones on quantized vector exports.
    # Continuous-tone scans or ambiguous splits keep local hysteresis.
    tone = front["gray"]
    x, y, u, v = bounds
    sample = strong.copy()
    sample[:y] = sample[v:] = False
    sample[:, :x] = sample[:, u:] = False
    sample &= ~text
    bins = tone[sample]
    count = np.bincount(bins, minlength=256)
    pw = np.bincount(bins, wire[sample], minlength=256) / np.maximum(count, 1)
    ps = np.bincount(bins, symbol[sample], minlength=256) / np.maximum(count, 1)
    stable = count > .003 * len(bins)
    wtones = stable & (pw > .6) & (pw > ps + .15)
    stones = stable & (ps > .65) & (ps > pw + .15)
    if min(count[wtones].sum(), count[stones].sum()) > .08 * len(bins):
        wm = wtones[tone] & wire_ok
        sm = stones[tone] & symbol_ok
    else:
        wi = int(np.argmax(count * np.maximum(pw-ps, 0)**2))
        si = int(np.argmax(count * ps))
        if (wi != si and pw[wi] >= .75 and ps[si] >= .5
                and min(count[wi], count[si]) > .05 * len(bins)):
            k = np.ones((3, 3), np.uint8)
            wc, sc = tone == wi, tone == si
            wa = cv2.dilate(wc.astype(np.uint8), k).astype(bool)
            sa = cv2.dilate(sc.astype(np.uint8), k).astype(bool)
            wm = (wc | (wa & ~sc & (tone > wi) & soft)) & wire_ok
            sm = (sc | (sa & ~wc & (tone > si) & soft)) & symbol_ok
    instance_maps = getattr(provider, "instances", None)
    crisp = None
    if instance_maps is not None:
        crisp = _quantized_roles(tone, sample, soft, wire, symbol, instance_maps[2], scale,
                                 achromatic=np.array_equal(np.asarray(image),np.asarray(projection)))
        if crisp is not None:
            wm, sm = crisp
    del runs, through, wire_ok, symbol_ok, seeds
    if not wm.any() or not sm.any():
        return None
    wires = layer_wire_paths(wm, scale, bounds, bridge_boxes=boxes,
                             junction_map=junction, crossing_map=crossing, calibration=cuts)
    if not wires["segments"]:
        return None
    radius = max(1, round(scale.stroke_w))
    peak = pins & (pin == cv2.dilate(pin, np.ones((2*radius+1,)*2, np.uint8))) & strong
    peaks = np.where(peak, pin, 0).astype(np.float16)
    del geom5, wire, symbol, pin, junction, crossing
    # Keep the learned split independent of any bodies from the rejected path.
    bodies = []
    framed = extract_framed_labels(strong, wires, bodies, scale, bounds, attach_points=[])
    texts = detect_text_boxes(image, front["gray"], soft, wires, bodies, framed, scale, bounds,
                              detections=front.get("_image_boxes"))
    return dict(front, chroma=dict(front["chroma"], wire_mask=wm, symbol_mask=sm),
                bodies=bodies, wires=wires, framed_labels=framed, text_boxes=texts, layer_mode=True,
                geom_route="fused" if front["chroma_multicolor"] else "mono", pin_peaks=peaks, crisp_roles=crisp is not None)


def canonical_canvas(image: Image.Image) -> Image.Image:
    """Normalize a dark substrate before any detection or recognition."""
    from PIL import ImageOps
    lightness = np.asarray(image.convert("L"))
    stride = max(1, min(lightness.shape) // 512)
    if np.median(lightness[::stride, ::stride]) >= 110:
        return image
    border = np.concatenate((lightness[0], lightness[-1], lightness[:, 0], lightness[:, -1]))
    if np.median(border) >= 110:
        return image
    return ImageOps.invert(image if image.mode in ("RGB", "L") else image.convert("L"))


def analyze_monochrome(image: Image.Image, neural_maps=None, *, geom_provider=None):
    from chroma_layers import canonical_bands
    canvas = canonical_bands(canonical_canvas(image))
    front = _analyze_canvas(canvas, neural_maps, geom_provider=geom_provider)
    if canvas is not image:
        front["_normalized_canvas"] = canvas
    return front


def _analyze_canvas(image: Image.Image, neural_maps: dict[str, np.ndarray] | None = None,
                       *, geom_provider=None) -> dict[str, Any]:
    """Run full color-agnostic single-channel geometric analysis on an image.

    Multi-color EDA pages (k>=2) take the Dispatch-4 hue-invariant W-S-T layer path: wire
    tracing, symbol entities and pin contacts are computed on a hue-invariant ink mask with
    purely geometric layer-role assignment, so the topology does not shift when wire/symbol
    hues change. Generic text detection + OCR stay on the original image. Monochrome pages
    (k==1) keep the luminance + neural-heatmap path.
    """
    from chroma_layers import hue_invariant_gray, segment_layers
    from text_detector import detect_text_boxes, raw_boxes

    if geom_provider is not None and hasattr(geom_provider, "instances"):
        geom_provider.instances = None
    gray, inverted = to_monochrome(image)
    scale = estimate_scale(gray, inverted=inverted)
    soft_ink, strong_ink = build_ink_masks(gray, scale)
    prob = neural_maps["prob"] if neural_maps is not None else None
    step = int(neural_maps["step"]) if neural_maps is not None else 4
    # Cheap hue-invariant chromatic pre-check so monochrome pages skip extra DBNet work,
    # while multicolor pages call segment_layers ONCE with hue-invariant text_boxes (never
    # running a redundant text-free pass that floods primary_S on text-heavy sheets).
    from chroma_layers import has_chromatic_ink
    pre_tb = raw_boxes(hue_invariant_gray(image)) if has_chromatic_ink(image) else None
    chroma = segment_layers(image, strong_ink, scale, text_boxes=pre_tb, prob=prob, step=step)
    layer_mode = bool(chroma["is_multicolor"])

    image_boxes = raw_boxes(image)
    # Reuse only detections of identical pixels within this page call.
    projection_boxes = pre_tb
    if pre_tb is None and geom_provider is not None:
        projected = hue_invariant_gray(image)
        if np.array_equal(np.asarray(image), np.asarray(projected)):
            projection_boxes = image_boxes
    detections = {"_image_boxes": image_boxes, "_projection_boxes": projection_boxes}

    if layer_mode:
        # W-S-T layer path: wire tracing / symbol entities / pin contacts on the chroma layers.
        # Text boxes for the geometric W-S-T split come from the min(R,G,B) projection
        # (bit-for-bit invariant under HSV hue rotation). Detection + OCR stay on the image.
        inner_bounds = detect_sheet_inner_bounds(strong_ink, scale)
        bodies = _merge_body_candidates(detect_closed_bodies(strong_ink, soft_ink, scale, inner_bounds))
        from layer_topology import layer_wire_paths
        evidence = {}
        maps = None
        if geom_provider is not None and "color" in geom_provider.routes:
            maps = geom_provider(image if getattr(geom_provider, "accepts_color", False) else hue_invariant_gray(image))
            if maps is not None:
                from semantic_contacts import reconcile
                reconcile(chroma, getattr(geom_provider, "instances", None))
                scale = with_pitch(scale, geom_provider)
                evidence = dict(junction_map=maps[3], crossing_map=maps[4],
                                calibration=geom_provider.thresholds)
        wires = layer_wire_paths(chroma["wire_mask"], scale, inner_bounds,
                                 bridge_boxes=pre_tb, **evidence)
        framed = extract_framed_labels(strong_ink, wires, bodies, scale, inner_bounds, attach_points=[])
        texts = detect_text_boxes(image, gray, soft_ink, wires, bodies, framed, scale, inner_bounds,
                                  detections=image_boxes)
        return {
            "gray": gray, "soft_ink": soft_ink, "strong_ink": strong_ink, "scale": scale,
            "inner_bounds": inner_bounds, "bodies": bodies, "wires": wires,
            "framed_labels": framed, "text_boxes": texts,
            "pin_proposals": [], "attachment_points": [],
            **detections, "_page_geometry": maps, "geom_provider": geom_provider,
            "neural": False, "chroma": chroma, "layer_mode": True, "chroma_multicolor": True,
        }

    inner_bounds = detect_sheet_inner_bounds(strong_ink, scale)
    bodies = detect_closed_bodies(strong_ink, soft_ink, scale, inner_bounds)
    bodies += detect_filled_bodies(gray, strong_ink, scale, inner_bounds)
    bodies = _merge_body_candidates(bodies)
    pin_proposals: list[dict[str, Any]] = []
    attach_points: list[dict[str, Any]] = []
    if neural_maps is not None:
        wires = hybrid_wire_paths(strong_ink, bodies, scale, inner_bounds, prob, step, wire_gate=None)
        pre_tb = image_boxes
        wires = unified_mono_wire_paths(wires, strong_ink, bodies, scale, inner_bounds, text_boxes=pre_tb)
        pin_proposals = neural_pin_proposals(prob, step, scale, inner_bounds, strong_ink)
        attach_points = attachment_peaks(prob, step, scale, inner_bounds)
        bodies = _validate_bodies_with_pins(bodies, pin_proposals, strong_ink, scale, wires.get("wire_mask"))
    else:
        wires = extract_wires_and_junctions(gray, strong_ink, bodies, scale, inner_bounds, neural_maps=neural_maps)
    framed = extract_framed_labels(strong_ink, wires, bodies, scale, inner_bounds, attach_points=attach_points)
    texts = detect_text_boxes(image, gray, soft_ink, wires, bodies, framed, scale, inner_bounds,
                                  detections=image_boxes)
    return {
        "gray": gray, "soft_ink": soft_ink, "strong_ink": strong_ink, "scale": scale,
        "inner_bounds": inner_bounds, "bodies": bodies, "wires": wires,
        "framed_labels": framed, "text_boxes": texts,
        "pin_proposals": pin_proposals, "attachment_points": attach_points,
        "neural": neural_maps is not None, "chroma": chroma,
        "layer_mode": False, "chroma_multicolor": False,
        **detections,
        **({"geom_provider": geom_provider} if geom_provider is not None else {}),
    }


def _merge_body_candidates(bodies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill-detected bodies win; drop cells contained in them and grouping frames
    that wrap real bodies. Among unfilled candidates keep maximal non-wrapping boxes."""
    def area(b: dict[str, Any]) -> int:
        x, y, u, v = b["box"]
        return max(1, (u - x) * (v - y))

    def inter(a: dict[str, Any], b: dict[str, Any]) -> int:
        ax, ay, au, av = a["box"]
        bx, by, bu, bv = b["box"]
        return max(0, min(au, bu) - max(ax, bx)) * max(0, min(av, bv) - max(ay, by))

    fills = sorted((b for b in bodies if b["method"] == "fill_box"), key=area, reverse=True)
    kept_f: list[dict[str, Any]] = []
    for b in fills:
        if not any(inter(b, k) >= 0.6 * area(b) for k in kept_f):
            kept_f.append(b)
    others = sorted((b for b in bodies if b["method"] != "fill_box"), key=area, reverse=True)
    kept_o: list[dict[str, Any]] = []
    for b in others:
        if any(inter(b, f) >= 0.6 * min(area(b), area(f)) for f in kept_f):
            continue
        if any(inter(b, k) >= 0.6 * area(b) for k in kept_o):
            continue
        kept_o.append(b)
    # Drop wrapping frames (contain a real fill body or >=2 other kept bodies)
    kept_o = [b for b in kept_o
              if not any(inter(b, f) >= 0.6 * area(f) for f in kept_f)
              and sum(1 for k in kept_o if k is not b and inter(b, k) >= 0.6 * area(k)) < 2]
    return kept_f + kept_o


def body_edge_side(
    px: float,
    py: float,
    box: list[int],
    scale: PageScale,
    strong_ink: np.ndarray,
) -> str | None:
    """Return the body side a contact belongs to, verifying a continuous pin stem
    (stub ink) between the contact and the border when it sits away from the edge."""
    x, y, u, v = box
    band = max(scale.px(14), 3.0 * scale.char_h)
    h_img, w_img = strong_ink.shape
    cands: list[tuple[float, str]] = []
    if y - band <= py <= v + band:
        if px <= x + 0.3 * scale.char_h:
            cands.append((abs(px - x), "left"))
        if px >= u - 0.3 * scale.char_h:
            cands.append((abs(px - u), "right"))
    if x - band <= px <= u + band:
        if py <= y + 0.3 * scale.char_h:
            cands.append((abs(py - y), "top"))
        if py >= v - 0.3 * scale.char_h:
            cands.append((abs(py - v), "bottom"))
    cands = [(d, s) for d, s in cands if d <= band]
    if not cands:
        return None
    dist, side = min(cands)
    if dist <= 0.5 * scale.char_h:
        return side
    n = max(4, int(dist))
    if side in ("left", "right"):
        ex = x if side == "left" else u
        xs = np.linspace(px, ex, n).astype(int)
        yi = int(round(py))
        if not (0 <= yi < h_img):
            return None
        cov = float(strong_ink[yi, np.clip(xs, 0, w_img - 1)].mean())
        if cov < 0.5:
            cov = float(strong_ink[max(0, yi - 1):yi + 2, np.clip(xs, 0, w_img - 1)].any(axis=0).mean())
    else:
        ey = y if side == "top" else v
        ys = np.linspace(py, ey, n).astype(int)
        xi = int(round(px))
        if not (0 <= xi < w_img):
            return None
        cov = float(strong_ink[np.clip(ys, 0, h_img - 1), xi].mean())
        if cov < 0.5:
            cov = float(strong_ink[np.clip(ys, 0, h_img - 1), max(0, xi - 1):xi + 2].any(axis=1).mean())
    return side if cov >= 0.5 else None


def _validate_bodies_with_pins(
    bodies: list[dict[str, Any]],
    pins: list[dict[str, Any]],
    strong_ink: np.ndarray,
    scale: PageScale,
    wire_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Suppress decorative/false rectangles: a real device body has pins on its edges.
    Fill-detected bodies need only one nearby pin (fill + perimeter is already strong).
    A non-fill box whose perimeter is mostly *wire* ink is a wire-grid cell, not a device."""
    h_img, w_img = strong_ink.shape
    kept: list[dict[str, Any]] = []
    for b in bodies:
        x, y, u, v = b["box"]
        edge_pins = 0
        for p in pins:
            if body_edge_side(p["x"], p["y"], b["box"], scale, strong_ink) is not None:
                edge_pins += 1
        interior = strong_ink[y + 2:max(y + 3, v - 2), x + 2:max(x + 3, u - 2)]
        density = float(interior.mean()) if interior.size else 0.0
        if b["method"] == "fill_box":
            ok = edge_pins >= 1
        else:
            ok = edge_pins >= 2 or (density <= 0.28 and edge_pins >= 1)
            if ok and wire_mask is not None:
                bd = max(scale.px(2), int(round(1.2 * scale.stroke_w)))
                ring = np.zeros((v - y, u - x), dtype=bool)
                ring[:bd, :] = True; ring[-bd:, :] = True
                ring[:, :bd] = True; ring[:, -bd:] = True
                per_ink = strong_ink[y:v, x:u] & ring
                n = int(per_ink.sum())
                if n >= scale.area(12):
                    wire_frac = float((per_ink & wire_mask[y:v, x:u]).sum()) / n
                    if wire_frac >= 0.6:
                        ok = False
        if ok:
            kept.append(b)
    return kept
