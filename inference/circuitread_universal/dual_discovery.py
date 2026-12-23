"""Universal Dual-Path Component & Terminal Discovery (Zero Symbol Library).

Discovers components and terminals without KiCad templates or RGB color rules:
  Path A: Closed-body multi-pin devices (ICs, connectors, relays, modules) via
          monochrome perimeter stem projection + OCR of printed pin numbers.
  Path B: Hanging-wire-tip discrete & anonymous components (2-pin passives,
          diodes, DNP crossed passives, hidden-ref solder jumpers, 3+ pin
          transistors/switches) + 1-tip power/ground symbols.
  Path C: Unified checkpoint OCR + global Hungarian association of Ref/Value.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import hypot
import re
import unicodedata
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from monochrome_front import PageScale, body_edge_side

REF_RE = re.compile(r"([A-Za-z]{1,6})([0-9]{1,5})([A-Za-z]?)")
SUPPLY_RE = re.compile(
    r"^(?:[+-]?(?:\d+(?:[.,]\d+)?V\d*|V(?:CC|DD|SS|EE|DC|AC|BAT|IN|OUT))[A-Za-z0-9_+-]*|[+-]?\d+(?:[.,]\d+)?V\d*[+-]?|[+-]?\d+V\d+|"
    r"(?:[ADP]?GND|GND[A-Z0-9_+-]*|V(?:CC|DD|SS|EE|BAT|BUS|PP|REF|IN|OUT|SYS|REG))[A-Za-z0-9_.+-]*)$",
    re.IGNORECASE,
)
PIN_NUM_RE = re.compile(r"^[A-Za-z0-9]{1,6}$")
# Printed pin numbers on 2-pin discretes are short: 1-2 digits (1,2,10) or a single
# letter (diode A/K, transistor E/B/C) or polarity +/-. Rejects neighbouring designators
# (C1, U10, R5) and value fragments (100, 473) that DBNet/OCR bleed into the stem crop.
DISCRETE_PIN_RE = re.compile(r"^(?:[0-9]{1,2}|[A-Za-z]|[+-])$")
# Canonical 2-pin discrete pin tokens: numeric 1/2, diode A/K, polarity +/-, and
# transistor/diode letter pins. Tokens outside this set on a 2-pin part are stray
# adjacent text (e.g. a nearby "R"/"Y"/"V" designator or "00") and are discarded.
DISCRETE_PIN_CANON = frozenset({"1", "2", "A", "K", "+", "-", "C", "E", "B", "G", "D", "S"})

# Universal net-name validator (cross-EDA, hue/color-blind). Accepts hierarchical '/NET',
# active-low '~{...}', subscript '_{...}', +/- power rails, signal names and bus labels;
# rejects passive component values, standalone designators and punctuation noise.
NET_BUS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\[\d+(?:\.\.|:)\d+\]$|^[A-Za-z][A-Za-z0-9_]*\d*\.\.\d+$")
PASSIVE_VALUE_RE = re.compile(
    r"^\d+(?:[.,]\d+)?\s*(?:k|M|m|u|n|p|R)?(?:Ohm|Ω|F|H|Hz|W|A|mA|uA|%|V)?$", re.IGNORECASE)
NET_DESIGNATOR_RE = re.compile(
    r"^(?:[RCLUDQJ]\d+|(?:SW|TP|FB|IC|LED|JP|CN|RN|VR|TR|TH|BT|SP|LS|MK|RL|F|Y|X|T|P|M|N|H|W|S|K)\d+)[A-Za-z]?$",
    re.IGNORECASE)


def net_name_ok(txt: str | None) -> bool:
    if not txt:
        return False
    s = txt.strip()
    if s.startswith("/"):
        s = s[1:]
    if s.startswith("~{") and s.endswith("}"):
        s = s[2:-1]
    if not s or re.fullmatch(r"[\W_]+", s):
        return False
    if NET_BUS_RE.fullmatch(s) or SUPPLY_RE.fullmatch(s):
        return True
    if NET_DESIGNATOR_RE.fullmatch(s) or PASSIVE_VALUE_RE.fullmatch(s):
        return False
    if len(s) < 2:
        return False
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+\-\[\]{}]*", s) is not None:
        return True
    # Clean multi-word net labels (2-3 single-space words, e.g. "Control A",
    # "Switched A", "Motor Out"); reject prose (>=4 words / sentence punctuation).
    if re.search(r"[.,;:!?]", s):
        return False
    words = s.split(" ")
    if 2 <= len(words) <= 3 and all(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+\-]*", w) for w in words
    ):
        return True
    return False


def _strip_frame_pipes(txt: str | None) -> str | None:
    """Remove stray vertical frame-wall OCR artifacts clinging to the edges of a
    framed net label (cross-EDA, hue-blind). Only strips pipes and space-separated
    stray brackets so genuine bus subscripts like ADDR[0] are never damaged."""
    if not txt:
        return txt
    s = txt.strip()
    s = re.sub(r"^\|+\s*", "", s)
    s = re.sub(r"\s*\|+$", "", s)
    s = re.sub(r"^[\[\]]\s+", "", s)
    s = re.sub(r"\s+[\[\]]$", "", s)
    m = re.fullmatch(r"[lI]\s+([A-Za-z][A-Za-z0-9_.+\-]*)", s)
    if m:
        s = m[1]
    return s or txt


# Canonical IEEE/IEC SI unit case for trailing electrical units (cross-EDA). The
# numeric magnitude is untouched; only the unit/prefix letters are case-normalized
# so '.85v'->'.85V', '100nf'->'100nF', '4.7uh'->'4.7uH', '16mhz'->'16MHz'.
_SI_PREFIX_CANON = {"p": "p", "n": "n", "u": "u", "µ": "u", "μ": "u",
                    "m": "m", "k": "k", "K": "k", "M": "M", "G": "G", "R": "R"}
_SI_UNIT_CANON = {"v": "V", "a": "A", "f": "F", "h": "H", "w": "W",
                  "hz": "Hz", "ohm": "Ohm", "ω": "Ω", "Ω": "Ω"}


def normalize_si_value(val: str | None) -> str | None:
    if not val:
        return val
    s = val.strip()
    m = re.fullmatch(r"([+-]?\d*\.?\d+)\s*([A-Za-zµμΩω]+)", s)
    if not m:
        return val
    num, unit = m[1], m[2]
    ul = unit.lower()
    if ul in _SI_UNIT_CANON:
        return num + _SI_UNIT_CANON[ul]
    if len(ul) >= 2 and ul[0] in _SI_PREFIX_CANON and ul[1:] in _SI_UNIT_CANON:
        prefix = _SI_PREFIX_CANON[ul[0]]
        unit_canon = _SI_UNIT_CANON[ul[1:]]
        # OCR lowercase 'm' before Hz means mega (millihertz never occurs in schematics).
        if unit_canon == "Hz" and ul[0] == "m":
            prefix = "M"
        return num + prefix + unit_canon
    return val


# Universal body pin-number validator: digits 1..256, BGA grid (A1..Z99), standard
# discrete/transistor/diode/power pin letters and polarity. Rejects component values with
# units (1k, 24V, 100nF, 0.1uF, 100mA) and neighbouring designators (C10, R5, U2, T1, P4).
BODY_PIN_LETTERS = {"+", "-", "IN", "OUT", "GND", "VCC", "NC", "EP", "PAD", "SH",
                    "G", "D", "S", "B", "C", "E", "A", "K"}


def body_pin_ok(txt: str | None) -> bool:
    if not txt:
        return False
    if re.fullmatch(r"[a-z]{1,3}[0-9]{1,4}",txt):
        return True
    if txt in BODY_PIN_LETTERS:
        return True
    if re.fullmatch(r"[0-9]{1,3}", txt):
        return txt == "0" or 1 <= int(txt) <= 256
    if re.fullmatch(r"[A-Z][0-9]{1,2}", txt):
        return not NET_DESIGNATOR_RE.fullmatch(txt)
    return False


def _infer_sequential_pins(stems: list[dict[str, Any]], core: list[int], scale) -> None:
    """Fit a unique integer progression to a uniformly spaced side before dedup."""
    sides = defaultdict(list)
    for stem in stems:
        side = stem.get("side")
        if side in ("left", "right", "top", "bottom"):
            axis = 1 if side in ("left", "right") else 0
            sides[side].append((stem["xy"][axis], stem))

    proposals = defaultdict(list)
    protected = set()
    for items in sides.values():
        n = len(items)
        if n < 4:
            continue
        items.sort(key=lambda item: item[0])
        gaps = np.diff([pos for pos, _ in items])
        pitch = np.median(gaps)
        if pitch <= 0 or np.any(np.abs(gaps - pitch) > .25 * pitch):
            continue
        votes = Counter()
        for i, (_, stem) in enumerate(items):
            text = stem.get("pin_text") or ""
            if re.fullmatch(r"[0-9]{1,4}", text):
                for step in (1, -1, 2, -2):
                    votes[int(text) - step * i, step] += 1
        best = votes.most_common(2)
        if not best or best[0][1] < max(3, n / 2):
            continue
        if len(best) > 1 and best[0][1] == best[1][1]:
            continue
        (start, step), _ = best[0]
        for i, (_, stem) in enumerate(items):
            value = start + i * step
            if value < 1:
                continue
            if stem.get("pin_text") == str(value):
                protected.add(value)
            else:
                proposals[value].append(stem)
    for value, candidates in proposals.items():
        if value not in protected and len(candidates) == 1:
            candidates[0].update(pin_text=str(value), pin_valid=True)


def box_center(box: list[int] | list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def box_distance(a: list[int], b: list[int]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return hypot(dx, dy)


def _los_blocked(pbox: list[int], rbox: list[int], boxes_arr: np.ndarray,
                 skip_idx: int, char_h: float) -> bool:
    """True when another component body intervenes on the body->text line of sight.

    Universal occlusion test: sample the center-to-center segment; a ref sitting
    across an intervening body is almost never the correct designator (greedy
    nearest-text assignment steals neighbors exactly this way).
    """
    pc = np.array(box_center(pbox))
    rc = np.array(box_center(rbox))
    if hypot(rc[0] - pc[0], rc[1] - pc[1]) < 1.5 * char_h:
        return False
    ts = np.linspace(0.12, 0.88, 9)[:, None]
    pts = pc[None, :] + ts * (rc - pc)[None, :]
    inside = ((pts[:, None, 0] >= boxes_arr[None, :, 0])
              & (pts[:, None, 0] <= boxes_arr[None, :, 2])
              & (pts[:, None, 1] >= boxes_arr[None, :, 1])
              & (pts[:, None, 1] <= boxes_arr[None, :, 3]))
    inside[:, skip_idx] = False
    return bool(inside.any())


def _seg_dist(px: float, py: float, seg: list[int]) -> float:
    x1, y1, x2, y2 = seg
    if y1 == y2:
        return abs(py - y1) if x1 <= px <= x2 else min(hypot(px - x1, py - y1), hypot(px - x2, py - y2))
    return abs(px - x1) if y1 <= py <= y2 else min(hypot(px - x1, py - y1), hypot(px - x2, py - y2))


def canonical_text(text: str | None) -> str | None:
    if not text:
        return None
    s = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    s = s.strip()
    return s or None


def crop_box(image: Image.Image, box: list[int], rotated: bool, pad_ratio_x: float = 0.25, pad_ratio_y: float = 0.20,
             rotate_cw: bool = False) -> Image.Image:
    x0, y0, x1, y1 = box
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    short = min(w, h)
    long = max(w, h)
    # Pad generously ALONG the reading direction so leading/trailing glyphs (C114, 0.85V,
    # 100mA) are never clipped by a tight DBNet box; the long-axis pad uses the long side.
    px = max(3, int(round(short * pad_ratio_x)), int(round(0.18 * long)) if not rotated else 0)
    py = max(3, int(round(short * pad_ratio_y)), int(round(0.18 * long)) if rotated else 0)
    crop = image.crop((max(0, x0 - px), max(0, y0 - py), min(image.width, x1 + px), min(image.height, y1 + py)))
    if rotated:
        crop = crop.transpose(Image.Transpose.ROTATE_90 if rotate_cw else Image.Transpose.ROTATE_270)
    return crop


def _framed_overbar_real(frame: list[int], box: list[int], rotated: bool,
                         ink: np.ndarray, scale) -> bool:
    """True if a genuine active-low overbar sits INSIDE the frame above the text.

    The frame's own top border is not an overbar. OCR sometimes hallucinates a '~{'
    wrapper from that border; a real active-low label has a separate ink bar between
    the frame border and the glyph tops. Measured in the reading frame.
    """
    x, y, u, v = box
    left, top, right, bottom = frame
    if rotated:
        # The original left edge becomes the top in a clockwise crop.
        band = ink[max(0, y):v, max(0, left):right].T
        offset = x - left
    else:
        band = ink[max(0, top):bottom, max(0, x):u]
        offset = y - top
    if band.shape[1] < 1.2 * scale.char_h or offset < 1:
        return False
    # The OCR box can include the bar itself. Require two independent
    # horizontal runs separated by a blank scan line inside the frame.
    profile = band[:offset + round(.2 * scale.char_h)].mean(1)
    bars = np.flatnonzero(profile > .84)
    if len(bars) < 2 or bars[-1] < .15 * scale.char_h:
        return False
    return bool(np.min(profile[bars[0]:bars[-1]]) < .15)


def _recover_overbars(entries, ink, scale):
    supported = set()
    for item in entries:
        text = item.get("text") or ""
        if not item.get("valid_json") or item["group"] is None:
            continue
        if text.startswith("~{") and text.endswith("}"):
            text = text[2:-1]
        if any(c.isalpha() for c in text) and _framed_overbar_real(
                item["frame"], item["box"], item.get("rotated", False), ink, scale):
            supported.add((item["group"], text))
    for item in entries:
        text = item.get("text")
        if (item["group"], text) in supported:
            item["text"] = f"~{{{text}}}"



def _detect_body_stems(
    gray: np.ndarray,
    strong_ink: np.ndarray,
    body_box: list[int],
    wires: dict[str, Any],
    scale: PageScale,
) -> list[dict[str, Any]]:
    """Project external pin stems outward from all 4 sides of a closed rectangular body."""
    h_img, w_img = gray.shape
    stems: list[dict[str, Any]] = []
    max_span = max(scale.px(80), int(round(8.5 * scale.char_h)))
    tip_tol = max(scale.px(10), int(round(0.85 * scale.char_h)))
    max_stem_thick = max(scale.px(7), int(round(2.8 * scale.stroke_w)))

    for side in ("left", "right", "top", "bottom"):
        x, y, u, v = body_box
        vertical = side in ("top", "bottom")
        g_view = gray.T if vertical else gray
        ink_view = strong_ink.T if vertical else strong_ink
        if vertical:
            x, y, u, v = y, x, v, u
        sign = -1 if side in ("left", "top") else 1
        start = x if sign < 0 else u - 1
        span = min(max_span, start + 1 if sign < 0 else g_view.shape[1] - start)
        if span < scale.px(16):
            continue

        cols = start + sign * np.arange(span)
        outer_ink = ink_view[y:v, cols]
        outer_gray = g_view[y:v, cols]

        # A stem exits the body immediately outside the border
        probe_lo = max(scale.px(2), int(round(1.2 * scale.stroke_w)))
        probe_hi = min(span, max(probe_lo + scale.px(8), int(round(0.75 * scale.char_h))))
        rows = np.flatnonzero(outer_ink[:, probe_lo:probe_hi].mean(axis=1) > 0.72)
        if not rows.size:
            continue

        for line in np.split(rows, np.flatnonzero(np.diff(rows) > scale.px(2)) + 1):
            if len(line) > max_stem_thick:
                continue
            row = y + int(round(float(line.mean())))
            profile = outer_gray[line].min(axis=0).astype(float)
            base_g = float(np.median(profile[probe_lo:probe_hi]))
            # Detect intensity transition (pin-to-wire color/shade shift) or ink break
            changed = (np.abs(profile - base_g) >= 16.0) | (scale.bg_level - profile < 30.0)
            trans = np.flatnonzero(changed[probe_hi - 2 : -1] & changed[probe_hi - 1 :])
            est_len = int(trans[0]) + probe_hi - 2 if trans.size else None

            # Cross-check against nearby hanging wire tips along this stem ray
            ray_x0, ray_y0 = (row, start) if vertical else (start, row)
            matched_tip = None
            best_proj = 1e9
            for tip in wires["hanging_tips"]:
                tx, ty = tip["x"], tip["y"]
                along = (ty - start) * sign if vertical else (tx - start) * sign
                across = abs(tx - row) if vertical else abs(ty - row)
                if across <= max(scale.px(6), int(round(2.2 * scale.stroke_w))) and probe_lo <= along <= max_span:
                    if along < best_proj:
                        best_proj = along
                        matched_tip = tip

            if matched_tip is not None:
                contact_xy = [matched_tip["x"], matched_tip["y"]]
                pin_len = int(round(best_proj))
            else:
                pin_len = est_len if est_len is not None else int(round(2.4 * scale.char_h))
                cx = start + sign * pin_len
                contact_xy = [int(row), int(cx)] if vertical else [int(cx), int(row)]

            # Extract printed pin number crop immediately above horizontal stem (or left of vertical stem)
            crop_width = max(scale.px(12), min(pin_len, int(round(5.5 * scale.char_h))))
            c_lo = min(start + sign * 4, start + sign * (crop_width - 2))
            c_hi = max(start + sign * 4, start + sign * (crop_width - 2))
            c_lo = max(0, int(c_lo))
            c_hi = min(g_view.shape[1], int(c_hi))
            upper = max(0, row - int(round(1.5 * scale.char_h)))
            lower = max(upper + 1, row - max(scale.px(2), int(round(0.6 * scale.stroke_w))))
            pin_box = None
            if c_hi > c_lo + 3 and lower > upper + 4:
                sub = ink_view[upper:lower, c_lo:c_hi].copy()
                # Remove vertical/horizontal stems inside strip
                sub[:, sub.mean(axis=0) > 0.85] = False
                sub[sub.mean(axis=1) > 0.88, :] = False
                wbox = _word_box_near(sub, 0, start + sign * pin_len / 2.0 - c_lo, scale)
                if wbox is not None:
                    bx0, by0 = c_lo + wbox[0], upper + wbox[1]
                    bx1, by1 = c_lo + wbox[2], upper + wbox[3]
                    pin_box = [by0, bx0, by1, bx1] if vertical else [bx0, by0, bx1, by1]

            stems.append({
                "side": side,
                "xy": contact_xy,
                "stem_len": pin_len,
                "pin_box": pin_box,
                "rotated": vertical,
                "wire_group": matched_tip["group"] if matched_tip else None,
            })
    return stems


def _is_crossed_dnp(soft_ink: np.ndarray, box: list[int], scale: PageScale) -> bool:
    """Detect an X-cross (DNP / Do Not Populate) drawn over a component purely in grayscale."""
    x0, y0, x1, y1 = box
    h_img, w_img = soft_ink.shape
    pad = max(scale.px(4), int(round(0.35 * scale.char_h)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w_img, x1 + pad), min(h_img, y1 + pad)
    crop = soft_ink[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape
    if ch < scale.px(12) or cw < scale.px(12):
        return False
    steps = np.linspace(0.12, 0.88, 24)
    ys = np.rint(steps * (ch - 1)).astype(int)
    xs1 = np.rint(steps * (cw - 1)).astype(int)
    xs2 = np.rint((1.0 - steps) * (cw - 1)).astype(int)
    dil = cv2.dilate(crop.astype(np.uint8), np.ones((3, 3), np.uint8))
    d1 = float(dil[ys, xs1].mean())
    d2 = float(dil[ys, xs2].mean())
    return min(d1, d2) >= 0.72


def _discover_discrete_and_supply_from_tips(
    front: dict[str, Any],
    claimed_tip_xy: set[tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Path B: Discover 2-pin, 3+ pin discrete/anonymous components and 1-pin power symbols from unclaimed wire tips."""
    scale: PageScale = front["scale"]
    soft_ink: np.ndarray = front["soft_ink"]
    strong_ink: np.ndarray = front["strong_ink"]
    wire_mask: np.ndarray = front["wires"]["wire_mask"]
    h_img, w_img = soft_ink.shape

    # Collect unclaimed hanging tips (exclude those already claimed by closed bodies or framed labels)
    framed_xy = {(fl["tip_xy"][0], fl["tip_xy"][1]) for fl in front["framed_labels"]}
    tips = []
    for idx, t in enumerate(front["wires"]["hanging_tips"]):
        key = (t["x"], t["y"])
        if any(hypot(key[0] - cx, key[1] - cy) <= max(scale.px(8), 0.45 * scale.char_h) for cx, cy in claimed_tip_xy | framed_xy):
            continue
        tips.append(dict(t, tip_idx=idx))

    # Non-wire symbol ink mask
    sym_ink = strong_ink & (~cv2.dilate(wire_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    for b in front["bodies"]:
        x, y, u, v = b["box"]
        sym_ink[y:v, x:u] = False

    min_gap = max(scale.px(14), int(round(0.85 * scale.char_h)))
    max_gap = max(scale.px(110), int(round(10.5 * scale.char_h)))
    align_tol = max(scale.px(6), int(round(0.45 * scale.char_h)))

    # 1. Pair collinear opposing tips across an ink-bearing component gap (2-pin components, jumpers, DNP passives)
    pair_cands = []
    for i in range(len(tips)):
        ti = tips[i]
        for j in range(i + 1, len(tips)):
            tj = tips[j]
            # Must face toward each other (opposite outward directions)
            if ti["dir"][0] != -tj["dir"][0] or ti["dir"][1] != -tj["dir"][1]:
                continue
            dx = tj["x"] - ti["x"]
            dy = tj["y"] - ti["y"]
            # Check along outward direction of ti
            along = dx * ti["dir"][0] + dy * ti["dir"][1]
            across = abs(dx * ti["dir"][1] - dy * ti["dir"][0])
            if not (min_gap <= along <= max_gap and across <= align_tol):
                continue
            # Check symbol ink exists in the gap corridor between ti and tj
            pad_side = max(scale.px(10), int(round(1.1 * scale.char_h)))
            x0, x1 = min(ti["x"], tj["x"]), max(ti["x"], tj["x"])
            y0, y1 = min(ti["y"], tj["y"]), max(ti["y"], tj["y"])
            if ti["dir"][0] != 0:  # horizontal component
                box = [x0 + 2, max(0, y0 - pad_side), x1 - 2, min(h_img, y1 + pad_side)]
            else:  # vertical component
                box = [max(0, x0 - pad_side), y0 + 2, min(w_img, x1 + pad_side), y1 - 2]
            if box[2] <= box[0] + 2 or box[3] <= box[1] + 2:
                continue
            roi = sym_ink[box[1] : box[3], box[0] : box[2]]
            ink_px = int(roi.sum())
            if ink_px < max(scale.area(12), int(round(scale.stroke_w * 5))):
                continue
            # Ensure gap is not crossed by an unrelated straight wire perpendicular in the middle with no symbol
            yy, xx = np.where(roi)
            tight_box = [box[0] + int(xx.min()), box[1] + int(yy.min()), box[0] + int(xx.max()) + 1, box[1] + int(yy.max()) + 1]
            # Require ink actually bridges closer to the centerline
            center_dist = abs((tight_box[1] + tight_box[3]) / 2.0 - (y0 + y1) / 2.0) if ti["dir"][0] != 0 else abs((tight_box[0] + tight_box[2]) / 2.0 - (x0 + x1) / 2.0)
            if center_dist > 0.9 * scale.char_h:
                continue
            pair_cands.append((along + 3.0 * across, i, j, tight_box))

    pair_cands.sort(key=lambda t: t[0])
    used_tips: set[int] = set()
    discrete_parts: list[dict[str, Any]] = []

    for _, i, j, tbox in pair_cands:
        if i in used_tips or j in used_tips:
            continue
        ti, tj = tips[i], tips[j]
        # Check if a 3rd hanging tip also touches this same symbol ink region (e.g. 3-pin transistor/jumper/switch)
        extra_tips = []
        expand = max(scale.px(12), int(round(0.9 * scale.char_h)))
        for k, tk in enumerate(tips):
            if k in used_tips or k in (i, j):
                continue
            if (tbox[0] - expand <= tk["x"] <= tbox[2] + expand) and (tbox[1] - expand <= tk["y"] <= tbox[3] + expand):
                extra_tips.append(k)

        used_tips.add(i)
        used_tips.add(j)
        members = [ti, tj]
        for k in extra_tips:
            used_tips.add(k)
            members.append(tips[k])

        is_dnp = _is_crossed_dnp(soft_ink, tbox, scale)
        if len(members) == 2:
            # Deterministic physical endpoint naming (top/bottom or left/right)
            if abs(ti["x"] - tj["x"]) <= abs(ti["y"] - tj["y"]):
                first, second = sorted(members, key=lambda p: p["y"])
                terms = [
                    {"pin": "top", "role": "physical_end", "xy": [first["x"], first["y"]], "group": first["group"], "evidence": "gap_tip"},
                    {"pin": "bottom", "role": "physical_end", "xy": [second["x"], second["y"]], "group": second["group"], "evidence": "gap_tip"},
                ]
            else:
                first, second = sorted(members, key=lambda p: p["x"])
                terms = [
                    {"pin": "left", "role": "physical_end", "xy": [first["x"], first["y"]], "group": first["group"], "evidence": "gap_tip"},
                    {"pin": "right", "role": "physical_end", "xy": [second["x"], second["y"]], "group": second["group"], "evidence": "gap_tip"},
                ]
            cat = "discrete_2pin"
        else:
            # Order 3+ tips deterministically clockwise around center
            cx, cy = box_center(tbox)
            ordered = sorted(members, key=lambda p: (round(p["y"] / max(scale.px(4), scale.char_h)), p["x"]))
            terms = [
                {"pin": str(idx + 1), "role": "inferred_order", "xy": [m["x"], m["y"]], "group": m["group"], "evidence": "cluster_tip"}
                for idx, m in enumerate(ordered)
            ]
            cat = f"discrete_{len(members)}pin"

        discrete_parts.append({
            "box": tbox,
            "center": list(box_center(tbox)),
            "category": cat,
            "dnp": is_dnp,
            "terminals": terms,
        })

    # 2. Remaining unclaimed tips -> check for 1-pin power/ground symbols (compact symbol ink immediately beyond tip)
    supply_tips: list[dict[str, Any]] = []
    for k, tk in enumerate(tips):
        if k in used_tips:
            continue
        dx, dy = tk["dir"]
        reach = max(scale.px(18), int(round(1.9 * scale.char_h)))
        half_w = max(scale.px(12), int(round(1.2 * scale.char_h)))
        x0 = min(tk["x"], tk["x"] + dx * reach) - (half_w if dx == 0 else 2)
        x1 = max(tk["x"], tk["x"] + dx * reach) + (half_w if dx == 0 else 2)
        y0 = min(tk["y"], tk["y"] + dy * reach) - (half_w if dy == 0 else 2)
        y1 = max(tk["y"], tk["y"] + dy * reach) + (half_w if dy == 0 else 2)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w_img, x1), min(h_img, y1)
        roi = sym_ink[y0:y1, x0:x1]
        if int(roi.sum()) >= max(6, int(round(scale.stroke_w * 3))):
            yy, xx = np.where(roi)
            sbox = [x0 + int(xx.min()), y0 + int(yy.min()), x0 + int(xx.max()) + 1, y0 + int(yy.max()) + 1]
            supply_tips.append({
                "x": tk["x"],
                "y": tk["y"],
                "dir": tk["dir"],
                "group": tk["group"],
                "symbol_box": sbox,
            })

    return discrete_parts, supply_tips


def _attach_group(xy: list[float] | tuple[float, float], wires: dict[str, Any], tol: float) -> int | None:
    if "path_tree" in wires:
        d, idx = wires["path_tree"].query([xy[0], xy[1]])
        return int(wires["path_groups"][idx]) if d <= tol else None
    best_g, best_d = None, tol
    for seg, grp in zip(wires["segments"], wires["groups"], strict=True):
        x1, y1, x2, y2 = seg
        if y1 == y2:
            d = abs(xy[1] - y1) if x1 <= xy[0] <= x2 else min(hypot(xy[0] - x1, xy[1] - y1), hypot(xy[0] - x2, xy[1] - y2))
        else:
            d = abs(xy[0] - x1) if y1 <= xy[1] <= y2 else min(hypot(xy[0] - x1, xy[1] - y1), hypot(xy[0] - x2, xy[1] - y2))
        if d <= best_d:
            best_d, best_g = d, grp
    return best_g


def _word_box_near(mask: np.ndarray, axis: int, target: float, scale: PageScale) -> list[int] | None:
    """Split a cleaned glyph strip into words and keep the one nearest the target
    coordinate along the strip axis (axis 0 = words run along x, 1 = along y)."""
    _, lbl, cstats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    chars: list[tuple[int, int, int, int]] = []
    for x, y, cw, chh, area in cstats[1:].tolist():
        if 0.25 * scale.char_h <= chh <= 1.45 * scale.char_h and cw <= 3.0 * scale.char_h and area >= scale.area(4):
            chars.append((x, y, x + cw, y + chh))
    if not chars:
        return None
    gap = max(scale.px(3), int(round(0.55 * scale.char_h)))
    if axis == 0:
        chars.sort(key=lambda c: c[0])
        words: list[list[tuple[int, int, int, int]]] = [[chars[0]]]
        for c in chars[1:]:
            if c[0] - words[-1][-1][2] > gap:
                words.append([c])
            else:
                words[-1].append(c)
        best = min(words, key=lambda w: abs((w[0][0] + w[-1][2]) / 2.0 - target))
        return [best[0][0], min(c[1] for c in best), best[-1][2], max(c[3] for c in best)]
    chars.sort(key=lambda c: c[1])
    words = [[chars[0]]]
    for c in chars[1:]:
        if c[1] - words[-1][-1][3] > gap:
            words.append([c])
        else:
            words[-1].append(c)
    best = min(words, key=lambda w: abs((w[0][1] + w[-1][3]) / 2.0 - target))
    return [min(c[0] for c in best), best[0][1], max(c[2] for c in best), best[-1][3]]


def _pin_number_box(
    strong_ink: np.ndarray,
    body_box: list[int],
    side: str,
    px: float,
    py: float,
    scale: PageScale,
) -> list[int] | None:
    """Locate the printed pin-number word nearest a body-edge pin (pure grayscale)."""
    h_img, w_img = strong_ink.shape
    x, y, u, v = body_box
    ch = scale.char_h
    if side in ("left", "right"):
        ex = x if side == "left" else u
        sign = -1 if side == "left" else 1
        cx0 = int(min(ex, ex + sign * 4.2 * ch))
        cx1 = int(max(ex, ex + sign * 4.2 * ch))
        cy0, cy1 = int(py - 1.7 * ch), int(py - 0.35 * ch)
        axis, target = 0, (ex + px) / 2.0
    else:
        ey = y if side == "top" else v
        sign = -1 if side == "top" else 1
        cy0 = int(min(ey, ey + sign * 4.2 * ch))
        cy1 = int(max(ey, ey + sign * 4.2 * ch))
        cx0, cx1 = int(px - 1.7 * ch), int(px - 0.35 * ch)
        axis, target = 1, (ey + py) / 2.0
    cx0, cy0 = max(0, cx0), max(0, cy0)
    cx1, cy1 = min(w_img, cx1), min(h_img, cy1)
    if cx1 <= cx0 + 3 or cy1 <= cy0 + 3:
        return None
    sub = strong_ink[cy0:cy1, cx0:cx1].copy()
    sub[:, sub.mean(axis=0) > 0.85] = False
    sub[sub.mean(axis=1) > 0.88, :] = False
    box = _word_box_near(sub, axis, target - (cx0 if axis == 0 else cy0), scale)
    if box is None:
        return None
    return [box[0] + cx0, box[1] + cy0, box[2] + cx0, box[3] + cy0]


def _discover_from_neural_pins(
    front: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Neural mode: associate pin proposals to body edges, pair leftover pins into
    discrete parts, and find 1-pin power symbols. No unrelated tip clustering."""
    scale: PageScale = front["scale"]
    strong_ink: np.ndarray = front["strong_ink"]
    soft_ink: np.ndarray = front["soft_ink"]
    gray: np.ndarray = front["gray"]
    wires = front["wires"]
    wire_mask = wires["wire_mask"]
    h_img, w_img = strong_ink.shape
    attach_tol = max(scale.px(10), 0.8 * scale.char_h)
    ch = scale.char_h
    snap_r = max(2.0 * scale.stroke_w, 0.6 * ch)

    def _attach_snap(xy: tuple[float, float]) -> tuple[int | None, list[float]]:
        """Wire-group attachment with FIX-mono centerline snap: a terminal just outside
        the attach tolerance joins the nearest unified-skeleton point within a
        dimensionless radius instead of staying an isolated #open endpoint."""
        g = _attach_group(xy, wires, attach_tol)
        if g is not None:
            return g, [float(xy[0]), float(xy[1])]
        if "path_tree" in wires:
            d, idx = wires["path_tree"].query([xy[0], xy[1]])
            if d <= snap_r:
                pt = wires["path_points"][idx]
                return int(wires["path_groups"][idx]), [float(pt[0]), float(pt[1])]
        return None, [float(xy[0]), float(xy[1])]

    def near_body_edge(px: float, py: float) -> bool:
        for b in front["bodies"]:
            if body_edge_side(px, py, b["box"], scale, strong_ink) is not None:
                return True
        return False

    # A real contact must connect to a wire path or sit on a device body edge.
    # Wire junctions/crossings are topology nodes, not component pins: drop proposals
    # that coincide with one unless they sit on a device body edge.
    nodes = list(wires.get("junctions", [])) + list(wires.get("crossings", []))
    node_r = max(scale.px(6), 0.6 * ch)

    def is_wire_node(px: float, py: float) -> bool:
        return any(hypot(px - nx, py - ny) <= node_r for nx, ny in nodes)

    pins = []
    for p in front["pin_proposals"]:
        on_body = near_body_edge(p["x"], p["y"])
        attached = _attach_group((p["x"], p["y"]), wires, attach_tol) is not None
        if not (attached or on_body):
            continue
        if not on_body and is_wire_node(p["x"], p["y"]):
            continue
        pins.append(p)

    # Assign each contact to its single nearest body edge (a contact between two close
    # bodies must not become a terminal of both).
    pin_best: dict[int, tuple[int, str, float]] = {}
    for pi, p in enumerate(pins):
        px, py = p["x"], p["y"]
        best = None
        for bi, b in enumerate(front["bodies"]):
            side = body_edge_side(px, py, b["box"], scale, strong_ink)
            if side is None:
                continue
            x, y, u, v = b["box"]
            dist = abs(px - x) if side == "left" else abs(px - u) if side == "right" else abs(py - y) if side == "top" else abs(py - v)
            if best is None or dist < best[2]:
                best = (bi, side, dist)
        if best is not None:
            pin_best[pi] = best

    body_stems: dict[int, list[dict[str, Any]]] = {}
    for pi, (bi, side, dist) in pin_best.items():
        p = pins[pi]
        px, py = p["x"], p["y"]
        b = front["bodies"][bi]
        pin_box = _pin_number_box(strong_ink, b["box"], side, px, py, scale)
        grp, snapped = _attach_snap((px, py))
        body_stems.setdefault(bi, []).append({
            "side": side,
            "xy": snapped,
            "stem_len": int(round(dist)),
            "pin_box": pin_box,
            "rotated": side in ("top", "bottom"),
            "wire_group": grp,
            "pin_idx": pi,
        })
    body_records: list[dict[str, Any]] = []
    for bi, b in enumerate(front["bodies"]):
        stems = body_stems.get(bi, [])
        if len(stems) >= 2:
            body_records.append({"box": b["box"], "center": list(box_center(b["box"])), "stems": stems})

    # Complete dense pin ladders the heatmap may miss via grayscale stem projection.
    # Only accept a projected stem that actually reaches a wire: empty-side projections
    # on decorative boxes are phantom contacts.
    morph_tol = max(scale.px(14), 1.2 * ch)
    for rec in body_records:
        morph = _detect_body_stems(gray, strong_ink, rec["box"], wires, scale)
        for s in morph:
            if _attach_group((s["xy"][0], s["xy"][1]), wires, morph_tol) is None:
                continue
            if all(hypot(s["xy"][0] - t["xy"][0], s["xy"][1] - t["xy"][1]) > 0.6 * ch for t in rec["stems"]):
                s["pin_idx"] = -1
                rec["stems"].append(s)

    claimed: set[int] = set()
    for rec in body_records:
        for s in rec["stems"]:
            if s.get("pin_idx", -1) >= 0:
                claimed.add(s["pin_idx"])
            for pi, p in enumerate(pins):
                if hypot(p["x"] - s["xy"][0], p["y"] - s["xy"][1]) <= 0.6 * ch:
                    claimed.add(pi)
    kept_bodies = [b for b in front["bodies"] if any(r["box"] == b["box"] for r in body_records)]

    # Non-wire symbol ink (also exclude text and framed labels so words cannot bridge parts)
    sym_ink = strong_ink & (~cv2.dilate(wire_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    for b in kept_bodies:
        x, y, u, v = b["box"]
        sym_ink[max(0, y - 2):min(h_img, v + 3), max(0, x - 2):min(w_img, u + 3)] = False
    for tb in front["text_boxes"]:
        x, y, u, v = tb["box"]
        sym_ink[max(0, y - 2):min(h_img, v + 3), max(0, x - 2):min(w_img, u + 3)] = False
    for fl in front["framed_labels"]:
        x, y, u, v = fl["frame"]
        sym_ink[max(0, y - 2):min(h_img, v + 3), max(0, x - 2):min(w_img, u + 3)] = False

    free = [pi for pi in range(len(pins)) if pi not in claimed]
    min_gap = max(scale.px(14), 0.85 * ch)
    max_gap = max(scale.px(110), 10.5 * ch)
    align_tol = max(scale.px(6), 0.45 * ch)

    pair_cands = []
    for a in range(len(free)):
        for bidx in range(a + 1, len(free)):
            pi, pj = free[a], free[bidx]
            pa, pb = pins[pi], pins[pj]
            # prob[0]/prob[1] dual verification: a discrete's terminals must be learned
            # pin/endpoint peaks, not rescued hanging-tip guesses (label ends).
            if pa.get("kind") == "tip" or pb.get("kind") == "tip":
                continue
            dx, dy = pb["x"] - pa["x"], pb["y"] - pa["y"]
            if abs(dx) <= align_tol and min_gap <= abs(dy) <= max_gap:
                axis = "v"
            elif abs(dy) <= align_tol and min_gap <= abs(dx) <= max_gap:
                axis = "h"
            else:
                continue
            # Both pins must sit on a wire path (real terminals, not stray heatmap noise)
            if _attach_snap((pa["x"], pa["y"]))[0] is None:
                continue
            if _attach_snap((pb["x"], pb["y"]))[0] is None:
                continue
            pad_side = max(scale.px(10), 1.1 * ch)
            if axis == "h":
                x0, x1 = min(pa["x"], pb["x"]) + 2, max(pa["x"], pb["x"]) - 2
                y0, y1 = pa["y"] - pad_side, pa["y"] + pad_side
            else:
                x0, x1 = pa["x"] - pad_side, pa["x"] + pad_side
                y0, y1 = min(pa["y"], pb["y"]) + 2, max(pa["y"], pb["y"]) - 2
            bx0, by0 = max(0, int(x0)), max(0, int(y0))
            bx1, by1 = min(w_img, int(x1)), min(h_img, int(y1))
            if bx1 <= bx0 + 2 or by1 <= by0 + 2:
                continue
            roi = sym_ink[by0:by1, bx0:bx1]
            if int(roi.sum()) < max(12, int(round(scale.stroke_w * 5))):
                continue
            yy, xx = np.where(roi)
            tbox = [bx0 + int(xx.min()), by0 + int(yy.min()), bx0 + int(xx.max()) + 1, by0 + int(yy.max()) + 1]
            gap = hypot(dx, dy)
            if axis == "h":
                span, center_off = tbox[2] - tbox[0], abs((tbox[1] + tbox[3]) / 2 - pa["y"])
            else:
                span, center_off = tbox[3] - tbox[1], abs((tbox[0] + tbox[2]) / 2 - pa["x"])
            if span < 0.35 * gap or center_off > 0.9 * ch:
                continue
            pair_cands.append((gap, pi, pj, tbox, axis))

    pair_cands.sort(key=lambda t: t[0])
    used: set[int] = set()
    discrete_parts: list[dict[str, Any]] = []
    for _, pi, pj, tbox, axis in pair_cands:
        if pi in used or pj in used:
            continue
        pa, pb = pins[pi], pins[pj]
        used.add(pi)
        used.add(pj)
        members = [pa, pb]
        # Optional 3rd pin only if it lies inside the tight symbol box and is wire-attached
        expand = max(scale.px(8), 0.6 * ch)
        for pk in free:
            if pk in used or pk in (pi, pj):
                continue
            pc = pins[pk]
            if pc.get("kind") == "tip":
                continue
            if (tbox[0] - expand <= pc["x"] <= tbox[2] + expand and tbox[1] - expand <= pc["y"] <= tbox[3] + expand
                    and _attach_snap((pc["x"], pc["y"]))[0] is not None):
                members.append(pc)
                used.add(pk)
                break
        is_dnp = _is_crossed_dnp(soft_ink, tbox, scale)
        if len(members) == 2:
            if axis == "v":
                first, second = sorted(members, key=lambda p: p["y"])
                names = ("top", "bottom")
            else:
                first, second = sorted(members, key=lambda p: p["x"])
                names = ("left", "right")
            terms = []
            for k, m in enumerate((first, second)):
                g, xy = _attach_snap((m["x"], m["y"]))
                terms.append({"pin": names[k], "role": "physical_end", "xy": xy,
                              "group": g, "evidence": "gap_tip"})
            cat = "discrete_2pin"
        else:
            ordered = sorted(members, key=lambda p: (round(p["y"] / max(scale.px(4), ch)), p["x"]))
            terms = []
            for k, m in enumerate(ordered):
                g, xy = _attach_snap((m["x"], m["y"]))
                terms.append({"pin": str(k + 1), "role": "inferred_order", "xy": xy,
                              "group": g, "evidence": "cluster_tip"})
            cat = f"discrete_{len(members)}pin"
        discrete_parts.append({"box": tbox, "center": list(box_center(tbox)), "category": cat, "dnp": is_dnp, "terminals": terms})

    # Remaining single pins -> power/ground symbols
    supply_tips: list[dict[str, Any]] = []
    for pi in free:
        if pi in used:
            continue
        p = pins[pi]
        if p.get("kind") == "tip":
            continue
        grp = _attach_snap((p["x"], p["y"]))[0]
        if grp is None:
            continue
        reach = max(scale.px(18), 1.9 * ch)
        half_w = max(scale.px(12), 1.2 * ch)
        best = None
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x0 = int(min(p["x"], p["x"] + dx * reach) - (half_w if dx == 0 else 2))
            x1 = int(max(p["x"], p["x"] + dx * reach) + (half_w if dx == 0 else 2))
            y0 = int(min(p["y"], p["y"] + dy * reach) - (half_w if dy == 0 else 2))
            y1 = int(max(p["y"], p["y"] + dy * reach) + (half_w if dy == 0 else 2))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w_img, x1), min(h_img, y1)
            roi = sym_ink[y0:y1, x0:x1]
            s = int(roi.sum())
            if s >= max(scale.area(6), int(round(scale.stroke_w * 3))) and (best is None or s > best[0]):
                yy, xx = np.where(roi)
                sbox = [x0 + int(xx.min()), y0 + int(yy.min()), x0 + int(xx.max()) + 1, y0 + int(yy.max()) + 1]
                best = (s, [dx, dy], sbox)
        if best is not None:
            sb = best[2]
            if max(sb[2] - sb[0], sb[3] - sb[1]) > 3.2 * ch:
                continue
            if not any(hypot(p["x"] - t["x"], p["y"] - t["y"]) <= 1.6 * ch for t in wires["hanging_tips"]):
                continue
            tip = {"x": p["x"], "y": p["y"], "dir": best[1], "group": grp, "symbol_box": sb}
            # Ornament-only ground symbols carry no printed text; recognize them purely
            # from strict symmetric graduated-bar / downward-triangle geometry so their
            # wire groups merge across regions just like labeled GND nets.
            try:
                from layer_topology import _ground_symbol_net
                gnet = _ground_symbol_net(sym_ink, sb, (p["x"], p["y"]), ch)
            except Exception:
                gnet = None
            if gnet:
                tip["symbol_net"] = gnet
            supply_tips.append(tip)

    return body_records, discrete_parts, supply_tips


def _multicolor_collapsed(body_records: list[dict[str, Any]], discrete_parts: list[dict[str, Any]],
                          front: dict[str, Any]) -> bool:
    """Color-blind collapse gate for the multicolor layer path (hue-invariant counts).

    Fires ONLY on genuine discovery collapse: zero devices on a text-bearing page,
    a single mega-body swallowing a text-rich page, or mega-body stem flooding with
    almost no discretes. Healthy IC-heavy pages carry many bodies/discretes and never
    satisfy these count conditions.
    """
    n_dev = len(body_records) + len(discrete_parts)
    n_text = len(front["text_boxes"])
    if n_dev == 0 and n_text >= 6:
        return True
    if n_dev <= 1 and n_text >= 20:
        return True
    max_stems = max((len(b.get("stems", [])) for b in body_records), default=0)
    return n_dev <= 6 and max_stems >= 30 and n_text >= 40 and len(discrete_parts) <= 1


def _fusion_severe(body_records: list[dict[str, Any]], discrete_parts: list[dict[str, Any]],
                   front: dict[str, Any]) -> bool:
    """Dimensionless mega-body fusion detector (replaces brittle absolute FIX3 counts):
    a tiny device-to-text ratio with stem flooding, or a huge body absorbing stems while
    almost no discrete parts survive relative to the text count."""
    n_dev = len(body_records) + len(discrete_parts)
    n_text = max(1, len(front["text_boxes"]))
    if n_text < 12:
        return False
    stem_counts = [len(b.get("stems", [])) for b in body_records]
    max_stems = max(stem_counts, default=0)
    total_stems = sum(stem_counts)
    # Genuine fusion is ONE mega-body swallowing the page's stems. Several comparable
    # large bodies (e.g. multiple distinct ICs, each with many pin-name texts) are a
    # healthy multi-IC page, not fusion: the dominant body must own most stems.
    dominant = total_stems > 0 and max_stems >= 0.6 * total_stems
    if not dominant:
        return False
    if n_dev / n_text < 0.12 and max_stems >= 20:
        return True
    if max_stems >= 28 and len(discrete_parts) <= max(2, int(0.1 * n_text)):
        return True
    return False


def _fragment_flood(body_records: list[dict[str, Any]], discrete_parts: list[dict[str, Any]]) -> bool:
    """Precision guard: a discovery that shatters bodies into many multi-stem fragments
    (many devices, each still carrying many terminals) floods the net-pair space with
    false connections. Healthy discretes average 2-3 terminals; rescued IC bodies are
    few. Dimensionless, hue-blind, cross-EDA."""
    nd = len(body_records) + len(discrete_parts)
    if nd < 40:
        return False
    terms = sum(len(b.get("stems", [])) for b in body_records) \
        + sum(len(d.get("terminals", [])) for d in discrete_parts)
    return terms > 4.0 * nd


def _coherence_better(br_old: list[dict[str, Any]], dp_old: list[dict[str, Any]],
                      br_new: list[dict[str, Any]], dp_new: list[dict[str, Any]],
                      front: dict[str, Any]) -> bool:
    """Purely structural coherence: the mega-body's stem flood must drop AND the valid
    device count must rise (symbols separated) without flooding the page with fragments."""
    n_text = max(1, len(front["text_boxes"]))
    ms_old = max((len(b.get("stems", [])) for b in br_old), default=0)
    ms_new = max((len(b.get("stems", [])) for b in br_new), default=0)
    nd_old = len(br_old) + len(dp_old)
    nd_new = len(br_new) + len(dp_new)
    return ms_new < ms_old and nd_new > nd_old and nd_new <= max(8, int(1.5 * n_text))


def _geometry_better(base, alt, fused):
    """Compare actual geometry before OCR. Avoid reading the rejected page twice."""
    old_b, old_d, old_front = base
    new_b, new_d, new_front = alt
    nd = len(new_b) + len(new_d)
    if not nd or _fragment_flood(new_b, new_d):
        return False
    def contacts(bodies, discrete):
        terms = [s for b in bodies for s in b["stems"]]
        terms.extend(t for d in discrete for t in d["terminals"])
        attached = sum(t.get("wire_group", t.get("group")) is not None for t in terms)
        return len(terms), attached

    if fused:
        from semantic_contacts import improves, predictions
        p = predictions(old_front)
        if p is not None and not improves(base, alt, p, old_front["scale"].char_h):
            return False
        terms, attached = contacts(new_b, new_d)
        old_terms, old_attached = contacts(old_b, old_d)
        if attached < max(4, old_attached) and attached / max(1, terms) < .25:
            return False

        # Do not trade a large pin bank for a few connected fragments.
        if not new_front.get("terminal_rows") and 2 * attached < old_terms:
            return False

        def largest(bodies):
            return max((len(b["stems"]) for b in bodies), default=0)
        # If no devices survived, paired terminal rows are independent
        # structural evidence. There is no prior stem count to compare.
        if not old_b and not old_d and new_front.get("terminal_rows"):
            return True
        if (terms > 1.35*old_terms and attached >= max(4,1.2*old_attached)
                and nd > len(old_b)+len(old_d) and attached >= .6*terms):
            return True
        return (nd > len(old_b)+len(old_d) and largest(new_b) <= largest(old_b)
                and attached >= .95*old_attached and terms >= .95*old_terms)

    def structure(bodies, discrete, front):
        total, attached = contacts(bodies, discrete)
        return total, attached / max(1, total), len(set(front["wires"]["groups"]))

    nt, ratio, groups = structure(*alt)
    if new_front.get("crisp_roles") and nt >= 2 and ratio >= .4 and 1.5 <= nt/nd <= 256:
        return True
    _, old_ratio, old_groups = structure(*base)
    return 1.5 <= nt / nd <= 25 and (
        _fragment_flood(old_b, old_d) or _multicolor_collapsed(old_b, old_d, old_front)
        or not (old_b or old_d) or groups < old_groups or ratio > old_ratio
    )


def discover_and_read(image, front, adapter, batch_size=16, ocr_adapter=None,
                      region_check=True, gray_fallback=None, _allow_multiscale=True,
                      *, geom_provider=None):
    image = front.get("_normalized_canvas", image)
    from contact_banks import bank_layout
    if bank_layout(image):
        front["_scan_outline_banks"] = True
    provider = geom_provider or front.get("geom_provider")
    evidence = front.pop("_page_geometry", None)
    audit = {}
    args = (adapter, batch_size, ocr_adapter, region_check)
    fused = bool(front.get("chroma_multicolor"))
    route = "fused" if fused else "mono"
    if provider is None or not _allow_multiscale or route not in provider.routes:
        del evidence
        return _read_once(image, front, *args, gray_fallback, _allow_multiscale)
    from monochrome_front import geometry_candidate
    from banks import match_banks
    if fused:
        regular = match_banks(front)
        if regular is not None:
            return _read_once(image, regular, *args, None, False)
        from semantic_contacts import predictions, direct_frames, framed_chains
        maps = predictions(front)
        frames = direct_frames(front, maps)
        if frames:
            chain = framed_chains(front,frames,maps)
            if chain:
                return _read_once(image,chain[0],*args,None,False,prepared=chain[1])
            # Dense framed ports with predominantly symbol ink on the
            # apparent conductor layer can short an entire connector outline.
            from dense_leads import recover, tip_votes
            dense = recover(front, tip_votes(front))
            if dense is not None:
                result = _read_once(image,dense,*args,None,False)
                named = {c["ref"] for c in result["components"] if REF_RE.fullmatch(c["ref"])}
                if len(named)>=2 and len(result["terminals"])>=.7*len(frames):
                    return result
        del maps
    # Compare on the original raster. Retain all legacy retries on rejection.
    base = _read_once(image, front, *args, None, False, audit, geometry_only=True)
    count = sum(len(b["stems"]) for b in base[0])+sum(len(p["terminals"]) for p in base[1])
    # Outline-free contacts can be absent in a color decomposition or
    # shattered into high-degree fragments in the monochrome route.
    clusters = base[1]
    shattered = (not fused and len(clusters) >= 4
                 and len(clusters) >= 2 * len(base[0])
                 and sum(len(d["terminals"]) for d in clusters) > 3.2 * len(clusters))
    if (count < 4 or shattered) and len(front["text_boxes"]) >= 4:
        from banks import inline_headers
        headers = inline_headers(front)
        if headers is not None and (not shattered or
                sum(len(b["stems"]) for b in headers["terminal_rows"]) >= .2 * count):
            result = _read_once(image, headers, *args, None, False)
            names = {c["ref"] for c in result["components"] if REF_RE.fullmatch(c["ref"])}
            pins = [t for t in result["terminals"] if t["pin"].isdecimal()]
            enough_names = len(names) >= max(2, .5 * len(headers["terminal_rows"]))
            if enough_names and len(pins) >= .7 * len(result["terminals"]):
                return result
    fragmented = (not fused and len(base[1])>4*max(1,len(base[0]))
                  and max((len(b["stems"]) for b in base[0]),default=0)>25)
    if len(front["text_boxes"]) >= 80 and (count < .16*len(front["text_boxes"]) or fragmented):
        from dense_leads import recover, tip_votes
        if not fused and getattr(provider, "instances", None) is None:
            evidence = provider(image)
        dense = recover(front, tip_votes(front))
        if dense is not None:
            result = _read_once(image,dense,*args,None,False)
            named = {c["ref"] for c in result["components"] if REF_RE.fullmatch(c["ref"])}
            if len(named) >= 2 and (fragmented or len(result["terminals"]) > 1.6*count):
                return result
    if provider is not None:
        candidate = geometry_candidate(image, front, provider, evidence)
        del evidence
        if candidate is not None:
            candidate["outline_proposals"] = front["bodies"]
            regular = match_banks(candidate)
            if regular is not None:
                return _read_once(image, regular, *args, None, False)
            alt = _read_once(image, candidate, *args, None, False, geometry_only=True)
            if alt and _geometry_better((*base[:2], front), (*alt[:2], candidate), fused):
                candidate.pop("pin_peaks", None)
                print("Geometry adopted", route, flush=True)
                compete = fused and not candidate.get("terminal_rows")
                return _read_once(image, candidate, *args, None, compete, prepared=alt)
            del candidate, alt
        print("Geometry rejected", route, flush=True)
    else:
        del evidence
    # Collapsed color reads can still require the original grayscale fallback.
    prepared = None if gray_fallback and fused and audit.get("fused") else base
    return _read_once(image, front, *args, gray_fallback, _allow_multiscale, prepared=prepared)


def _read_once(
    image: Image.Image,
    front: dict[str, Any],
    adapter: Any,
    batch_size: int = 16,
    ocr_adapter: Any = None,
    region_check: bool = True,
    gray_fallback: Any = None,
    _allow_multiscale: bool = True,
    audit=None, *, geometry_only=False, prepared=None,
) -> dict[str, Any] | tuple | None:
    """Run full dual-path component/terminal discovery + unified checkpoint OCR.

    gray_fallback: optional callable(gray_image) -> neural maps. When the multicolor
    layer path genuinely collapses, the page is re-read on the hue-invariant grayscale
    projection through the verified neural-maps monochrome path.
    """
    scale: PageScale = front["scale"]
    gray: np.ndarray = front["gray"]
    strong_ink: np.ndarray = front["strong_ink"]
    wires: dict[str, Any] = front["wires"]
    reader = ocr_adapter if ocr_adapter is not None else adapter
    orig_image, orig_front = image, front

    # Path A/B: unsupervised W-S-T layer topology on multi-color EDA pages (hue-invariant,
    # zero symbol library); else neural pin-proposal mode; else pure grayscale fallback.
    extra_framed: list[dict[str, Any]] = []
    fallback_used = False
    if prepared is not None:
        body_records, discrete_parts, supply_tips, extra_framed = prepared
    elif front.get("terminal_rows"):
        body_records, discrete_parts, supply_tips = front["terminal_rows"], [], front.get("rail_tips", [])
    elif front.get("layer_mode") and front.get("chroma"):
        from layer_topology import discover_from_layers
        body_records, discrete_parts, supply_tips, layer_extras = discover_from_layers(front, image=image)
        extra_framed = layer_extras.get("framed_labels", [])
        # Multi-scale adaptive mega-body recovery: when severe fusion is detected, retry
        # discovery with a tighter (dimensionless) merge radius to separate fused symbols
        # before falling back to grayscale neural maps. Same image space -> wire groups stay
        # consistent; adopt only if structural coherence clearly improves.
        if _fusion_severe(body_records, discrete_parts, front):
            tighter = max(1, int(round(0.35 * scale.stroke_w)))
            br2, dp2, st2, ex2 = discover_from_layers(front, merge_r_override=tighter, image=image)
            if _coherence_better(body_records, discrete_parts, br2, dp2, front) \
                    and not _fragment_flood(br2, dp2):
                body_records, discrete_parts, supply_tips = br2, dp2, st2
                extra_framed = ex2.get("framed_labels", [])
        if audit is not None:
            audit["fused"] = (_fusion_severe(body_records, discrete_parts, front)
                              or _multicolor_collapsed(body_records, discrete_parts, front))
        if front.get("geom_route") and (_fragment_flood(body_records, discrete_parts)
                                       or not (body_records or discrete_parts)):
            return None
        if gray_fallback is not None and _multicolor_collapsed(body_records, discrete_parts, front):
            from chroma_layers import hue_invariant_gray
            from monochrome_front import analyze_monochrome
            gray_im = hue_invariant_gray(image)
            maps = gray_fallback(gray_im)
            if maps is not None:
                fb_front = analyze_monochrome(gray_im, neural_maps=maps)
                fb_br, fb_dp, fb_st = _discover_from_neural_pins(fb_front)
                # Adopt the grayscale rescue only when it is structurally coherent; a
                # fragment flood (shattered bodies) would invent thousands of false pairs.
                if not _fragment_flood(fb_br, fb_dp):
                    front = fb_front
                    body_records, discrete_parts, supply_tips = fb_br, fb_dp, fb_st
                    extra_framed = []
                    image = gray_im
                    scale = front["scale"]
                    gray = front["gray"]
                    strong_ink = front["strong_ink"]
                    wires = front["wires"]
                    fallback_used = True
    elif front.get("neural") and front.get("pin_proposals"):
        body_records, discrete_parts, supply_tips = _discover_from_neural_pins(front)
    else:
        body_records = []
        claimed_tip_xy: set[tuple[int, int]] = set()
        for b in front["bodies"]:
            stems = _detect_body_stems(gray, strong_ink, b["box"], wires, scale)
            if len(stems) < 2:
                continue
            for s in stems:
                claimed_tip_xy.add((s["xy"][0], s["xy"][1]))
            body_records.append({"box": b["box"], "center": list(box_center(b["box"])), "stems": stems})
        discrete_parts, supply_tips = _discover_discrete_and_supply_from_tips(front, claimed_tip_xy)

    if geometry_only:
        return body_records, discrete_parts, supply_tips, extra_framed

    # The downstream fusion guard withholds the entire stem web of such
    # bodies. Retain actual detected pin labels but skip speculative OCR
    # windows on unresolved, electrically isolated mega-bodies.
    n_dev = len(body_records) + len(discrete_parts)
    max_stems = max((len(b["stems"]) for b in body_records), default=0)
    fused_web = (not front.get("dense_leads") and not front.get("regular_banks") and n_dev <= 6 and max_stems >= 30 and len(front["text_boxes"]) >= 40
                 and len(discrete_parts) <= 1)
    # Collect all OCR crops in one unified batch (text boxes + framed labels + body pin numbers)
    ocr_crops: list[Image.Image] = []
    ocr_targets: list[tuple[str, int, int]] = []

    from semantic_contacts import recover
    from lead_captions import reunite
    reunite(front,body_records)
    extra_text = recover(front, body_records, discrete_parts)
    if front.get("_scan_outline_banks"):
        from contact_banks import recover_banks
        from instance_solver import predictions
        recover_banks(front,body_records,discrete_parts,predictions(front))
    from lead_captions import printed_leads, direct_captions
    from semantic_contacts import predictions
    direct_labels = []
    if predictions(front) is not None and not front.get("terminal_rows"):
        printed_leads(front,body_records,discrete_parts,predictions(front))
        direct_labels = direct_captions(front,body_records,image,reader,batch_size)
    text_entries = [dict(tb, text=None, valid_json=False) for tb in front["text_boxes"] + extra_text]
    for idx, tb in enumerate(text_entries):
        ocr_crops.append(crop_box(image, tb["box"], tb["rotated"]))
        ocr_targets.append(("text", idx, -1))

    framed_entries = [dict(fl, text=None, valid_json=False) for fl in front["framed_labels"]]
    framed_entries += [dict(fl, text=None, valid_json=False) for fl in extra_framed]
    for idx, fl in enumerate(framed_entries):
        if fl.get("direct"):
            crop = image.crop(fl["box"])
            if fl["rotated"]:
                crop = crop.transpose(Image.Transpose.ROTATE_270)
            ocr_crops.append(crop)
        else:
            ocr_crops.append(crop_box(image, fl["box"], fl["rotated"]))
        ocr_targets.append(("framed", idx, -1))

    for bi, body in enumerate(body_records):
        for si, stem in enumerate(body["stems"]):
            if stem["pin_box"] is not None:
                ocr_crops.append(crop_box(image, stem["pin_box"], stem["rotated"], pad_ratio_x=0.30, pad_ratio_y=0.25))
                ocr_targets.append(("stem", bi, si))
            if fused_web and len(body["stems"]) >= 30:
                continue
            for ci, cb in enumerate(stem.get("pin_box_candidates", [])):
                ocr_crops.append(crop_box(image, cb, stem["rotated"], pad_ratio_x=0.20, pad_ratio_y=0.20))
                ocr_targets.append(("stem_cand", bi, si * 100 + ci))

    # Inspect both stems before accepting speculative OCR windows.
    from lead_captions import supported_pair
    for di, dp in enumerate(discrete_parts):
        if not supported_pair(dp,strong_ink,scale):
            continue
        for ti, term in enumerate(dp.get("terminals", [])):
            if term.get("pin_box") is not None:
                ocr_crops.append(crop_box(image, term["pin_box"], term.get("pin_rotated", False), pad_ratio_x=0.30, pad_ratio_y=0.25))
                ocr_targets.append(("dterm", di, ti))
            for ci, cb in enumerate(term.get("pin_box_candidates", [])):
                ocr_crops.append(crop_box(image, cb, term.get("pin_rotated", False), pad_ratio_x=0.20, pad_ratio_y=0.20))
                ocr_targets.append(("dterm_cand", di, ti * 100 + ci))
            # Alternate crops at the snapped contact point, kept separate from the
            # centroid crops: absence of any readable pin number at the true contact
            # marks the part as unprinted (centroid text there is stray adjacent ink).
            if term.get("pin_box_alt") is not None:
                ocr_crops.append(crop_box(image, term["pin_box_alt"], term.get("pin_alt_rotated", False), pad_ratio_x=0.30, pad_ratio_y=0.25))
                ocr_targets.append(("dterm_alt", di, ti))
            for ci, cb in enumerate(term.get("pin_box_alt_candidates", [])):
                ocr_crops.append(crop_box(image, cb, term.get("pin_alt_rotated", False), pad_ratio_x=0.20, pad_ratio_y=0.20))
                ocr_targets.append(("dterm_alt_cand", di, ti * 100 + ci))

    stem_cand_texts: dict[tuple[int, int], list[str]] = defaultdict(list)
    dterm_cand_texts: dict[tuple[int, int], list[str]] = defaultdict(list)
    dterm_alt_texts: dict[tuple[int, int], list[str]] = defaultdict(list)
    ocr_outputs = reader.ocr_crops(ocr_crops, batch_size=batch_size)
    for (kind, i1, i2), res in zip(ocr_targets, ocr_outputs, strict=True):
        txt = canonical_text(res["text"])
        if kind == "text":
            if txt and text_entries[i1].get("overbar") and not txt.startswith("~{"):
                txt = f"~{{{txt}}}"
            text_entries[i1]["text"] = txt
            text_entries[i1]["valid_json"] = res["valid_json"]
        elif kind == "framed":
            fe = framed_entries[i1]
            if txt and txt.startswith("~{") and txt.endswith("}") and not _framed_overbar_real(
                    fe["frame"], fe["box"], fe.get("rotated", False), front["soft_ink"], scale):
                txt = txt[2:-1]
            txt = _strip_frame_pipes(txt)
            fe["text"] = txt
            fe["valid_json"] = res["valid_json"]
        elif kind == "stem":
            body_records[i1]["stems"][i2]["pin_text"] = txt
            body_records[i1]["stems"][i2]["pin_valid"] = res["valid_json"]
        elif kind == "stem_cand":
            si, ci = divmod(i2, 100)
            if txt and res["valid_json"] and body_pin_ok(txt):
                stem_cand_texts[(i1, si)].append(txt)
        elif kind == "dterm":
            discrete_parts[i1]["terminals"][i2]["pin_text"] = txt
            discrete_parts[i1]["terminals"][i2]["pin_valid"] = res["valid_json"]
        elif kind == "dterm_cand":
            ti, ci = divmod(i2, 100)
            if txt and res["valid_json"] and DISCRETE_PIN_RE.fullmatch(txt):
                dterm_cand_texts[(i1, ti)].append(txt)
        elif kind == "dterm_alt":
            if txt and res["valid_json"] and DISCRETE_PIN_RE.fullmatch(txt):
                dterm_alt_texts[(i1, i2)].append(txt)
        elif kind == "dterm_alt_cand":
            ti, ci = divmod(i2, 100)
            if txt and res["valid_json"] and DISCRETE_PIN_RE.fullmatch(txt):
                dterm_alt_texts[(i1, ti)].append(txt)

    # Vertical-text rotation retry: standard reading is 90 CCW (ROTATE_270); when a rotated
    # box yields empty / 1-char punctuation (^ > < | -) / gibberish, re-read with the opposite
    # 90 CW rotation and keep the valid alphanumeric reading.
    retry_idx = [i for i, tb in enumerate(text_entries)
                 if tb.get("rotated") and (not tb["text"] or len(tb["text"]) <= 1
                                           or re.fullmatch(r"[\W_]+", tb["text"] or ""))]
    if retry_idx:
        retry_crops = [crop_box(image, text_entries[i]["box"], True, rotate_cw=True) for i in retry_idx]
        for i, res in zip(retry_idx, reader.ocr_crops(retry_crops, batch_size=batch_size), strict=True):
            txt = canonical_text(res["text"])
            if txt and len(txt) >= 2 and re.search(r"[A-Za-z0-9]", txt) and not re.fullmatch(r"[\W_]+", txt):
                if text_entries[i].get("overbar") and not txt.startswith("~{"):
                    txt = f"~{{{txt}}}"
                text_entries[i]["text"] = txt
                text_entries[i]["valid_json"] = res["valid_json"]

    # Resolve stem pin text: DBNet/word-box hit wins; else first valid candidate crop.
    for bi, body in enumerate(body_records):
        for si, stem in enumerate(body["stems"]):
            ptxt = stem.get("pin_text")
            if not body_pin_ok(ptxt):
                cands = stem_cand_texts.get((bi, si), [])
                if cands:
                    stem["pin_text"] = cands[0]
                    stem["pin_valid"] = True
        # Repair supported outliers on uniform edges before assigning duplicate suffixes.
        _infer_sequential_pins(body["stems"], body["box"], scale)
        if front.get("dense_leads"):
            for t in body["stems"]:
                if re.fullmatch(r"[1-9]\d{0,3}", t.get("pin_text") or ""):
                    t["sequence_verified"] = True
        if front.get("regular_banks"):
            from banks import sequence
            sequence(body["stems"],strong_ink)

    # 2-pin components: use printed pin numbers only when BOTH stems read cleanly.
    for di, dp in enumerate(discrete_parts):
        terms = dp.get("terminals", [])
        if len(terms) != 2:
            continue
        texts = []
        opts: list[list[str]] = []
        for ti, term in enumerate(terms):
            ptxt = term.get("pin_text")
            cands = [c for c in dterm_cand_texts.get((di, ti), []) if c in DISCRETE_PIN_CANON]
            if not (ptxt and DISCRETE_PIN_RE.fullmatch(ptxt) and ptxt in DISCRETE_PIN_CANON):
                ptxt = cands[0] if cands else None
            texts.append(ptxt)
            alt = [c for c in dterm_alt_texts.get((di, ti), []) if c in DISCRETE_PIN_CANON]
            opts.append(([ptxt] if ptxt else []) + cands + alt)
        # Stray non-pin tokens (a nearby designator letter like R/Y/V or "00") were
        # already filtered against the canonical set; no valid pair -> canonical 1/2.
        primary_ok = bool(texts[0] and texts[1] and texts[0] != texts[1])
        if not primary_ok:
            best = None
            for a in opts[0]:
                for b in opts[1]:
                    if a and b and a != b and a in DISCRETE_PIN_CANON and b in DISCRETE_PIN_CANON:
                        cost = (abs(int(a) - 1) + abs(int(b) - 2)) if (a.isdecimal() and b.isdecimal()) else 0
                        if best is None or cost < best[0]:
                            best = (cost, a, b)
            texts = [best[1], best[2]] if best is not None else [None, None]
        if (texts[0] and texts[1] and texts[0] != texts[1]
                and texts[0].isdecimal()==texts[1].isdecimal()):
            for term, ptxt in zip(terms, texts, strict=True):
                term["pin"] = ptxt
                term["role"] = "printed_pin"
        else:
            # No clean printed numbers: standard 2-pin designators are 1/2 ordered
            # left->right (or top->bottom), NOT geometric words like left/right.
            # Order along the part's principal axis so sub-pixel perpendicular jitter
            # cannot flip pin 1/2 on vertical parts.
            dx = abs(terms[0]["xy"][0] - terms[1]["xy"][0])
            dy = abs(terms[0]["xy"][1] - terms[1]["xy"][1])
            if dy >= dx:
                order = sorted(range(2), key=lambda k: (terms[k]["xy"][1], terms[k]["xy"][0]))
            else:
                order = sorted(range(2), key=lambda k: (terms[k]["xy"][0], terms[k]["xy"][1]))
            for rank, k in enumerate(order):
                terms[k]["pin"] = str(rank + 1)
                terms[k]["role"] = "inferred_order"

    _recover_overbars(framed_entries, front["soft_ink"], scale)

    # Reserve net-label text before Ref/Value assignment: overbars, hierarchical '/'
    # prefixes, and tokens anchored at wire tips / attachment peaks away from any body
    # (e.g. connector pin net names that superficially look like designators).
    attach_pts = front.get("attachment_points", [])
    tips = wires["hanging_tips"]
    reserved_label_idx: set[int] = set()
    anchor_r = 1.3 * scale.char_h
    body_gap = 1.5 * scale.char_h
    for idx, tb in enumerate(text_entries):
        txt = tb["text"]
        if not txt:
            continue
        if tb.get("overbar") or txt.startswith("/") or txt.startswith("~{"):
            reserved_label_idx.add(idx)
            continue
        if not net_name_ok(txt):
            continue
        cx, cy = box_center(tb["box"])
        near_anchor = any(hypot(cx - t["x"], cy - t["y"]) <= anchor_r for t in tips)
        if not near_anchor:
            near_anchor = any(
                hypot(cx - ap["x"], cy - ap["y"]) <= anchor_r + 0.5 * max(tb["box"][2] - tb["box"][0], tb["box"][3] - tb["box"][1])
                for ap in attach_pts
            )
        if near_anchor and all(box_distance(tb["box"], b["box"]) > body_gap for b in front["bodies"]):
            reserved_label_idx.add(idx)

    # Wire-attached net-name reservation: tokens that are NOT common designator prefixes
    # (R/C/L/U/J/Q/D/... + digits) but sit directly on a wire are net labels, even when near
    # an IC body (e.g. address/serial pins A0, SCL, SDA, IN+). This stops them being grabbed
    # as component references. Designator-prefix tokens stay eligible as refs.
    DESIGNATOR_PREFIX = re.compile(
        r"^(R|C|L|U|J|Q|D|K|SW|JP|TP|F|Y|X|T|P|M|N|H|LED|IC|RN|CN|FB|VR|TR|TH|BT|SP|LS|MK|RL|S|W)\d",
        re.IGNORECASE,
    )
    wire_attach_tol = 1.2 * scale.char_h
    for idx, tb in enumerate(text_entries):
        txt = tb["text"]
        if not txt or idx in reserved_label_idx:
            continue
        bare = txt[2:-1] if txt.startswith("~{") and txt.endswith("}") else txt
        if DESIGNATOR_PREFIX.match(bare):
            continue
        if not net_name_ok(bare):
            continue
        x0, y0, x1, y1 = tb["box"]
        probes = [((x0 + x1) / 2.0, float(y1)), ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                  (float(x0), (y0 + y1) / 2.0), (float(x1), (y0 + y1) / 2.0)]
        d_wire = 1e9
        if "path_tree" in wires:
            for px, py in probes:
                d, _ = wires["path_tree"].query([px, py])
                d_wire = min(d_wire, d)
        else:
            for px, py in probes:
                for seg in wires["segments"]:
                    d_wire = min(d_wire, _seg_dist(px, py, seg))
        d_body = min((box_distance(tb["box"], b["box"]) for b in front["bodies"]), default=1e9)
        if d_wire <= wire_attach_tol and d_wire < d_body:
            reserved_label_idx.add(idx)

    if front.get("regular_banks"):
        # Match rail labels to outward tips before the component assignment.
        for st in supply_tips:
            dx,dy=st["dir"]
            candidates=[]
            for ti,t in enumerate(text_entries):
                x,y=box_center(t["box"])
                x-=st["x"];y-=st["y"]
                along=x*dx+y*dy
                across=abs(x*dy-y*dx)
                if 0<along<6*scale.char_h and across<1.7*scale.char_h and net_name_ok(t.get("text")):
                    candidates.append((across+.2*along,ti))
            if candidates:
                ti=min(candidates)[1]
                reserved_label_idx.add(ti)
                st["rail_label"]=text_entries[ti]["text"]
        from banks import connected_rows, rail_captions
        rail_captions(reader,image,supply_tips,text_entries,scale.char_h,batch_size,SUPPLY_RE)
        connected_rows(front,body_records,supply_tips)

    from semantic_contacts import anchors
    free_labels = list(anchors(text_entries,wires,scale,[b["box"] for b in body_records]))
    reserved_label_idx.update(i for i,*_ in free_labels)
    # Partition text boxes into candidate References, Supplies, and Values/Labels
    ref_boxes: list[dict[str, Any]] = []
    other_boxes: list[dict[str, Any]] = []
    supply_boxes: list[dict[str, Any]] = []
    body_cores = [b["box"] for b in body_records]
    for idx, tb in enumerate(text_entries):
        txt = tb["text"]
        if not txt:
            continue
        tb["idx"] = idx
        if SUPPLY_RE.fullmatch(txt):
            supply_boxes.append(tb)
        elif idx in reserved_label_idx:
            other_boxes.append(tb)
        elif REF_RE.fullmatch(txt) and not txt.startswith("~{") and len(txt) <= 8:
            # A designator-shaped box strictly inside a multi-pin body core near its inner
            # perimeter is a PIN NAME (e.g. CS0 / SDA / PB5), never the component ref. The
            # real ref sits outside the core (or centered in the interior far from stems).
            cx, cy = box_center(tb["box"])
            pin_name_inside = False
            for x0, y0, x1, y1 in body_cores:
                if (x1 - x0) * (y1 - y0) > 4 * scale.char_h ** 2 and x0 < cx < x1 and y0 < cy < y1:
                    if min(cx - x0, x1 - cx, cy - y0, y1 - cy) < 1.5 * scale.char_h:
                        pin_name_inside = True
                        break
            if pin_name_inside:
                other_boxes.append(tb)
            else:
                ref_boxes.append(tb)
        else:
            other_boxes.append(tb)

    # Universal ERC spatial-overlap dedup: merge discrete entities occupying the same
    # physical component (overlapping boxes / coincident centers) AND sharing the same two
    # wire-contact endpoints -> eliminates *_DUP* ref collisions at the geometric root.
    # Spatial coincidence guards against merging distinct parallel parts on the same nets.
    def _term_groups(dp: dict[str, Any]) -> tuple:
        return tuple(sorted(t.get("group") for t in dp["terminals"] if t.get("group") is not None))

    kept_discrete: list[dict[str, Any]] = []
    for dp in discrete_parts:
        is_dup = False
        for kp in kept_discrete:
            b1, b2 = dp["box"], kp["box"]
            ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
            iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
            a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
            a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
            cdist = hypot(dp["center"][0] - kp["center"][0], dp["center"][1] - kp["center"][1])
            overlap = (ix * iy) / min(a1, a2) >= 0.5 or cdist <= 0.5 * scale.char_h
            tg = _term_groups(dp)
            if overlap and tg and tg == _term_groups(kp):
                is_dup = True
                break
        if not is_dup:
            kept_discrete.append(dp)
    discrete_parts = kept_discrete

    # Combine all component geometries (Path A bodies + Path B discrete parts) for global Ref assignment
    all_parts: list[dict[str, Any]] = []
    for body in body_records:
        all_parts.append({
            "kind_path": "body",
            "box": body["box"],
            "center": body["center"],
            "stems": body["stems"],
            "category": "ic_or_connector",
            "dnp": False,
        })
    for dp in discrete_parts:
        all_parts.append({
            "kind_path": "discrete",
            "box": dp["box"],
            "center": dp["center"],
            "terminals": dp["terminals"],
            "category": dp["category"],
            "dnp": dp["dnp"],
        })

    from instance_solver import predictions, repair
    from layout_evidence import paired_rows, layout_pairs
    paired_rows(all_parts, text_entries, scale.char_h)
    from assignment import owners, couple_captions, pair_layout, combine_units
    instances = predictions(front)
    if instances is not None and scale.p_pitch is None:
        from page_units import with_pitch
        scale = front["scale"] = with_pitch(scale, front.get("geom_provider"))
    owners(all_parts, instances, scale.char_h)
    from identity import caption_penalty
    # Global Hungarian assignment: Ref text boxes -> Component geometries
    max_assign_dist = max(scale.px(120), 9.0 * scale.char_h)
    n_parts = len(all_parts)
    n_refs = len(ref_boxes)
    assigned_ref_idx: dict[int, int] = {}
    used_text_indices: set[int] = set()

    if instances is not None:
        repair(all_parts, ref_boxes, wires, text_entries, used_text_indices,
               reserved_label_idx, reader, image, scale.char_h, batch_size, crop_box,
               body_pin_ok, REF_RE)
    if n_parts > 0 and n_refs > 0:
        cost = np.full((n_parts, n_refs + n_parts), max_assign_dist, dtype=np.float64)
        boxes_arr = np.asarray([p["box"] for p in all_parts], dtype=np.float64)
        for pi, part in enumerate(all_parts):
            pbox = part["box"]
            x, y, u, v = pbox
            stems = part.get("stems", ())
            envelope = pbox
            # A tiny closed island inside a large grid of opposing lead tips
            # can be a broken outline. Use the contact envelope for association.
            if len(stems) >= 6:
                xs, ys = zip(*(st["xy"] for st in stems))
                if max(xs) - min(xs) > 3 * (u - x) and max(ys) - min(ys) > 3 * (v - y):
                    envelope = [min(xs), min(ys), max(xs), max(ys)]
                    pbox = envelope
            bx, by, bu, bv = envelope
            exterior = len(stems) >= 3 and any(
                not (bx <= cx <= bu and by <= cy <= bv)
                and box_distance(pbox, tb["box"]) <= max_assign_dist
                for tb in ref_boxes for cx, cy in [box_center(tb["box"])]
            )
            for ri, rtb in enumerate(ref_boxes):
                d = box_distance(pbox, rtb["box"])
                if d <= max_assign_dist:
                    # Slight preference for standard 1-2 letter prefixes (R, C, L, U, J, Q, D, K, SW, TP, JP)
                    m = REF_RE.fullmatch(rtb["text"])
                    prefix_pen = 0.0 if (m and len(m.group(1)) <= 2) else 1.2 * scale.char_h
                    # Line-of-sight: heavily penalize a ref across an intervening body.
                    occ = 3.0 * scale.char_h if _los_blocked(pbox, rtb["box"], boxes_arr, pi, scale.char_h) else 0.0
                    cx, cy = box_center(rtb["box"])
                    if exterior and bx < cx < bu and by < cy < bv:
                        # A fractured core cannot localize the inner ends of
                        # its leads. Prefer exterior text within the same radius.
                        near_stem = any(
                            hypot(cx - min(u, max(x, st["xy"][0])),
                                  cy - min(v, max(y, st["xy"][1]))) <= 2 * scale.char_h
                            for st in stems
                        )
                        # Mono bodies can lose the lead beneath a pin caption.
                        # A caption ending at the inner edge is weak evidence
                        # when an exterior designator is available.
                        tx, ty, tu, tv = rtb["box"]
                        edge_caption = (front.get("geom_route") == "mono" and len(stems) >= 4
                                        and min(tx-bx, ty-by, bu-tu, bv-tv) <= scale.char_h)
                        if envelope is not part["box"] or near_stem or edge_caption or len(stems)>=6:
                            d += 8 * scale.char_h
                    if part["kind_path"] == "discrete":
                        # box_distance is already the minimum external boundary gap.
                        if x <= cx <= u or y <= cy <= v:
                            d -= .65 * scale.char_h
                    if front.get("dense_leads") and rtb.get("rotated"):
                        # Prefer a designator oriented like the other header captions.
                        normal = sum(not t.get("rotated") for t in ref_boxes)
                        if normal>=3 and normal>.65*len(ref_boxes):
                            d+=2.5*scale.char_h
                    d+=caption_penalty(part, rtb, text_entries, scale.char_h)
                    cost[pi, ri] = d + prefix_pen + occ + .5 * scale.char_h * (not rtb.get("valid_json", True))
        available = [v for v in other_boxes if v["idx"] not in reserved_label_idx
                     and v["idx"] not in used_text_indices and v["text"]]
        couple_captions(all_parts, ref_boxes, available, cost, scale.char_h, box_distance)
        r_ind, c_ind = linear_sum_assignment(cost)
        for pi, ri in zip(r_ind, c_ind, strict=True):
            if ri < n_refs and cost[pi, ri] < max_assign_dist:
                assigned_ref_idx[pi] = ri
                used_text_indices.add(ref_boxes[ri]["idx"])

    # ANON expanded-radius rescue: a connected body with no assigned designator claims
    # the nearest UNCLAIMED ref token in an expanded radius with clear line of sight.
    if n_parts > 0 and n_refs > 0:
        boxes_arr = np.asarray([p["box"] for p in all_parts], dtype=np.float64)
        claimed_ri = set(assigned_ref_idx.values())
        for pi, part in enumerate(all_parts):
            if pi in assigned_ref_idx:
                continue
            contacts = part.get("stems") or part.get("terminals") or []
            if not any((t.get("wire_group") if "wire_group" in t else t.get("group")) is not None
                       for t in contacts):
                continue
            best = None
            for ri, rtb in enumerate(ref_boxes):
                if ri in claimed_ri:
                    continue
                d = box_distance(part["box"], rtb["box"])
                if d > 12.0 * scale.char_h:
                    continue
                if _los_blocked(part["box"], rtb["box"], boxes_arr, pi, scale.char_h):
                    continue
                if best is None or d < best[0]:
                    best = (d, ri)
            if best is not None:
                assigned_ref_idx[pi] = best[1]
                claimed_ri.add(best[1])
                used_text_indices.add(ref_boxes[best[1]]["idx"])

    # Assign Value text boxes to components (prefer aligned neighbor to the assigned Ref box, else nearest to component)
    val_pool = [tb for tb in other_boxes if tb["idx"] not in used_text_indices
                and tb["idx"] not in reserved_label_idx and not tb["text"].startswith("~{")]
    assigned_val_idx: dict[int, int] = {}
    max_val_dist = max(scale.px(110), 7.5 * scale.char_h)

    if n_parts > 0 and val_pool:
        vcost = np.full((n_parts, len(val_pool) + n_parts), max_val_dist, dtype=np.float64)
        for pi, part in enumerate(all_parts):
            pbox = part["box"]
            rbox = ref_boxes[assigned_ref_idx[pi]]["box"] if pi in assigned_ref_idx else None
            for vi, vtb in enumerate(val_pool):
                d_part = box_distance(pbox, vtb["box"])
                if rbox is not None:
                    d_ref = box_distance(rbox, vtb["box"])
                    # Strongly prefer text aligned vertically/horizontally right next to the Ref label
                    same_col = abs(rbox[0] - vtb["box"][0]) <= 1.2 * scale.char_h or abs(box_center(rbox)[0] - box_center(vtb["box"])[0]) <= 1.2 * scale.char_h
                    d_eff = min(d_part, d_ref * (0.65 if same_col else 0.90))
                    layout = pair_layout(ref_boxes[assigned_ref_idx[pi]], vtb, scale.char_h)
                    d_eff -= .12 * scale.char_h * layout
                else:
                    d_eff = d_part
                if d_eff <= max_val_dist:
                    vcost[pi, vi] = d_eff + .5 * scale.char_h * (not vtb.get("valid_json", True))
        r_ind, c_ind = linear_sum_assignment(vcost)
        for pi, vi in zip(r_ind, c_ind, strict=True):
            if vi < len(val_pool) and vcost[pi, vi] < max_val_dist:
                assigned_val_idx[pi] = vi
                used_text_indices.add(val_pool[vi]["idx"])

    # Joint component_value region read cross-checks [Ref, Value] per component candidate
    region_pairs: dict[int, tuple[str, str]] = {}
    if region_check and front.get("dense_leads"):
        from dense_leads import read_captions
        region_pairs = read_captions(reader,image,gray,scale.char_h,assigned_ref_idx,ref_boxes,batch_size)
    if region_check and all_parts and not front.get("dense_leads"):
        items: list[tuple[Image.Image, list[int], int]] = []
        metas: list[int] = []
        pad = max(scale.px(36), int(0.024 * image.width))
        for pi, part in enumerate(all_parts):
            rbox = ref_boxes[assigned_ref_idx[pi]]["box"] if pi in assigned_ref_idx else part["box"]
            uboxes = [part["box"], rbox]
            if pi in assigned_val_idx:
                uboxes.append(val_pool[assigned_val_idx[pi]]["box"])
            x0 = min(b[0] for b in uboxes)
            y0 = min(b[1] for b in uboxes)
            x1 = max(b[2] for b in uboxes)
            y1 = max(b[3] for b in uboxes)
            l, t = max(0, x0 - pad), max(0, y0 - pad)
            r, b = min(image.width, x1 + pad), min(image.height, y1 + pad)
            if r <= l + 4 or b <= t + 4:
                continue
            crop = image.crop((l, t, r, b))
            q = next((q for q in (1000, 2048, 4096, 8192) if q >= max(crop.size)), max(crop.size))
            query = [(2 * (p - (l, t)[i % 2]) * q + crop.size[i % 2]) // (2 * crop.size[i % 2]) for i, p in enumerate(rbox)]
            items.append((crop, query, q))
            metas.append(pi)
        for pi, res in zip(metas, reader.read_component_regions(items, batch_size=batch_size), strict=True):
            if res["pair"]:
                region_pairs[pi] = (res["pair"][0], res["pair"][1])

    if region_check and all_parts and hasattr(reader,"encode_crops") and hasattr(reader,"_own_modules"):
        from identity import clean_contacts, pin_progressions, verify_stems
        clean_contacts(all_parts, scale.char_h)
        pin_progressions(all_parts, scale.char_h)
        verify_stems(reader, image, all_parts, scale.char_h, batch_size)
        pin_progressions(all_parts, scale.char_h)
        from assignment import order_pin_tokens
        order_pin_tokens(all_parts, scale.char_h, body_pin_ok)
        from layout_evidence import inner_numbers
        inner_numbers(all_parts, text_entries, scale.char_h)
        from instance_solver import reread_context
        reread_context(reader,image,all_parts,region_pairs,assigned_ref_idx,ref_boxes,scale.char_h,body_pin_ok,REF_RE)
    used_text_indices.update(layout_pairs(all_parts, text_entries, region_pairs, scale.char_h, REF_RE))
    # Build final component & terminal records
    components: list[dict[str, Any]] = []
    terminals: list[dict[str, Any]] = []
    review_flags: list[dict[str, Any]] = []
    seen_refs: Counter[str] = Counter()
    anon_counter = 0

    # Stage 1: per-part raw ref decision (region repair/rescue), no collision suffix yet.
    ref_plan: dict[int, dict[str, Any]] = {}
    for pi, part in enumerate(all_parts):
        rp = region_pairs.get(pi)
        region_ref = rp[0] if rp and REF_RE.fullmatch(rp[0]) else None
        if pi in assigned_ref_idx:
            orig_ref = ref_boxes[assigned_ref_idx[pi]]["text"]
            ref_raw = orig_ref
            extra: list[str] = []
            src = 0
            # Region-head repair: the pretrained component_value head cross-checks the
            # DBNet+OCR ref. Override a misread / duplicate ref when the region head
            # returns a valid distinct designator with a confident value reading.
            if region_ref and region_ref != ref_raw and (rp[1] or seen_refs[ref_raw] >= 1):
                ref_raw = region_ref
                extra.append("region_repaired_ref")
                src = 1
            seen_refs[ref_raw] += 1
            ref_plan[pi] = {"ref": ref_raw, "src": src, "extra": extra, "orig": orig_ref}
        elif region_ref and region_ref not in seen_refs:
            seen_refs[region_ref] += 1
            ref_plan[pi] = {"ref": region_ref, "src": 2, "extra": ["region_rescued_ref"], "orig": None}
        else:
            ref_plan[pi] = {"ref": None, "src": 3, "extra": [], "orig": None}

    if region_check and len(all_parts)>=4:
        from identity import align_reference_rows
        align_reference_rows(reader,image,all_parts,ref_boxes,ref_plan,region_pairs,scale.char_h,batch_size)

    # Stage 2: global _DUP resolution. A collision keeps the strongest evidence
    # (direct token assignment > region repair > region rescue). A loser whose collision
    # was manufactured by a region repair reverts to its OWN originally-assigned token;
    # otherwise the v11 _DUP suffix is preserved (never guess a random nearby ref).
    by_ref_plan: dict[str, list[int]] = defaultdict(list)
    for pi, pl in ref_plan.items():
        if pl["ref"]:
            by_ref_plan[pl["ref"]].append(pi)
    claimed_refs = {pl["ref"] for pl in ref_plan.values() if pl["ref"]}
    for ref_raw, pis in by_ref_plan.items():
        if len(pis) <= 1:
            continue
        # A second, independent region read breaks ties between two
        # direct reads (e.g. a stem misread as a rotated designator).
        pis.sort(key=lambda pi: (ref_plan[pi]["src"],
                                 region_pairs.get(pi, (None,))[0] != ref_raw, pi))
        for pi in pis[1:]:
            pl = ref_plan[pi]
            orig = pl["orig"]
            if orig and orig != ref_raw and orig not in claimed_refs:
                pl["ref"] = orig
                pl["extra"] = [e for e in pl["extra"] if e != "region_repaired_ref"]
                claimed_refs.add(orig)

    # Preserve the winner chosen above even when the weaker proposal
    # happens to precede the printed reference in scan order.
    preferred = {ref: indices[0] for ref, indices in by_ref_plan.items()}
    suffixes = Counter()
    for pi, part in enumerate(all_parts):
        flags: list[str] = []
        rp = region_pairs.get(pi)
        region_ref = rp[0] if rp and REF_RE.fullmatch(rp[0]) else None
        region_val = rp[1] if rp else None
        assigned_val = val_pool[assigned_val_idx[pi]]["text"] if pi in assigned_val_idx else ""

        def _weak_val(v: str) -> bool:
            return (not v) or len(v) <= 1 or re.fullmatch(r"[\W_]+", v) is not None

        pl = ref_plan[pi]
        flags.extend(pl["extra"])
        if pl["ref"]:
            ref = pl["ref"]
            if preferred.get(ref, pi) != pi:
                suffixes[ref] += 1
                ref = f"{ref}_DUP{1 + suffixes[ref]}"
                flags.append("duplicate_ref")
            status = "dnp" if part["dnp"] else "ok"
        else:
            anon_counter += 1
            ref = f"ANON_{anon_counter}"
            status = "dnp_anonymous" if part["dnp"] else "anonymous"
            flags.append("hidden_ref")

        value = assigned_val
        if region_val and (_weak_val(value) or region_ref == ref or ref.startswith(region_ref or "")):
            value = region_val
        value = normalize_si_value(value)
        if part["dnp"]:
            flags.append("dnp_crossed")

        if part["kind_path"] == "body":
            # Assign pin identities on closed body stems. Merge duplicate contact detections
            # on the same stem (same side of core, <= 0.5*char_h) so one physical stem yields
            # at most one pin contact, and validate pin numbers (reject values / designators).
            core = part["box"]
            ccx, ccy = (core[0] + core[2]) / 2.0, (core[1] + core[3]) / 2.0
            emitted: list[tuple[float, float, str]] = []
            dedup_tol = 0.5 * scale.char_h
            rows: list[dict[str, Any]] = []
            for si, stem in enumerate(part["stems"]):
                sx, sy = float(stem["xy"][0]), float(stem["xy"][1])
                dx, dy = sx - ccx, sy - ccy
                side = ("R" if dx >= 0 else "L") if abs(dx) >= abs(dy) else ("B" if dy >= 0 else "T")
                if any(es == side and hypot(sx - ex, sy - ey) <= dedup_tol for ex, ey, es in emitted):
                    continue
                emitted.append((sx, sy, side))
                ptxt = stem.get("pin_text")
                ok = stem.get("sequence_verified") or body_pin_ok(ptxt)
                rows.append({
                    "si": si, "stem": stem, "sx": sx, "sy": sy,
                    "ptxt": ptxt if ok else None,
                    "pin_id": ptxt if ok else f"P{si + 1}",
                    "role": "printed_pin" if ok else "unprinted_pin",
                    "dup": False,
                })
            counts: Counter[str] = Counter()
            # Wire-connected stems ALWAYS claim the plain pin number before unconnected
            # phantom/dangling stems on the same body (preserving original order within each
            # tier after preferring exterior, sequence-supported contacts).
            def pin_rank(row):
                stem = row["stem"]
                interior = core[0] < row["sx"] < core[2] and core[1] < row["sy"] < core[3]
                return (stem.get("wire_group") is None, interior,
                        not stem.get("sequence_verified"), row["si"])

            for row in sorted(rows, key=pin_rank):
                base = row["pin_id"]
                counts[base] += 1
                if counts[base] > 1:
                    row["pin_id"] = f"{base}_dup{counts[base]}"
                    row["dup"] = True
            for row in rows:
                if row["role"] == "unprinted_pin" and "unprinted_pin_order" not in flags:
                    flags.append("unprinted_pin_order")
                if row["dup"] and "duplicate_pin" not in flags:
                    flags.append("duplicate_pin")
                terminals.append({
                    "ref": ref,
                    "pin": row["pin_id"],
                    "role": row["role"],
                    "xy": [row["sx"], row["sy"]],
                    "group": row["stem"]["wire_group"],
                    "evidence": "body_edge",
                })
        else:
            if part["category"] == "discrete_2pin" and any(t["role"] != "printed_pin" for t in part["terminals"]):
                flags.append("unprinted_pin_order")
            for term in part["terminals"]:
                terminals.append({
                    "ref": ref,
                    "pin": term["pin"],
                    "role": term["role"],
                    "xy": [float(term["xy"][0]), float(term["xy"][1])],
                    "group": term["group"],
                    "evidence": term["evidence"],
                })

        components.append({
            "ref": ref,
            "value": value,
            "category": part["category"],
            "status": status,
            "center": [round(float(part["center"][0]), 2), round(float(part["center"][1]), 2)],
            "box": part["box"],
            "flags": sorted(set(flags)),
        })
        for fl_code in sorted(set(flags)):
            review_flags.append({
                "code": fl_code,
                "target": ref,
                "detail": f"Auto-detected {part['category']} ({status}) value='{value}'",
            })

    reads = {c["ref"]:ref_plan[i]["orig"] for i,c in enumerate(components)}
    combine_units(components, terminals, review_flags, text_entries, reads)
    from identity import orient_discretes, split_arrays, join_fragments
    join_fragments(components,terminals,text_entries,scale.char_h,used_text_indices, reader, image, batch_size)
    from repeated_evidence import recover_rows, reconcile_frames, read_collapsed
    from repeated_evidence import reconcile_duplicates, reject_internal_marks
    reject_internal_marks(wires, components, terminals, review_flags, scale.char_h)
    reconcile_duplicates(gray, components, terminals, review_flags, scale.char_h)
    recover_rows(gray, components, terminals, wires, scale.char_h)
    read_collapsed(reader, image, components, terminals, wires, scale.char_h, batch_size)
    reconcile_frames(framed_entries, text_entries, scale.char_h, net_name_ok)
    from lead_captions import bank_direction
    bank_direction(components,terminals)
    orient_discretes(gray,components,terminals,scale)
    split_arrays(components,terminals,text_entries,scale.char_h,reader,image,batch_size)
    if not front.get("dense_leads"):
        from passive_recovery import recover_plates
        recover_plates(gray,scale,components,terminals,text_entries,wires,supply_tips,used_text_indices)

    if not front.get("dense_leads") and not front.get("terminal_rows"):
        from orphan_parts import recover
        recover(front, dict(components=components, terminals=terminals, all_texts=text_entries,
                            supply_tips=supply_tips, used_text_indices=used_text_indices,
                            review_flags=review_flags), reader, image, batch_size)

    from repeated_evidence import complete_value_tokens
    complete_value_tokens(dict(components=components, terminals=terminals, all_texts=text_entries,
                               used_text_indices=used_text_indices), scale.char_h)

    # Collect remaining unused text boxes as candidate local/power net labels
    label_candidates = [
        tb for tb in text_entries
        if tb["text"] and tb.get("idx") not in used_text_indices
    ]

    # Rescue-adoption confidence gate: a fragmented rescue read claims dozens of
    # anonymous / duplicate / lowercase-misread "components" for a handful of printed
    # designators. Adopt the gray rescue only when a coherent share of its components
    # carries a clean unique uppercase designator and anonymity stays bounded;
    # otherwise keep the (collapsed) color read instead of flooding false claims.
    if fallback_used:
        n = len(components) or 1
        refs = [c["ref"] or "" for c in components]
        upper = {r for r in refs if r[:1].isupper() and REF_RE.fullmatch(r) and "_DUP" not in r}
        anon = sum(r.startswith("ANON_") for r in refs)
        if len(upper) / n < 0.20 or anon / n > 0.65:
            return _read_once(orig_image, orig_front, adapter, batch_size=batch_size,
                              ocr_adapter=ocr_adapter, region_check=region_check,
                              gray_fallback=None, audit=audit)

    # Fusion-dominated read: a single mega-body (>=30 stems) on a page with almost no
    # other devices is a wire-fusion artifact; its whole stem web sits in one wire group
    # and would claim C(n,2) phantom net pairs. Keep its terminals as endpoint evidence
    # but withhold net-membership (pair) claims.
    if fused_web:
        fused_refs = {components[pi]["ref"] for pi, part in enumerate(all_parts)
                      if part["kind_path"] == "body" and len(part["stems"]) >= 30}
        for t in terminals:
            if t["ref"] in fused_refs:
                t["no_net"] = True

    result = {
        "components": components,
        "terminals": terminals,
        "framed_labels": framed_entries,
        "supply_tips": supply_tips,
        "supply_boxes": supply_boxes,
        "label_candidates": label_candidates,
        "all_texts": text_entries, "free_labels": free_labels, "direct_captions":direct_labels,
        "used_text_indices": used_text_indices,
        "review_flags": review_flags,
        "gray_fallback_used": fallback_used,
        "front": front,
    }


    if _allow_multiscale and not fallback_used and front.get("layer_mode"):
        from local_review import recover_cluster
        return recover_cluster(image, result, adapter, ocr_adapter, batch_size, region_check)
    return result

