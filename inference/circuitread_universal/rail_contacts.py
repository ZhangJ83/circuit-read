"""Rail cues from visible strokes. A repeated caption alone cannot supply a sign."""

from collections import Counter, defaultdict
from math import hypot
import numpy as np
import cv2


def read_sign(ink, box, ch):
    l, t, r, b = map(int, box)
    x = max(0, l - round(1.6 * ch))
    y = max(0, t - round(0.25 * ch))
    patch = ink[y : b + round(0.25 * ch), x : l + round(0.12 * ch)].astype(np.uint8)
    if not patch.size:
        return
    n, labels, stats, centers = cv2.connectedComponentsWithStats(patch)
    options = []
    for i in range(1, n):
        a, v, w, h, area = stats[i]
        px, py = centers[i]
        if not 0.45 * ch < w < 1.32 * ch or abs(y + py - (t + b) / 2) > 0.28 * ch:
            continue
        if a == 0 or a + w >= patch.shape[1] or l - x - a - w > 0.65 * ch:
            continue
        mark = labels[v : v + h, a : a + w] == i
        if mark.sum(1).max() < 0.8 * w:
            continue
        if h < 0.31 * w and area > 0.62 * w * h:
            options.append("-")
        elif 0.65 * w < h < 1.45 * w and mark.sum(0).max() > 0.8 * h and area < 0.65 * w * h:
            options.append("+")
    if len(options) == 1:
        return options[0]


def restore_signs(front, tips, texts):
    ch = front["scale"].char_h
    counts = Counter(t.get("rail_label") for t in tips)
    counts.update(t.get("text") for t in texts if t.get("valid_json"))
    for tip in tips:
        s = tip.get("rail_label")
        if not s or not s[0].isdigit() or not (counts["-" + s] or counts["+" + s]):
            continue
        options = []
        for tb in texts:
            if tb.get("text") != s:
                continue
            l, t, r, b = tb["box"]
            if r - l <= b - t:
                continue
            dist = hypot((l + r) / 2 - tip["x"], (t + b) / 2 - tip["y"])
            if dist < 6 * ch:
                options.append((dist, tb))
        if options:
            token = min(options, key=lambda q: q[0])[1]
            sign = read_sign(front["strong_ink"], token["box"], ch)
            if sign and counts[sign + s]:
                tip["rail_label"] = sign + s
                token["text"] = sign + s


def recover_contacts(front, discovered):
    tips = discovered["supply_tips"]
    texts = discovered["all_texts"]
    split_supplies(tips, texts, discovered["used_text_indices"], front["scale"].char_h)
    restore_signs(front, tips, texts)
    reserve_symbols(tips, texts, discovered["used_text_indices"])
    tips.extend(list(triangle_stems(front, discovered)))


def triangle_stems(front, discovered):
    """Trace a ground caption back through a tapering bar to a wire.

    Look in all four orientations. A shaft must be continuous up to the
    base. An unmarked orthogonal crossing cannot connect to the shaft.
    """
    import re

    scale = front["scale"]
    ch = scale.char_h
    ink = front["strong_ink"]
    wires = front["wires"]
    radius = max(1, round(0.7 * scale.stroke_w))
    labels = [
        t
        for t in discovered["all_texts"]
        if t.get("valid_json")
        and re.fullmatch(r"[A-Za-z]*GND[A-Za-z0-9_]*", t.get("text") or "", re.I)
        and t["idx"] not in discovered["used_text_indices"]
    ]
    if not labels or not wires["segments"]:
        return
    ends = np.asarray(wires["segments"], dtype=int).reshape(-1, 2, 2)
    occupied = {
        s["group"] for s in discovered["supply_tips"] if s.get("rail_label") or s.get("symbol_net")
    }
    for axis in [1, 0]:
        for sign in [1, -1]:
            m = (ink if axis else ink.T)[::sign]
            H, W = m.shape

            def transform(x, y):
                if sign < 0:
                    y = H - 1 - y
                return [x, y] if axis else [y, x]

            horizontal = ends[:, :, 1 - axis]
            vertical = ends[:, :, axis] if sign > 0 else H - 1 - ends[:, :, axis]
            upright = np.abs(horizontal[:, 0] - horizontal[:, 1]) <= radius
            for token in labels:
                a, b, u, v = token["box"]
                if not axis:
                    a, b, u, v = b, a, v, u
                if sign < 0:
                    b, v = H - 1 - v, H - 1 - b
                # The caption can sit below the apex or beside it.
                x0 = max(0, int(a - 3 * ch))
                x1 = min(W, int(u + 3 * ch))
                y0 = max(0, int(b - 3.5 * ch))
                y1 = min(H, int(v + 0.75 * ch))
                if x1 <= x0 or y1 <= y0:
                    continue
                roi = m[y0:y1, x0:x1].astype(np.uint8)
                # Odd kernels preserve the centerline under opening,
                # including when the estimated text size rounds to even.
                bars = cv2.morphologyEx(
                    roi, cv2.MORPH_OPEN, np.ones((1, max(3, round(1.1 * ch) | 1)), np.uint8)
                )
                for l, t, width, h, _ in cv2.connectedComponentsWithStats(bars)[2][1:]:
                    if not 1.1 * ch < width < 3 * ch or h > 0.38 * ch:
                        continue
                    x = int(x0 + l + width // 2)
                    y = int(y0 + t + h // 2)
                    r = int(width // 2)
                    if y + r >= H or y < ch or x - r < radius or x + r + radius >= W:
                        continue
                    if abs(x - (a + u) * 0.5) > 0.8 * ch and not (
                        b - 0.7 * ch < y < v and min(abs(a - x), abs(u - x)) < 1.7 * ch
                    ):
                        continue
                    # Two convergent edges plus a hollow interior. Reject
                    # isolated underlines, filled pointers and text.
                    yy = np.arange(round(0.23 * r), round(0.94 * r) + 1)
                    if len(yy) < 3:
                        continue
                    offsets = np.arange(-radius, radius + 1)
                    if any(
                        m[y + yy[:, None], x + s * (r - yy[:, None]) + offsets].any(1).mean() < 0.8
                        for s in (-1, 1)
                    ):
                        continue
                    if m[y + round(0.3 * r) : y + round(0.57 * r), x].any():
                        continue
                    lo = max(0, y - round(9 * ch))
                    occupied_pixels = m[lo : y + 1, x - radius : x + radius + 1].any(1)
                    gaps = np.flatnonzero(~occupied_pixels)
                    start = lo + int(gaps[-1]) + 1 if len(gaps) else lo
                    if y - start < 0.5 * ch:
                        continue
                    matches = np.where(
                        upright
                        & (np.max(abs(horizontal - x), axis=1) <= radius + 1)
                        & (vertical.min(1) <= y)
                        & (vertical.max(1) >= start)
                        & (np.ptp(vertical, axis=1) > 0.28 * ch)
                    )[0]
                    if not len(matches):
                        continue
                    j = max(matches, key=lambda j: vertical[j].max())
                    if y - vertical[j].max() > 2 * ch:
                        continue
                    group = wires["groups"][j]
                    if group in occupied:
                        continue
                    px, py = transform(x, y)
                    if any(
                        l <= px <= r and t <= py <= bot
                        for l, t, r, bot in (c["box"] for c in discovered["components"])
                    ):
                        continue
                    occupied.add(group)
                    yield dict(
                        x=px,
                        y=py,
                        group=group,
                        dir=([0, sign] if axis else [sign, 0]),
                        symbol_box=[px - r, py - r, px + r, py + r],
                        rail_label=token["text"],
                        symbol_net=token["text"],
                        traced_triangle=True,
                    )


def reserve_symbols(tips, texts, used):
    """A stem or arrow mistaken for text should not rename its own rail."""
    for tip in tips:
        if not tip.get("rail_label") or tip.get("traced_triangle"):
            continue
        a, b, u, v = tip["symbol_box"]
        for t in texts:
            if not t.get("text") or t["text"] == tip["rail_label"]:
                continue
            l, top, r, bot = t["box"]
            overlap = max(0, min(r, u) - max(l, a)) * max(0, min(bot, v) - max(top, b))
            if overlap > 0.7 * (r - l) * (bot - top):
                used.add(t["idx"])


def split_supplies(tips, texts, used, ch):
    """Two signed rail strings in a single crop above distinct aligned arrows."""
    import re
    from dual_discovery import SUPPLY_RE

    for token in texts:
        if not token.get("valid_json") or not token.get("text"):
            continue
        s = "".join(token["text"].split())
        labels = re.findall(r"[+-][^+-]+", s)
        if len(labels) != 2 or s != "".join(labels) or labels[0] == labels[1]:
            continue
        if not all(SUPPLY_RE.fullmatch(q) for q in labels):
            continue
        a, b, u, v = token["box"]
        if u - a < 3 * ch or v - b > 2 * ch:
            continue
        options = sorted(
            (
                p
                for p in tips
                if p["dir"][0] == 0
                and p["dir"][1]
                and a < p["x"] < u
                and 0.65 * ch < ((b + v) / 2 - p["y"]) * p["dir"][1] < 5 * ch
            ),
            key=lambda p: p["x"],
        )
        if len(options) != 2:
            continue
        p, q = options
        if p["group"] == q["group"] or p["dir"] != q["dir"] or abs(p["y"] - q["y"]) > 0.6 * ch:
            continue
        boundary = a + (u - a) * len(labels[0]) / len(s)
        if not p["x"] < boundary < q["x"] or q["x"] - p["x"] < ch:
            continue
        if any(z.get("rail_label") or z.get("symbol_net") for z in options):
            continue
        used.add(token["idx"])
        for z, label in zip(options, labels):
            z["rail_label"] = label
