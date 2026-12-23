"""Recover separated passive plates from aligned strokes and nearby lettering."""

from math import hypot
import re

import cv2
import numpy as np


def plate_pairs(gray, scale):
    ch = scale.char_h
    stroke = scale.stroke_w
    ink = (gray < scale.bg_level - max(30, 2.5 * scale.bg_mad)).astype(np.uint8)
    kernel = np.ones((1, max(scale.px(5), round(1.4 * ch)) | 1), np.uint8)
    for trans in (False, True):
        m = ink.T if trans else ink
        bars = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        stats = cv2.connectedComponentsWithStats(bars)[2][1:]
        rows = sorted(
            (int(y + h // 2), int(x + w // 2), int(w), int(h))
            for x, y, w, h, n in stats
            if 1.45 * ch < w < 5.5 * ch and 0.65 * stroke < h < 0.65 * ch
        )
        for j, (a, x, width, h) in enumerate(rows):
            for b, u, length, k in rows[j + 1 :]:
                if b - a > 1.6 * ch:
                    break
                if b - a < max(0.23 * ch, (h + k) * 0.5 + 1) or abs(x - u) > 0.15 * ch:
                    continue
                if abs(width - length) > 0.12 * width or abs(h - k) > 0.18 * ch:
                    continue
                mid = (a + b) // 2
                col = (x + u) // 2
                tol = max(1, round(stroke))
                if m[mid, col - tol : col + tol + 1].any():
                    continue
                straight = m[:, col - tol : col + tol + 1].any(1)
                n = max(scale.px(4), round(0.85 * ch))
                if (
                    a < n
                    or b + n >= len(straight)
                    or not (straight[a - n : a].all() and straight[b : b + n].all())
                ):
                    continue
                yield ((mid, col) if trans else (col, mid)), int(not trans), width


def recover_plates(gray, scale, parts, terms, texts, wires, tips, used):
    from dual_discovery import SUPPLY_RE, box_center, box_distance
    from topology_solver import _attach_point_to_wire

    ch = scale.char_h
    refs = {c["ref"] for c in parts}
    candidates = [
        t
        for t in texts
        if t.get("valid_json")
        and re.fullmatch(r"C\d+[A-Za-z]?", t.get("text") or "", re.I)
        and t["text"] not in refs
    ]
    if not candidates:
        return
    for center, axis, width in plate_pairs(gray, scale):
        x, y = center
        if any(hypot(x - c["center"][0], y - c["center"][1]) < 1.1 * ch for c in parts):
            continue
        possible = []
        for t in candidates:
            if t["text"] in refs:
                continue
            mid = box_center(t["box"])
            across = abs(mid[1 - axis] - center[1 - axis])
            along = abs(mid[axis] - center[axis])
            if along < 1.65 * ch and across < width / 2 + 3.5 * ch:
                possible.append((along + 0.4 * across, t))
        if not possible:
            continue
        _, rt = min(possible, key=lambda x: x[0])
        # A wire end or a perpendicular through-trace supplies the lead length.
        contacts = []
        for seg, g in zip(wires["segments"], wires["groups"]):
            l, t, r, b = map(int, seg)
            if l == r:
                q = (l, min(max(t, b), max(y, min(t, b))))
            elif t == b:
                q = (min(max(l, r), max(x, min(l, r))), t)
            else:
                continue
            along = q[axis] - center[axis]
            across = abs(q[1 - axis] - center[1 - axis])
            if 0.95 * ch < abs(along) < 4.7 * ch and across < 0.42 * ch:
                contacts.append((abs(along) + across, abs(along), g))
        length = min(contacts)[1] if contacts else None
        if length is None:
            continue
        observations = []
        for sign in (-1, 1):
            pt = list(center)
            pt[axis] += sign * length
            group = _attach_point_to_wire(*pt, wires, 0.48 * ch)
            captions = []
            if group is None:
                for token in texts:
                    s = token.get("text") or ""
                    if not SUPPLY_RE.fullmatch(s) or not token.get("valid_json"):
                        continue
                    tx, ty = box_center(token["box"])
                    along = sign * ((tx, ty)[axis] - pt[axis])
                    across = abs((tx, ty)[1 - axis] - pt[1 - axis])
                    if -0.35 * ch < along < 4.3 * ch and across < 3.4 * ch:
                        captions.append((hypot(along, across), s))
            observations.append((pt, group, min(captions)[1] if captions else None))
        if any(g is None and not s for _, g, s in observations):
            continue
        if observations[0][1] == observations[1][1]:
            continue
        ref = rt["text"]
        refs.add(ref)
        used.add(rt["idx"])
        near = [
            t
            for t in texts
            if re.fullmatch(r"\d+(?:[.,]\d+)?[pnuµm]F?", t.get("text") or "", re.I)
            and box_distance(rt["box"], t["box"]) < 1.2 * ch
        ]
        value = ""
        if near:
            val = min(near, key=lambda t: box_distance(t["box"], rt["box"]))
            value = val["text"]
            used.add(val["idx"])
        parts.append(
            dict(
                ref=ref,
                value=value,
                category="discrete_2pin",
                status="ok",
                center=[x, y],
                box=[x - width // 2, y - width // 2, x + width // 2, y + width // 2],
                flags=["unprinted_pin_order"],
            )
        )
        for pin, (pt, group, label) in enumerate(observations, 1):
            if group is None:
                group = -1 - len(terms)
                tips.append(
                    dict(
                        x=pt[0], y=pt[1], dir=[0, 0], symbol_box=pt + pt, group=group, rail_label=label
                    )
                )
            terms.append(
                dict(
                    ref=ref,
                    pin=str(pin),
                    role="inferred_order",
                    group=group,
                    xy=pt,
                    evidence="split_pair",
                )
            )
