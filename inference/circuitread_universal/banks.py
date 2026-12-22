"""Detect opposed rows of repeated leads from measured stroke geometry."""

from collections import Counter
import numpy as np
import cv2


def lines(ink, length, vertical):
    kernel = np.ones((1, int(length)), np.uint8)
    f = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel.T if vertical else kernel)
    stats = cv2.connectedComponentsWithStats(f, connectivity=8)[2]
    return [(x, y, x + w - 1, y + h - 1) for x, y, w, h, _ in stats[1:].tolist()]


def regular_rows(front):
    ink = front["strong_ink"].astype(np.uint8)
    scale = front["scale"]
    ch = scale.char_h
    stroke = max(1, round(scale.stroke_w))
    height, width = ink.shape
    bodies = []
    for transpose in [False, True]:
        m = ink.T.copy() if transpose else ink
        edges = sorted(lines(m, round(9 * ch) | 1, True))
        for i, (x, y, u, v) in enumerate(edges):
            left = (x + u) // 2
            if u - x > ch:
                continue
            for a, b, c, d in edges[i + 1 :]:
                right = (a + c) // 2
                if right - left > min(28 * ch, v - y):
                    break
                if right - left < 1.5 * ch or c - a > ch or max(abs(b - y), abs(d - v)) > ch:
                    continue
                pad = round(1.45 * ch)
                if left < pad or right + pad >= m.shape[1]:
                    continue
                # Two independent exterior runs must terminate at the same row.
                both = (m[y : v + 1, left - pad : left + 1].mean(1) > 0.86) & (
                    m[y : v + 1, right : right + pad + 1].mean(1) > 0.86
                )
                yy = np.flatnonzero(both) + y
                if len(yy) < 8:
                    continue
                centers = [
                    int(round(t.mean())) for t in np.split(yy, np.flatnonzero(np.diff(yy) > 1) + 1)
                ]
                if len(centers) < 8:
                    continue
                gaps = np.diff(centers)
                pitch = np.median(gaps)
                if (
                    pitch < 0.65 * ch
                    or max(abs(gaps - pitch)) > 0.22 * pitch
                    or centers[-1] - centers[0] < 0.78 * (v - y)
                ):
                    continue
                extensions = []
                for row in centers:
                    strip = m[row - stroke : row + stroke + 1].any(0)
                    ll = np.flatnonzero(~strip[:left])
                    rr = np.flatnonzero(~strip[right:])
                    extensions.append(
                        (
                            left - ll[-1] - 1 if len(ll) else left,
                            rr[0] - 1 if len(rr) else len(strip) - right - 1,
                        )
                    )
                ext = np.array(extensions)
                base = float(np.percentile(ext, 25))
                if not 1.45 * ch <= base <= 8 * ch:
                    continue
                if np.mean(abs(ext - base) < 0.35 * ch) < 0.4:
                    continue
                # Locate the center of the end marker on a repeated stroke.
                offsets = []
                for row, rr in zip(centers, ext):
                    for sign, edge, dist in [(-1, left, rr[0]), (1, right, rr[1])]:
                        if abs(dist - base) > 0.35 * ch:
                            continue
                        margin = round(min(0.33 * pitch, 0.58 * ch))
                        idx = edge + sign * np.arange(max(1, int(base) - margin), int(base) + margin)
                        if idx.min() < 0 or idx.max() >= m.shape[1]:
                            continue
                        region = m[row - margin : row + margin + 1, idx]
                        peak = region.sum(0)
                        if peak.max() >= 3 * stroke:
                            offsets.append(abs(np.mean(idx[peak >= peak.max() * 0.85]) - edge))
                length = round(np.median(offsets) if offsets else base)
                if left < length or right + length >= m.shape[1]:
                    continue

                def point(xx, yy):
                    return [int(yy), int(xx)] if transpose else [int(xx), int(yy)]

                def rect(x, y, u, v):
                    return point(x, y) + point(u, v)

                stems = []
                for row in centers:
                    for edge, sign in [(left, -1), (right, 1)]:
                        tip = edge + sign * length
                        side = (
                            ("top" if sign < 0 else "bottom")
                            if transpose
                            else ("left" if sign < 0 else "right")
                        )
                        lo, hi = sorted([edge + sign * (stroke + 1), tip])
                        top = max(0, row - round(0.88 * pitch))
                        bottom = row - stroke
                        mask = m[top:bottom, lo:hi]
                        yy, xx = np.where(mask)
                        box = None
                        if len(xx):
                            box = rect(
                                lo + xx.min(), top + yy.min(), lo + xx.max() + 1, top + yy.max() + 1
                            )
                        stems.append(
                            dict(
                                xy=point(tip, row),
                                side=side,
                                stem_len=length,
                                pin_box=box,
                                pin_box_candidates=[],
                                rotated=transpose,
                                wire_group=None,
                                pin_idx=-1,
                            )
                        )
                bodies.append(
                    dict(
                        box=rect(left, y, right, v),
                        center=point((left + right) / 2, (y + v) / 2),
                        stems=stems,
                        pitch=float(pitch),
                        transposed=transpose,
                    )
                )
                break
    return bodies


def match_banks(front):
    """Require regular lead rows to dominate the observed layout."""
    from dual_discovery import _attach_group

    banks = regular_rows(front)
    if len(banks) < 2:
        return
    stems = [s for b in banks for s in b["stems"]]
    if len(stems) < 0.45 * len(front["text_boxes"]):
        return
    ch = front["scale"].char_h
    wires = front["wires"]
    groups = {}
    for s in stems:
        g = _attach_group(s["xy"], wires, 0.6 * ch)
        s["wire_group"] = g
        if g is not None:
            groups.setdefault(g, []).append(s["xy"])
    if len(groups) < 2 or sum(map(len, groups.values())) < 0.08 * len(stems):
        return
    # A rail projecting past a set of parallel leads can end in a power
    # symbol. Only printed text along its outward axis may name that group.
    supply = []
    runs = {}
    for seg, g in zip(wires["segments"], wires["groups"]):
        if g in groups:
            runs.setdefault(g, []).extend([seg[:2], seg[2:]])
    for group, ends in runs.items():
        if len(groups[group]) < 2:
            continue
        contacts = np.asarray(groups[group])
        ends = np.asarray(ends)
        for axis in range(2):
            if np.ptp(contacts[:, axis]) < ch:
                continue
            for sign in (-1, 1):
                extreme = np.argmax(sign * ends[:, axis])
                x, y = map(int, ends[extreme])
                if sign * ends[extreme, axis] - np.max(sign * contacts[:, axis]) < 0.55 * ch:
                    continue
                dx, dy = (sign, 0) if axis == 0 else (0, sign)
                # Require a projecting line in the normal direction.
                if not any(
                    g == group
                    and abs(seg[axis] - seg[axis + 2]) > ch * 0.4
                    and abs(seg[1 - axis] - (x, y)[1 - axis]) < ch * 0.4
                    for seg, g in zip(wires["segments"], wires["groups"])
                ):
                    continue
                u, v = x + dx * 3 * ch, y + dy * 3 * ch
                supply.append(
                    dict(
                        x=x,
                        y=y,
                        dir=(dx, dy),
                        group=group,
                        symbol_box=[min(x, u) - ch, min(y, v) - ch, max(x, u) + ch, max(y, v) + ch],
                    )
                )
    # Isolate printed lead captions from the reference and value pools.
    keep = []
    for t in front["text_boxes"]:
        a, b, c, d = t["box"]
        x, y = (a + c) / 2, (b + d) / 2

        def inside(bank):
            l, i, r, j = bank["box"]
            margin = bank["stems"][0]["stem_len"] + ch * 0.45
            if bank["transposed"]:
                return l <= x <= r and i - margin <= y <= j + margin
            return l - margin <= x <= r + margin and i - ch * 0.5 <= y <= j

        if not any(inside(bank) for bank in banks):
            keep.append(t)
    return dict(front, terminal_rows=banks, regular_banks=True, rail_tips=supply, text_boxes=keep)


def sequence(stems, ink):
    """Vote for a printed alphabetic prefix and an integer progression."""
    import re

    for side in {s["side"] for s in stems}:
        axis = int(side in ("left", "right"))
        items = sorted((s for s in stems if s["side"] == side), key=lambda s: s["xy"][axis])
        votes = Counter()
        casing = Counter()
        relative = []
        for i, s in enumerate(items):
            m = re.fullmatch(r"([a-zA-Z]+)([0-9]+)", s.get("pin_text") or "")
            if m:
                casing[m[1]] += 1
                if len(m[1]) == 1 and s.get("pin_box") and axis:
                    x, y, u, v = s["pin_box"]
                    word = ink[y:v, x:u]
                    if word.size:
                        # Estimate the initial glyph height relative to the
                        # digits. A short x-height disambiguates letter case.
                        gap = np.where(~word.any(0))[0]
                        expected = (u - x) / len(m[0])
                        gap = gap[(gap > 0.48 * expected) & (gap < 1.45 * expected)]
                        if len(gap):
                            split = gap[np.argmin(abs(gap - expected))]
                            first = np.flatnonzero(word[:, :split].any(1))
                            rest = np.flatnonzero(word[:, split:].any(1))
                            if len(first) > 1 and len(rest) > 1:
                                relative.append((np.ptp(first) + 1) / (np.ptp(rest) + 1))
                for stride in (-2, -1, 1, 2):
                    votes[m[1].casefold(), stride, int(m[2]) - stride * i] += 1
        top = votes.most_common(2)
        if not top or top[0][1] < max(4, len(items) * 0.5) or (len(top) > 1 and top[1][1] == top[0][1]):
            continue
        prefix, stride, start = top[0][0]
        prefix = max((v for v in casing if v.casefold() == prefix), key=casing.get)
        if len(relative) >= 4 and np.median(relative) < 0.87:
            prefix = prefix.lower()
        if min(start, start + stride * (len(items) - 1)) < 0:
            continue
        for i, t in enumerate(items):
            t.update(pin_text=prefix + str(start + stride * i), pin_valid=True, sequence_verified=True)


def connected_rows(front, bodies, supplies):
    """Require uninterrupted ink between opposed leads and an exterior rail.

    Some drawings explicitly run a conductor through a connector. An
    ordinary row has a visible break between the interior pin strokes.
    Never connect it just because the two leads are collinear.
    """
    scale = front["scale"]
    ch = scale.char_h
    r = max(1, round(scale.stroke_w))
    ink = front["gray"] < scale.bg_level - max(30, 2.5 * scale.bg_mad)
    for body in bodies:
        transpose = body["transposed"]
        m = ink.T if transpose else ink
        stems = body["stems"]
        pairs = list(zip(stems[::2], stems[1::2]))
        if not pairs:
            continue
        xy = lambda t: t["xy"][::-1] if transpose else t["xy"]
        rows = []
        for a, b in pairs:
            x, y = xy(a)
            u, v = xy(b)
            if y != v or u <= x:
                continue
            band = m[max(0, y - r) : y + r + 1].any(0)
            if not band[x : u + 1].all():
                continue
            # Follow the line beyond either lead until the first ink gap.
            for direction, tip in ((1, u), (-1, x)):
                idx = tip + direction * np.arange(round(13 * ch))
                idx = idx[(idx >= 0) & (idx < len(band))]
                stop = np.flatnonzero(~band[idx])
                if len(stop) and stop[0] > 1.3 * ch:
                    rows.append((int(idx[stop[0] - 1]), int(y), a, b))
        if not 1 < len(rows) < len(pairs):
            continue
        for st in sorted(supplies, key=lambda t: bool(t.get("rail_label"))):
            x, y = (st["y"], st["x"]) if transpose else (st["x"], st["y"])
            options = []
            for end, row, a, b in rows:
                if abs(end - x) > 0.55 * ch or abs(y - row) > 12 * ch:
                    continue
                lo, hi = sorted((row, y))
                if m[lo : hi + 1, max(0, x - r) : x + r + 1].any(1).mean() > 0.98:
                    options.append((a, b))
            if len(options) >= 2:
                for a, b in options:
                    a["wire_group"] = b["wire_group"] = st["group"]


def rail_captions(reader, image, tips, texts, ch, batch, supply):
    """Widen a clipped sign on an otherwise readable voltage caption."""
    jobs = []
    for t in tips:
        dx, dy = t["dir"]
        choices = []
        for tb in texts:
            s = tb.get("text")
            if not s or not supply.fullmatch(s):
                continue
            a, b, c, d = tb["box"]
            px = (a + c) / 2 - t["x"]
            py = (b + d) / 2 - t["y"]
            along = px * dx + py * dy
            across = abs(px * dy - py * dx)
            if 0.25 * ch < along < 7 * ch and across < 2.2 * ch:
                choices.append((across + 0.2 * along, tb))
        if not choices:
            continue
        tb = min(choices, key=lambda row: row[0])[1]
        s = tb["text"]
        t["rail_label"] = s
        if s[0].isdigit() and not tb.get("rotated"):
            a, b, c, d = tb["box"]
            crop = image.crop(
                (
                    max(0, round(a - 1.7 * ch)),
                    max(0, b - 4),
                    min(image.width, c + 6),
                    min(image.height, d + 4),
                )
            )
            jobs.append((t, crop, s))
    if jobs:
        for (t, _, s), res in zip(jobs, reader.ocr_crops([j[1] for j in jobs], batch_size=batch)):
            if res["valid_json"] and res["text"] in ("-" + s, "+" + s):
                t["rail_label"] = res["text"]


def inline_headers(front):
    """Find wire bundles with repeated rectangular contact marks at both ends.

    When symbols have no outline, a run can include the terminal stroke
    on each end. Estimate the lead length from the projecting end. Require
    a regular pitch and independent pin captions on both sides.
    """
    ch = front["scale"].char_h
    ink = front["strong_ink"].astype(np.uint8)
    bodies = []
    next_group = -1
    for turned in (False, True):
        m = ink.T.copy() if turned else ink
        runs = lines(m, round(8 * ch) | 1, False)
        if len(runs) > 2000:
            continue
        bands = []
        for x, y, u, v in sorted(runs):
            if v - y > 0.35 * ch or u - x < 8 * ch:
                continue
            active = None
            for band in reversed(bands):
                if x - band[0][0] > 0.25 * ch:
                    break
                if abs(u - band[0][2]) < 0.25 * ch:
                    active = band
                    break
            if active is None:
                active = []
                bands.append(active)
            active.append((x, (y + v) // 2, u))
        for band in bands:
            if not 5 <= len(band) <= 96:
                continue
            rows = sorted(y for _, y, _ in band)
            pitch = np.median(np.diff(rows))
            if not 1.1 * ch < pitch < 5 * ch or np.max(abs(np.diff(rows) - pitch)) > 0.16 * pitch:
                continue
            left = max(p[0] for p in band)
            right = min(p[2] for p in band)
            radius = max(2, round(0.19 * ch))
            if rows[0] < 2 * ch or rows[-1] + radius >= m.shape[0]:
                continue
            profile = np.median(
                [m[y - radius : y + radius + 1, left : right + 1].sum(0) for y in rows], axis=0
            )
            peaks = np.flatnonzero(profile >= max(2, np.median(profile) * 1.55))
            markers = [
                a
                for a in np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
                if 0.5 * ch < len(a) < 1.5 * ch
            ]
            if len(markers) < 2:
                continue
            start, stop = markers[0], markers[-1]
            gaps = (start[0], len(profile) - 1 - stop[-1])
            if min(gaps) > 0.24 * ch or not 1.3 * ch < max(gaps) < 6 * ch:
                continue
            direction = 1 if gaps[0] < gaps[1] else -1
            centers = [round(left + float(t.mean())) for t in (start, stop)]
            length = right - centers[1] if direction > 0 else centers[0] - left
            if centers[1] - centers[0] < 3 * length:
                continue

            def point(a, b):
                return [int(b), int(a)] if turned else [int(a), int(b)]

            pair = []
            for center in centers:
                tip = center + length * direction
                a, b = sorted(
                    [center + direction * round(0.55 * ch), tip - direction * round(0.21 * ch)]
                )
                stems = []
                for j, y in enumerate(rows):
                    t = y - round(min(0.84 * pitch, 1.45 * ch))
                    z = y - round(0.15 * ch)
                    yy, xx = np.where(m[t:z, a:b])
                    box = None
                    if len(xx) > ch and np.ptp(xx) < 1.9 * ch:
                        box = point(a + xx.min(), t + yy.min()) + point(
                            a + xx.max() + 1, t + yy.max() + 1
                        )
                    side = (
                        ("bottom" if turned else "right")
                        if direction > 0
                        else ("top" if turned else "left")
                    )
                    stems.append(
                        dict(
                            xy=point(tip, y),
                            side=side,
                            stem_len=length,
                            pin_box=box,
                            rotated=turned,
                            pin_box_candidates=[],
                            wire_group=next_group - j,
                            pin_idx=-1,
                        )
                    )
                if sum(t["pin_box"] is not None for t in stems) < 0.7 * len(rows):
                    break
                r = round(0.5 * ch)
                pair.append(
                    dict(
                        box=point(center - r, rows[0] - r) + point(center + r, rows[-1] + r),
                        center=point(center, np.median(rows)),
                        stems=stems,
                    )
                )
            if len(pair) == 2:
                bodies.extend(pair)
                next_group -= len(rows)
    if 2 <= len(bodies) <= 32:
        return dict(front, terminal_rows=bodies, inline_headers=True)
