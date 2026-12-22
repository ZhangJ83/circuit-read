"""Recover dense outlines whose pins touch labels with no intervening wire."""

import cv2
import numpy as np


def tip_votes(front):
    from instance_solver import predictions

    p = predictions(front)
    if p is None:
        return np.empty((0, 5))
    _, _, stats, centers = cv2.connectedComponentsWithStats((p[5] > 0.45).astype("uint8"))
    if len(centers) > 4096:
        return np.empty((0, 5))
    xy = np.rint(centers[1:]).astype(int)
    x, y = xy.T
    return np.column_stack((xy, p[5, y, x], xy + p[6:8, y, x].T))


def _side(mask, edge, sign, start, end, transpose, ch, stroke):
    length = round(10 * ch)
    length = min(length, mask.shape[1] - edge if sign > 0 else edge + 1)
    if length < 2 * ch:
        return []
    region = mask[start : end + 1, edge + sign * np.arange(length)]
    if region.shape[0] < 6 * ch:
        return []
    # Locate long outward strokes sharing a common edge and pitch.
    run = region[:, round(0.32 * ch) : round(1.5 * ch)]
    yy = np.flatnonzero(run.mean(1) > 0.9)
    if not len(yy):
        return []
    rows = [
        round(r.mean()) for r in np.split(yy, np.where(np.diff(yy) > 1)[0] + 1) if len(r) < 0.52 * ch
    ]
    if len(rows) < 6:
        return []
    gaps = np.diff(rows)
    pitch = np.median(gaps)
    if not 0.7 * ch < pitch < 5 * ch or np.max(abs(gaps - pitch)) > 0.25 * pitch:
        return []
    if rows[-1] - rows[0] < 0.65 * (end - start):
        return []
    lengths = []
    for row in rows:
        strip = region[max(0, row - stroke) : row + stroke + 1].any(0)
        gaps = np.flatnonzero(~strip[stroke:])
        lengths.append(int(stroke + gaps[0]) if len(gaps) else length)
    # Repeated pin lengths may alternate when adjacent labels are staggered.
    lengths = np.array(lengths)
    support = np.abs(lengths[:, None] - lengths[None, :]) < 0.35 * ch
    modes = lengths[
        (support.sum(1) >= max(3, len(rows) * 0.2)) & (lengths < length) & (lengths > 1.5 * ch)
    ]
    if not len(modes):
        return []

    def point(a, b):
        return [int(b), int(a)] if transpose else [int(a), int(b)]

    side = (("top", "bottom") if transpose else ("left", "right"))[int(sign > 0)]
    result = []
    for row, size in zip(rows, lengths):
        near = modes[abs(modes - size) < 0.35 * ch]
        size = round(np.median(near if len(near) else modes) - 0.24 * ch)
        pos = row + start
        tip = edge + sign * size
        lo, hi = sorted((edge + sign * (stroke + 1), tip))
        # Pin captions lie along the stem, just above it in reading order.
        top = max(0, pos - round(0.86 * pitch))
        bottom = pos - stroke
        yy, xx = np.where(mask[top:bottom, lo:hi])
        box = None
        if len(xx):
            box = point(lo + xx.min(), top + yy.min()) + point(lo + xx.max() + 1, top + yy.max() + 1)
        result.append(
            dict(
                xy=point(tip, pos),
                side=side,
                stem_len=size,
                pin_box=box,
                pin_box_candidates=[],
                rotated=transpose,
                wire_group=None,
                pin_idx=-1,
            )
        )
    return result


def outlines(gray, scale, peaks):
    ch = scale.char_h
    stroke = max(1, round(scale.stroke_w))
    ink = (gray < scale.bg_level - max(27, 2.5 * scale.bg_mad)).astype(np.uint8)
    bodies = []
    contours = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) < 7 * ch or min(w, h) < 1.35 * ch or w * h > 0.5 * ink.size:
            continue
        if cv2.contourArea(contour) < 0.82 * w * h:
            continue
        u, v = x + w - 1, y + h - 1
        if any(np.max(abs(np.subtract(b["box"], [x, y, u, v]))) < 0.6 * ch for b in bodies):
            continue
        votes = peaks[
            (peaks[:, 3] > x - 2 * ch)
            & (peaks[:, 3] < u + 2 * ch)
            & (peaks[:, 4] > y - 2 * ch)
            & (peaks[:, 4] < v + 2 * ch)
        ]
        if len(votes) < 3:
            continue
        stems = []
        for edge, sign, lo, hi, trans in (
            (x, -1, y, v, False),
            (u, 1, y, v, False),
            (y, -1, x, u, True),
            (v, 1, x, u, True),
        ):
            stems.extend(_side(ink.T if trans else ink, edge, sign, lo, hi, trans, ch, stroke))
        if len(stems) < 8:
            continue
        coords = np.asarray([t["xy"] for t in stems])
        supported = np.min(np.linalg.norm(coords[:, None] - votes[None, :, :2], axis=2), axis=1)
        if np.count_nonzero(supported < 1.6 * ch) < max(3, 0.07 * len(stems)):
            continue
        bodies.append(dict(box=[x, y, u, v], center=[(x + u) / 2, (y + v) / 2], stems=stems))
    return bodies


def frames(gray, scale):
    """Find label interiors with a tapered end and a straight caption band."""
    ch = scale.char_h
    ink = (gray < scale.bg_level - max(27, 2.5 * scale.bg_mad)).astype(np.uint8)
    out = []
    for contour in cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        small, big = sorted((w, h))
        if not (1.15 * ch < small < 2.8 * ch and 1.7 * small < big < 20 * ch):
            continue
        if not 0.63 * w * h < cv2.contourArea(contour) < 0.985 * w * h:
            continue
        trans = h > w
        region = ink.T if trans else ink
        left, top = (y, x) if trans else (x, y)
        mid = top + small // 2
        points = contour.reshape(-1, 2)[:, ::-1] if trans else contour.reshape(-1, 2)
        for sign, edge in ((1, left), (-1, left + big - 1)):
            # Tip at the narrow end. Require both sloping shoulders.
            col = sign * (points[:, 0] - edge)
            ends = points[col <= 0.14 * small, 1]
            if not len(ends) or np.max(np.abs(ends - mid)) > 0.34 * small:
                continue
            idx = edge - sign * np.arange(1, round(2 * ch))
            if min(idx) < 0 or max(idx) >= region.shape[1]:
                continue
            run = region[mid - 2 : mid + 3, idx].any(0)
            if run[: round(0.55 * ch)].mean() < 0.72:
                continue
            a, b = left + 3, left + big - 3
            if sign > 0:
                a += round(0.39 * small)
            else:
                b -= round(0.39 * small)
            if b - a < ch:
                continue

            def point(a, b):
                return [int(b), int(a)] if trans else [int(a), int(b)]

            box = point(a, top + 2) + point(b, top + small - 2)
            out.append(
                dict(
                    box=box,
                    rotated=trans,
                    frame=[x, y, x + w, y + h],
                    tip_xy=point(edge - 2 * sign, mid),
                    sign=sign,
                    group=None,
                    direct=True,
                )
            )
            break
    return out


def single_banks(gray, scale, labels, bodies):
    """Rows of independent pin stubs ending in a common contact column."""
    ch = scale.char_h
    ink = (gray < scale.bg_level - max(27, 2.5 * scale.bg_mad)).astype(np.uint8)
    groups = {}
    for label in labels:
        a, b = label["tip_xy"]
        if any(
            x - 8 * ch <= a <= u + 8 * ch and y - 8 * ch <= b <= v + 8 * ch
            for x, y, u, v in [body["box"] for body in bodies]
        ):
            continue
        trans = label["rotated"]
        if trans:
            a, b = b, a
        region = ink.T if trans else ink
        sign = label["sign"]
        idx = a - sign * np.arange(round(7 * ch))
        if min(idx) < 0 or max(idx) >= region.shape[1]:
            continue
        run = region[b - 2 : b + 3, idx].any(0)
        missing = np.flatnonzero(~run[3:])
        if not len(missing):
            continue
        length = int(missing[0]) + 3
        if length < 1.4 * ch:
            continue
        end = a - sign * length
        key = (trans, sign, round(end / ch))
        groups.setdefault(key, []).append((b, a, end))
    for (trans, sign, _), entries in groups.items():
        if len(entries) < 6:
            continue
        entries.sort()
        pts = np.array(entries)
        gaps = np.diff(pts[:, 0])
        pitch = np.median(gaps)
        if pitch < 0.7 * ch or np.max(abs(gaps - pitch)) > 0.24 * pitch or np.ptp(pts[:, 1]) > 0.5 * ch:
            continue

        def point(a, b):
            return [int(b), int(a)] if trans else [int(a), int(b)]

        stems = []
        for b, a, end in entries:
            l, r = sorted((a, end))
            pin_box = point(l + 0.3 * ch, b - 1.4 * ch) + point(r - 0.3 * ch, b - 0.18 * ch)
            stems.append(
                dict(
                    xy=point(a, b),
                    side=(("top", "bottom") if trans else ("left", "right"))[sign > 0],
                    stem_len=abs(a - end),
                    pin_box=pin_box,
                    pin_box_candidates=[],
                    rotated=trans,
                    wire_group=None,
                    pin_idx=-1,
                )
            )
        x = np.median(pts[:, 2])
        y, v = pts[0, 0] - 0.4 * pitch, pts[-1, 0] + 0.4 * pitch
        bodies.append(
            dict(
                box=point(x - 0.4 * ch, y) + point(x + 0.4 * ch, v),
                center=point(x, (y + v) / 2),
                stems=stems,
            )
        )


def recover(front, peaks):

    scale = front["scale"]
    ch = scale.char_h
    gray = front["gray"]
    bodies = outlines(gray, scale, peaks)
    if not bodies:
        return
    labels = frames(gray, scale)
    single_banks(gray, scale, labels, bodies)
    short_headers(gray, scale, labels, bodies)
    terms = [s for b in bodies for s in b["stems"]]
    if not (2 <= len(bodies) <= 24 and max(32, 0.21 * len(front["text_boxes"])) <= len(terms) <= 1200):
        return
    # On a label-only drawing an ink layer may include the entire
    # outline. Never propagate such a group through a connector body.
    xy = np.array([t["xy"] for t in terms])
    selected = []
    direct = set()
    for i, t in enumerate(terms):
        t["wire_group"] = -(i + 1)
    for l in labels:
        distances = np.linalg.norm(xy - l["tip_xy"], axis=1)
        j = int(np.argmin(distances))
        if distances[j] < 0.56 * ch and j not in direct:
            l["group"] = terms[j]["wire_group"]
            direct.add(j)
            selected.append(l)
    if len(direct) < 0.28 * len(terms):
        return
    # Trace short rails outside the recovered envelopes. Restrict to
    # straight strokes, and cut every symbol interior before labeling.
    ink = (gray < scale.bg_level - max(27, 2.5 * scale.bg_mad)).astype(np.uint8)
    for body in bodies:
        x, y, u, v = body["box"]
        pad = round(0.42 * ch)
        ink[max(0, y - pad) : v + pad, max(0, x - pad) : u + pad] = 0
    kernel = np.ones((1, round(1.5 * ch) | 1), np.uint8)
    runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    runs |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel.T)
    _, cc = cv2.connectedComponents(runs)

    def group_at(pt):
        x, y = pt
        r = round(0.28 * ch)
        group = np.unique(cc[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1])
        ids = group[group > 0]
        return int(ids[0]) if len(ids) == 1 else None

    groups = {}
    for j, t in enumerate(terms):
        if j not in direct:
            g = group_at(t["xy"])
            if g is not None:
                groups.setdefault(g, []).append(j)
    for g, indices in groups.items():
        if len(indices) > 12:
            continue
        for j in indices:
            terms[j]["wire_group"] = g
        for l in labels:
            if l["group"] is None and group_at(l["tip_xy"]) == g:
                if min(np.linalg.norm(xy[j] - l["tip_xy"]) for j in indices) <= 8 * ch:
                    l["group"] = g
                    selected.append(l)
    # Keep exterior reference/value boxes but exclude pin legends and labels.
    keep = []
    for t in front["text_boxes"]:
        x, y, u, v = t["box"]
        a, b = (x + u) / 2, (y + v) / 2
        if any(l <= a <= r and top <= b <= bottom for l, top, r, bottom in [k["box"] for k in bodies]):
            continue
        if any(
            l <= a <= r and top <= b <= bottom for l, top, r, bottom in [k["frame"] for k in selected]
        ):
            continue
        if np.min(np.linalg.norm(xy - [a, b], axis=1)) < 2 * ch:
            continue
        keep.append(t)
    return dict(
        front,
        terminal_rows=bodies,
        framed_labels=selected,
        text_boxes=keep,
        wires=dict(segments=[], groups=[], tips=[], hanging_tips=[]),
        dense_leads=True,
    )


def short_headers(gray, scale, labels, bodies):
    """Find small enclosed headers connected directly to neighboring frames."""
    ch = scale.char_h
    ink = (gray < scale.bg_level - max(27, 2.5 * scale.bg_mad)).astype(np.uint8)
    for contour in cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (
            1.2 * ch < w < 4 * ch and 2.5 * ch < h < 7 * ch and cv2.contourArea(contour) > 0.76 * w * h
        ):
            continue
        if any(
            a - 4 * ch < x < c + 4 * ch and b - 4 * ch < y < d + 4 * ch
            for a, b, c, d in (part["box"] for part in bodies)
        ):
            continue
        stems = []
        for l in labels:
            if l["rotated"]:
                continue
            a, b = l["tip_xy"]
            if not y < b < y + h:
                continue
            edge = x + w if l["sign"] > 0 else x
            if not 1.5 * ch < (a - edge) * l["sign"] < 5 * ch:
                continue
            lo, hi = sorted([a, edge])
            if ink[b - 2 : b + 3, lo:hi].any(0).mean() < 0.95:
                continue
            box = [
                lo + round(0.28 * ch),
                b - round(1.4 * ch),
                hi - round(0.28 * ch),
                b - round(0.15 * ch),
            ]
            stems.append(
                dict(
                    xy=[a, b],
                    side="right" if a > edge else "left",
                    stem_len=hi - lo,
                    pin_box=box,
                    pin_box_candidates=[],
                    rotated=False,
                    wire_group=None,
                    pin_idx=-1,
                )
            )
        if len(stems) >= 2:
            bodies.append(dict(box=[x, y, x + w, y + h], center=[x + w / 2, y + h / 2], stems=stems))


def read_captions(reader, image, gray, ch, assigned, refs, batch):
    """Read a full second line when the detector split a printed value."""
    crops = []
    jobs = []
    for j, r in assigned.items():
        token = refs[r]
        if token["rotated"]:
            continue
        x, y, u, v = token["box"]
        top, bottom = round(v + 0.12 * ch), min(image.height, round(v + 1.95 * ch))
        if bottom <= top:
            continue
        strip = gray[top:bottom]
        cols = np.flatnonzero((strip < np.median(strip) - 35).any(0))
        if not len(cols):
            continue
        groups = np.split(cols, np.where(np.diff(cols) > 0.78 * ch)[0] + 1)
        center = (x + u) / 2
        for group in groups:
            left, right = int(group[0]), int(group[-1])
            if not left - 0.5 * ch < center < right + 0.5 * ch or not 1.3 * ch < right - left < 24 * ch:
                continue
            if min(abs(left - x), abs((left + right) / 2 - center)) > 1.3 * ch:
                continue
            crops.append(image.crop((max(0, left - 6), top, min(image.width, right + 7), bottom)))
            jobs.append((j, token["text"]))
            break
    pairs = {}
    for (i, ref), res in zip(jobs, reader.ocr_crops(crops, batch_size=batch)):
        s = res.get("text")
        if s and res.get("valid_json") and s != ref and any(c.isalpha() for c in s) and len(s) < 60:
            pairs[i] = (ref, s)
    return pairs
