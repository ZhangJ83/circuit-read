"""Recover unassigned printed designators with independent symbol evidence."""

from collections import defaultdict
from math import hypot
import re

import cv2
import numpy as np


def center(t):
    a, b, u, v = t["box"]
    return np.array([(a + u) / 2, (b + v) / 2])


def ring_pads(mask, tips, ch, refs, texts):
    """Detect a central hole with a continuous annulus on a one-ended stem."""
    for st in tips:
        if st.get("symbol_net") or st.get("rail_label") or st["group"] is None:
            continue
        l, t, r, b = map(int, st["symbol_box"])
        if min(l, t) < 0 or not (ch < min(r - l, b - t) <= max(r - l, b - t) < 6 * ch):
            continue
        # The tip detector may clip a ring at a shared stem.
        pad = round(1.4 * ch)
        l, t = max(0, l - pad), max(0, t - pad)
        sub = mask[t : b + pad, l : r + pad]
        if not sub.size:
            continue
        _, _, stats, centers = cv2.connectedComponentsWithStats(1 - sub)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if not 0.4 * ch < min(w, h) <= max(w, h) < 1.5 * ch or min(w, h) < 0.8 * max(w, h):
                continue
            radius = (w + h) / 4
            if not 0.65 < area / (w * h) < 0.91:
                continue
            p = np.array([x + l, y + t])
            tip = np.array([st["x"], st["y"]])
            axis = np.array(st["dir"])
            if np.dot(p - tip, axis) < 1.4 * radius or abs(np.dot(p - tip, axis[::-1])) > 0.3 * ch:
                continue
            angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            rays = np.array([np.cos(angles), np.sin(angles)])

            def coverage(k):
                ix, iy = np.rint(p[:, None] + k * radius * rays).astype(int)
                if (
                    min(ix.min(), iy.min()) < 0
                    or ix.max() >= mask.shape[1]
                    or iy.max() >= mask.shape[0]
                ):
                    return 0
                return mask[iy, ix].mean()

            if coverage(1.4) < 0.95 or coverage(2) < 0.9 or coverage(3.5) > 0.35:
                continue
            near = [(np.linalg.norm(center(tx) - p), tx) for tx in refs]
            if not near:
                continue
            distance, rt = min(near, key=lambda z: z[0])
            if distance > 4.5 * ch:
                continue
            captions = [
                tx
                for tx in texts
                if tx.get("valid_json")
                and len(tx.get("text") or "") >= 3
                and np.linalg.norm(np.subtract(tx["box"][:2], rt["box"][:2])) < 2.5 * ch
                and tx is not rt
            ]
            val = min(captions, key=lambda s: np.linalg.norm(center(s) - p), default=None)
            yield rt, val, p, st


def isolated_plates(gray, mask, scale, refs, texts, tips):
    """Plates may directly abut power symbols without any traced wire."""
    from passive_recovery import plate_pairs
    from dual_discovery import SUPPLY_RE

    ch = scale.char_h
    supply = [t for t in texts if t.get("valid_json") and SUPPLY_RE.fullmatch(t.get("text") or "")]
    for (x, y), axis, width in plate_pairs(gray, scale):
        p = np.array([x, y])
        other = 1 - axis
        near = [
            (np.linalg.norm(center(r) - p), r)
            for r in refs
            if r["text"][0].upper() == "C" and abs(center(r)[axis] - p[axis]) < 1.55 * ch
        ]
        if not near:
            continue
        distance, rt = min(near, key=lambda a: a[0])
        if distance > width / 2 + 3.5 * ch:
            continue
        # A straight stem runs from each plate to a flared arrow or bar.
        m = mask.T if axis else mask
        a, b = p[axis], p[other]
        radius = max(1, round(scale.stroke_w))
        if b < ch or a < 4 * ch or a + 4 * ch >= m.shape[1]:
            continue
        result = []
        for sign in (-1, 1):
            j = a + sign * np.arange(round(0.55 * ch), round(4 * ch))
            cross = m[b - radius : b + radius + 1, j].any(0)
            wide = max(radius + 1, round(0.32 * ch))
            adjacent = m[b - wide - radius : b - wide + 1, j].any(0) & m[
                b + wide : b + wide + radius + 1, j
            ].any(0)
            shoulders = np.flatnonzero(adjacent)
            if not len(shoulders):
                break
            k = shoulders[0]
            if not cross[:k].all() or k < 0.55 * ch:
                break
            pt = p.copy()
            pt[axis] = j[k]
            options = []
            for token in supply:
                offset = center(token) - pt
                if -0.6 * ch <= sign * offset[axis] <= 4.4 * ch and abs(offset[other]) <= 3.6 * ch:
                    options.append((np.linalg.norm(offset), token))
            if not options:
                break
            result.append((pt.tolist(), min(options, key=lambda z: z[0])[1]))
        if len(result) != 2 or result[0][1]["text"] == result[1][1]["text"]:
            continue
        x1, x2 = [item[0][axis] for item in result]
        if abs((x1 + x2) / 2 - a) > 0.45 * ch:
            continue
        # The two flares have different shapes. Average their offsets to
        # recover a symmetric lead span.
        # Estimate the length occupied by the rail symbol from
        # independently segmented rail tips on the same drawing.
        extents = []
        for st in tips:
            if not st.get("symbol_net"):
                continue
            box = st["symbol_box"]
            size = max(box[2] - box[0], box[3] - box[1])
            if ch < size < 3 * ch:
                extents.append(size)
        # The shaft extends roughly half a symbol behind its flared head.
        length = round((x2 - x1) / 2 - (np.median(extents) / 2 if extents else 0))
        if not 0.45 * width < length < 1.65 * width:
            continue
        for (pt, _), sign in zip(result, (-1, 1)):
            pt[axis] = int(a + sign * length)
        values = [
            t
            for t in texts
            if re.fullmatch(r"\d+(?:[.,]\d+)?[pnu\u00b5\u03bcm]F?", t.get("text") or "", re.I)
            and np.linalg.norm(center(t) - center(rt)) < 2.5 * ch
        ]
        yield rt, min(values, key=lambda t: np.linalg.norm(center(t) - p), default=None), p, result


def rectangular_rows(mask, wires, refs, ch, stroke):
    """Locate opposed, collinear wire ends separated by a closed body."""
    for axis in (0, 1):
        m = mask.T if axis else mask
        ends = defaultdict(list)
        starts = defaultdict(list)
        for line, g in zip(wires["segments"], wires["groups"]):
            x, y, u, v = map(int, line)
            if axis:
                x, y, u, v = y, x, v, u
            if y != v or abs(u - x) < 0.6 * ch:
                continue
            ends[y].append((max(x, u), g))
            starts[y].append((min(x, u), g))
        tol = max(1, round(stroke))
        for y, left in ends.items():
            if y < 2 * ch or y + 2 * ch >= m.shape[0]:
                continue
            for x, g in left:
                for v in range(y - tol, y + tol + 1):
                    for u, h in starts.get(v, ()):
                        span = u - x
                        if g == h or not 2.5 * ch < span < 8 * ch:
                            continue
                        mid = (y + v) // 2
                        p = np.array([(x + u) / 2, mid])[:: 1 - 2 * axis]
                        candidates = []
                        for r in refs:
                            if r["text"][0].upper() != "R":
                                continue
                            offset = (center(r) - p)[:: 1 - 2 * axis]
                            if abs(offset[0]) > span / 2 + 2.5 * ch or abs(offset[1]) > 2 * ch:
                                continue
                            candidates.append(
                                (
                                    min(abs(offset[1] + 0.65 * ch), abs(offset[1] - ch) + 0.55 * ch)
                                    + 0.18 * abs(offset[0]),
                                    r,
                                )
                            )
                        if not candidates:
                            continue
                        # Two equally long walls, joined at both ends, with
                        # a protruding axial lead outside each end cap.
                        margin = round(span * 0.23)
                        radius = round(min(1.65 * ch, span * 0.32))
                        patch = m[mid - radius : mid + radius + 1, x : u + 1]
                        solid = patch[:, margin:-margin].mean(1) > 0.94
                        runs = np.flatnonzero(solid)
                        runs = [
                            q for q in np.split(runs, np.where(np.diff(runs) > 1)[0] + 1) if len(q)
                        ]
                        runs = [q for q in runs if abs(q.mean() - radius) > 0.26 * ch]
                        above = [q for q in runs if q.mean() < radius]
                        below = [q for q in runs if q.mean() > radius]
                        if not above or not below:
                            continue
                        top, bot = [round(float(np.median(q))) for q in (above[-1], below[0])]
                        if (
                            abs((top + bot) / 2 - radius) > 0.25 * ch
                            or not 0.7 * ch < bot - top < 2.6 * ch
                        ):
                            continue
                        caps = np.flatnonzero(patch[top : bot + 1].mean(0) > 0.92)
                        if not len(caps):
                            continue
                        a, b = int(caps[0]), int(caps[-1])
                        if not 0.05 * span < a < 0.33 * span or abs(span - b - a) > 0.25 * ch:
                            continue
                        band = patch[radius - tol : radius + tol + 1].any(0)
                        if not (band[: a + 1].all() and band[b:].all()):
                            continue

                        def xy(x, y):
                            return [x, y][:: 1 - 2 * axis]

                        box = xy(x + a, mid - radius + top) + xy(x + b, mid - radius + bot)
                        yield p, box, [(xy(x, y), g), (xy(u, v), h)], candidates, axis


def recover(front, discovered, reader, image, batch):
    from caption_links import compound_labels, bare_headers, displaced_captions

    displaced_captions(discovered, front["scale"].char_h)
    compound_labels(discovered["all_texts"], discovered["used_text_indices"], front["scale"].char_h)
    from repeated_evidence import parallel_contacts

    parallel_contacts(front, discovered)
    bare_headers(front, discovered)
    if reader:
        from outline_recovery import recover_outlines

        recover_outlines(front, discovered, reader, image, batch)
    gray, scale, wires = front["gray"], front["scale"], front["wires"]
    ch = scale.char_h
    parts, terms = discovered["components"], discovered["terminals"]
    texts, tips, used = (
        discovered["all_texts"],
        discovered["supply_tips"],
        discovered["used_text_indices"],
    )
    known = {c["ref"] for c in parts}
    refs = [
        t
        for t in texts
        if t.get("valid_json")
        and t.get("text") not in known
        and re.fullmatch(r"[A-Z]{1,3}\d{1,5}", t.get("text") or "")
    ]
    if not refs:
        return
    mask = (gray < scale.bg_level - max(30, 2.5 * scale.bg_mad)).astype(np.uint8)

    def occupied(p):
        return any(hypot(*(p - c["center"])) < 1.08 * ch for c in parts)

    def add(rt, val, p, box, contacts, source):
        name = rt["text"]
        known.add(name)
        used.add(rt["idx"])
        if val:
            used.add(val["idx"])
        part = dict(
            ref=name,
            value=val["text"] if val else "",
            center=p.tolist(),
            status="ok",
            box=list(map(int, box)),
            category="discrete_2pin" if len(contacts) == 2 else "single_pin",
            flags=["unprinted_pin_order", source],
        )
        parts.append(part)
        for i, (pt, g) in enumerate(contacts, 1):
            terms.append(
                dict(
                    ref=name,
                    pin=str(i),
                    group=g,
                    xy=list(map(float, pt)),
                    role="inferred_order",
                    evidence=source,
                )
            )
        discovered["review_flags"].append(
            dict(code="unprinted_pin_order", target=name, detail=source)
        )
        return part

    for rt, val, p, st in ring_pads(mask, tips, ch, refs, texts):
        if rt["text"] in known or occupied(p):
            continue
        add(rt, val, p, st["symbol_box"], [([st["x"], st["y"]], st["group"])], "ring_contact")
        st["is_contact"] = True
    tips[:] = [s for s in tips if not s.get("is_contact")]
    fresh = min([0, *wires["groups"], *(t["group"] for t in terms if t["group"] is not None)]) - 1
    if any(r["text"].startswith("C") for r in refs):
        for rt, val, p, observations in isolated_plates(gray, mask, scale, refs, texts, tips):
            if rt["text"] in known or occupied(p):
                continue
            contacts = []
            # For an unmarked bypass capacitor, put the return second.
            if observations[0][1]["text"].upper().endswith("GND"):
                observations.reverse()
            for pt, token in observations:
                used.add(token["idx"])
                contacts.append((pt, fresh))
                tips.append(
                    dict(
                        x=pt[0],
                        y=pt[1],
                        dir=[0, 0],
                        symbol_box=pt + pt,
                        group=fresh,
                        rail_label=token["text"],
                    )
                )
                fresh -= 1
            add(rt, val, p, np.r_[p - ch, p + ch], contacts, "isolated_plates")
    jobs = []
    proposals = []
    if any(r["text"].startswith("R") for r in refs):
        for p, box, contacts, options, axis in rectangular_rows(
            mask, wires, refs, ch, scale.stroke_w
        ):
            if occupied(p):
                continue
            for cost, rt in options:
                proposals.append((cost, rt, p, box, contacts, axis))
    for cost, rt, p, box, contacts, axis in sorted(proposals, key=lambda q: q[0]):
        if rt["text"] in known or occupied(p) or cost > 1.6 * ch:
            continue
        part = add(rt, None, p, box, contacts, "opposed_leads")
        if reader and len(jobs) < 64:
            a, b, u, v = box
            pad = round(scale.stroke_w)
            crop = image.crop((a + pad, b + pad, u - pad, v - pad))
            jobs.append((part, crop.rotate(-90, expand=True) if axis else crop))
    unclaimed = [t for t in refs if t["text"] not in known]
    if unclaimed:
        for rt, p, box, pair in matched_parts(gray, ch, parts, terms, unclaimed, texts, wires):
            if rt["text"] in known or occupied(p):
                continue
            if any(hypot(*(np.array(pt) - t["xy"])) < 0.33 * ch for pt, _ in pair for t in terms):
                continue
            add(rt, None, p, box, pair, "repeated_symbol")
    if jobs:
        for (part, _), out in zip(jobs, reader.ocr_crops([j[1] for j in jobs], batch_size=batch)):
            if out.get("valid_json") and re.fullmatch(
                r"\d+([.,]\d+)?[a-zA-Z\u03a9\u00b5\u03bc]{0,3}\d*", out.get("text") or ""
            ):
                part["value"] = out["text"]


def matched_parts(gray, ch, parts, terms, refs, texts, wires):
    """Search locally around an unassigned token for a repeated symbol.

    Use evidence only from this input. Keep a candidate if two exposed,
    distinct wires end at its matched contacts. Do not transfer values.
    """
    from scipy.spatial import cKDTree

    tips = []
    for line, g in zip(wires["segments"], wires["groups"]):
        tips.extend([(line[:2], g), (line[2:], g)])
    if not tips:
        return
    tree = cKDTree([pt for pt, g in tips])
    tokens = defaultdict(list)
    for t in texts:
        if t.get("text") and t.get("valid_json"):
            tokens[t["text"]].append(t)
    families = defaultdict(list)
    groups = defaultdict(list)
    for t in terms:
        groups[t["ref"]].append(t)
    for c in parts:
        name = c["ref"]
        pair = groups[name]
        m = re.fullmatch(r"([A-Z]{1,3})\d+", name)
        if not m or len(pair) != 2 or c["category"] != "discrete_2pin":
            continue
        if {t["pin"] for t in pair} != {"1", "2"}:
            continue
        anchors = tokens.get(name)
        if not anchors:
            continue
        pt = np.array(c["center"])
        rt = min(anchors, key=lambda r: np.linalg.norm(center(r) - pt))
        if np.linalg.norm(center(rt) - pt) > 4 * ch:
            continue
        xy = np.array([t["xy"] for t in sorted(pair, key=lambda t: t["pin"])])
        if np.linalg.norm(xy.mean(0) - pt) > 0.42 * ch:
            continue
        radius = np.maximum(0.95 * ch, np.ptp(xy, axis=0) * 0.48)
        if max(radius) > 4 * ch or min(pt - radius) < 0:
            continue
        lo, hi = np.rint([pt - radius, pt + radius]).astype(int)
        crop = gray[lo[1] : hi[1], lo[0] : hi[0]]
        if crop.size and crop.std() > 1:
            families[m[1]].append((crop, center(rt) - lo, xy - lo))
    for rt in refs:
        family = re.match("[A-Z]+", rt["text"])[0]
        matches = []
        for crop, offset, xy in families[family][:12]:
            start = center(rt) - offset
            l, t = np.maximum(0, np.floor(start - 1.25 * ch).astype(int))
            u, v = np.ceil(start + 1.25 * ch).astype(int)
            h, w = crop.shape
            roi = gray[t : v + h, l : u + w]
            if roi.shape[0] < h or roi.shape[1] < w:
                continue
            _, score, _, pos = cv2.minMaxLoc(cv2.matchTemplate(roi, crop, cv2.TM_CCOEFF_NORMED))
            if score < 0.82:
                continue
            left, top = int(l + pos[0]), int(t + pos[1])
            contacts = xy + [left, top]
            dist, indices = tree.query(contacts)
            if max(dist) > 0.38 * ch:
                continue
            pair = [tips[i] for i in indices]
            if pair[0][1] == pair[1][1]:
                continue
            matches.append((score, contacts.mean(0), [left, top, left + w, top + h], pair))
        if matches:
            _, p, box, pair = max(matches, key=lambda q: q[0])
            yield rt, p, box, pair
