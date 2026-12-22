"""Find missed rectangular outlines by examining negative space and lead runs."""

from collections import Counter
import re
import cv2
import numpy as np


def rectangles(ink, ch):
    contours, _ = cv2.findContours(1 - ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        l, t, w, h = cv2.boundingRect(c)
        if min(w, h) < 3.5 * ch or l == 0 or t == 0 or w * h > ink.size * 0.3:
            continue
        if cv2.contourArea(c) < 0.94 * (w - 1) * (h - 1):
            continue
        yield l - 1, t - 1, l + w, t + h


def leads(ink, box, ch, stroke, wires):
    """Collect outward line segments and estimate a common pin length."""
    segments = np.asarray(wires["segments"]).reshape(-1, 2, 2)
    jobs = []
    for axis in (0, 1):
        m = ink.T if axis else ink
        l, t, r, b = box if not axis else (box[1], box[0], box[3], box[2])
        for x, sign in [(l, -1), (r, 1)]:
            span = min(round(ch * 6), x + 1 if sign == -1 else m.shape[1] - x)
            if span < 1.2 * ch:
                continue
            cols = x + sign * np.arange(span)
            strip = m[t:b, cols]
            start = max(2, round(stroke))
            idx = np.flatnonzero(strip[:, start : round(ch * 1.05)].mean(1) > 0.94)
            for line in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if not len(line) or len(line) > 0.35 * ch:
                    continue
                y = t + round(float(line.mean()))
                if min(y - t, b - y) < 0.42 * ch:
                    continue
                row = strip[line].any(0)
                stops = np.flatnonzero(~row[start:])
                length = int(stops[0] + start) if len(stops) else span
                if length < 1.05 * ch:
                    continue
                delta = (segments[:, :, axis] - x) * sign
                perp = np.abs(segments[:, :, 1 - axis] - y)
                near = np.where((delta >= ch) & (delta <= length + 0.25 * ch) & (perp < 0.24 * ch))
                contact = None
                if len(near[0]):
                    k = np.argmin(delta[near] + perp[near])
                    contact = int(delta[near][k]), wires["groups"][near[0][k]]
                    length = contact[0]
                jobs.append((axis, x, y, sign, length, contact))
    if len(jobs) < 3:
        return []
    support = Counter()
    for _, _, _, _, length, _ in jobs:
        if length < 5.5 * ch:
            support[length] = sum(abs(length - v[4]) < 0.26 * ch for v in jobs)
    if not support:
        return []
    common = max(support, key=support.get)
    if support[common] < max(2, 0.33 * len(jobs)):
        return []
    out = []
    for axis, x, y, sign, length, contact in jobs:
        if length < common - 0.3 * ch:
            continue
        if abs(length - common) > 0.32 * ch:
            length = common
            contact = None
        coord = x + sign * length
        pt = [coord, y][:: 1 - 2 * axis]
        lo, hi = sorted((x + sign * round(0.15 * ch), coord - sign * round(0.09 * ch)))
        a, b = max(0, y - round(1.45 * ch)), y - max(1, round(0.12 * ch))
        region = [lo, a, hi, b] if not axis else [a, lo, b, hi]
        out.append(
            dict(xy=pt, group=contact[1] if contact else None, axis=axis, sign=sign, box=region)
        )
    return out


def propose(front, d):
    from orphan_parts import center

    ch = front["scale"].char_h
    claimed = {c["ref"] for c in d["components"]}
    # A two-terminal proposal with perpendicular offsets may have
    # captured only a corner of a larger closed, numbered component.
    corners = {}
    for c in d["components"]:
        if c["category"] != "discrete_2pin":
            continue
        ts = [q for q in d["terminals"] if q["ref"] == c["ref"]]
        if len(ts) != 2 or any(q["role"] != "inferred_order" for q in ts):
            continue
        if min(abs(np.subtract(ts[0]["xy"], ts[1]["xy"]))) > ch:
            corners[c["ref"]] = ts
    refs = [
        t
        for t in d["all_texts"]
        if (t["text"] not in claimed or t["text"] in corners)
        and t.get("valid_json")
        and re.fullmatch(r"[A-Z]{1,4}\d+[A-Z]?", t["text"] or "")
    ]
    if not refs:
        return
    mask = front["strong_ink"].astype(np.uint8)
    numbers = [
        t
        for t in d["all_texts"]
        if t.get("valid_json") and re.fullmatch(r"\d{1,4}", t["text"] or "")
    ]
    for box in rectangles(mask, ch):
        l, t, r, b = box
        if any(
            c["ref"] not in corners
            and l <= c["center"][0] <= r
            and t <= c["center"][1] <= b
            and (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]) > 0.45 * (r - l) * (b - t)
            for c in d["components"]
        ):
            continue
        candidates = []
        for rt in refs:
            x, y = center(rt)
            gap = max(t - y, y - b)
            if 0 < gap < 4.5 * ch and l - 0.5 * ch < x < r + 0.5 * ch:
                # Prefer an isolated identifier over the first token
                # of a longer value string split across OCR boxes.
                continuation = any(
                    tx is not rt
                    and tx.get("text")
                    and abs(center(tx)[1] - y) < 0.5 * ch
                    and -0.35 * ch < tx["box"][0] - rt["box"][2] < 1.9 * ch
                    for tx in d["all_texts"]
                )
                candidates.append(
                    (
                        gap
                        + 3 * ch * continuation
                        + 0.75 * min(abs(x - l), abs(x - r), abs(x - (l + r) / 2)),
                        rt,
                    )
                )
        if not candidates:
            continue
        _, ref = min(candidates, key=lambda q: q[0])
        row = leads(mask, box, ch, front["scale"].stroke_w, front["wires"])
        if not 3 <= len(row) <= 128:
            continue
        for job in row:
            a, y, u, v = job["box"]
            matches = [
                q
                for q in numbers
                if a - 0.2 * ch <= center(q)[0] <= u + 0.2 * ch
                and y - 0.2 * ch <= center(q)[1] <= v + 0.2 * ch
                and max(q["box"][2] - q["box"][0], q["box"][3] - q["box"][1]) < 2.5 * ch
            ]
            if len(matches) == 1:
                job.update(pin=matches[0]["text"], idx=matches[0]["idx"])
        count = len({p["pin"] for p in row if "pin" in p})
        if count < max(2, 0.2 * len(row)) and not (
            len(row) >= 12 and sum(t["group"] is not None for t in row) >= 0.65 * len(row)
        ):
            continue
        if ref["text"] in corners:
            if count != len(row) or not all(
                any(
                    job["group"] == z["group"]
                    and z["group"] is not None
                    and np.linalg.norm(np.subtract(job["xy"], z["xy"])) < 0.4 * ch
                    for job in row
                )
                for z in corners[ref["text"]]
            ):
                continue
        yield box, ref, row


def incomplete_outlines(front, d):
    """Look for a numbered body whose detected contacts form a strict subset.

    Require a strong consensus between two independent measurements.
    A designation already assigned to a different part is protected.
    """
    from orphan_parts import center

    ch = front["scale"].char_h
    owners = {c["ref"]: c for c in d["components"]}
    rows = {ref: [] for ref in owners}
    for t in d["terminals"]:
        if t["ref"] in rows:
            rows[t["ref"]].append(t["xy"])
    if not any(len(ts) >= 4 for ts in rows.values()):
        return
    for box, rt, row in propose(front, dict(d, components=[])):
        if len(row) < 6 or sum("pin" in p for p in row) < 0.5 * len(row):
            continue
        l, t, r, b = box
        pts = np.asarray([p["xy"] for p in row])
        supported = []
        for ref, ts in rows.items():
            if not 4 <= len(ts) <= 0.8 * len(row):
                continue
            xy = np.array(ts)
            if not (l <= xy[:, 0].mean() <= r and t <= xy[:, 1].mean() <= b):
                continue
            distances = np.linalg.norm(xy[:, None, :] - pts[None, :, :], axis=2)
            matches = distances.min(1) < 0.42 * ch
            if matches.sum() < max(4, 0.8 * len(ts)):
                continue
            if len(set(distances.argmin(1)[matches])) != matches.sum():
                continue
            supported.append(ref)
        if len(supported) != 1:
            continue
        ref = supported[0]
        caption = rt["text"]
        other = owners.get(caption)
        if ref != caption:
            # A putative reference read from within the rectangle may
            # be a port name. Only replace it with an exterior caption.
            if not any(
                z["text"] == ref and l < center(z)[0] < r and t < center(z)[1] < b
                for z in d["all_texts"]
            ):
                continue
            if other:
                continue
        yield box, rt, row, ref


def recover_outlines(front, d, reader, image, batch):
    from orphan_parts import center
    from topology_solver import _attach_point_to_wire

    ch = front["scale"].char_h
    proposals = [(box, rt, row, None) for box, rt, row in propose(front, d)]
    existing = {box for box, *_ in proposals}
    proposals.extend(p for p in incomplete_outlines(front, d) if p[0] not in existing)
    used = d["used_text_indices"]
    budget = 128
    for box, rt, row, owner in proposals:
        ref = rt["text"]
        previous = next((c for c in d["components"] if c["ref"] == ref), None)
        if owner and not any(c["ref"] == owner for c in d["components"]):
            continue
        if previous and previous["category"] != "discrete_2pin" and not owner:
            continue
        l, t, r, b = box
        counts = Counter(job.get("pin") for job in row)
        crops = []
        needs = []
        for job in row:
            if counts[job.get("pin")] == 1 and job.get("pin") and len(row) < 10:
                continue
            a, y, u, v = map(int, job["box"])
            if min(u - a, v - y) <= 0:
                continue
            crop = image.crop((a, y, u, v))
            crops.append(crop.rotate(-90, expand=True) if job["axis"] else crop)
            needs.append(job)
        if len(crops) > budget:
            continue
        if crops:
            budget -= len(crops)
            for job, out in zip(needs, reader.ocr_crops(crops, batch_size=batch)):
                s = out.get("text") or ""
                if out["valid_json"] and re.fullmatch(r"\d{1,4}", s):
                    job["pin"] = s
        counts = Counter(job.get("pin") for job in row if job.get("pin"))
        if len(counts) < max(3, 0.72 * len(row)):
            continue
        # A row of pin captions can shatter into several tiny separate
        # detections, sometimes touching the very same wire endpoints.
        tips = np.array([job["xy"] for job in row])
        discard = set()
        for c in d["components"]:
            old = [z for z in d["terminals"] if z["ref"] == c["ref"]]
            points = [z["xy"] for z in old]
            if not points:
                continue
            matches = sum(np.min(np.linalg.norm(tips - q, axis=1)) < 0.48 * ch for q in points)
            x, y = c["center"]
            # An OCR box on the far side of a very short lead can
            # occupy the same stubs as several verified outline pins.
            if len(old) >= 2 and all(
                z["group"] is not None
                and any(
                    q["group"] == z["group"] and np.linalg.norm(np.subtract(q["xy"], z["xy"])) < ch
                    for q in row
                )
                for z in old
            ):
                discard.add(c["ref"])
            a, y0, u, v = c["box"]
            if (
                min(u - a, v - y0) < ch
                and l - 0.5 * ch <= x <= r + 0.5 * ch
                and t - 0.5 * ch <= y <= b + 0.5 * ch
                and all(l <= px <= r and t <= py <= b for px, py in points)
            ):
                discard.add(c["ref"])
            if matches and (
                matches >= 0.5 * len(points)
                or l - 0.95 * ch <= x <= r + 0.95 * ch
                and t - 0.95 * ch <= y <= b + 0.95 * ch
            ):
                discard.add(c["ref"])
        # A printed, aligned value can be split by whitespace or punctuation.
        values = []
        for token in d["all_texts"]:
            if token is rt or not token.get("valid_json") or len(token.get("text") or "") < 3:
                continue
            x, y = center(token)
            if l - 1.5 * ch <= x <= r + 1.5 * ch and 0 < max(t - y, y - b) < 3 * ch:
                values.append((max(t - y, y - b), token))
        value = ""
        if owner:
            if owner not in discard or len(counts) < 0.9 * len(row):
                continue
        if previous and previous["ref"] not in discard:
            continue
        if previous and previous.get("value"):
            value = previous["value"]
        elif values:
            val = min(values, key=lambda p: p[0])[1]
            value = val["text"]
            used.add(val["idx"])
            # A detector sometimes separates the suffix at punctuation.
            # Require a common baseline and a unique continuation.
            possible = []
            for token in d["all_texts"]:
                if (
                    token is rt
                    or token is val
                    or not token.get("valid_json")
                    or not token.get("text")
                ):
                    continue
                if abs(center(token)[1] - center(val)[1]) > 0.24 * ch:
                    continue
                left, right = sorted((val, token), key=lambda z: z["box"][0])
                if not -0.15 * ch < right["box"][0] - left["box"][2] < 1.5 * ch:
                    continue
                parts = (left["text"], right["text"])
                if parts[0].endswith(("-", "/")) or parts[1].startswith(("-", "/")):
                    possible.append(("".join(parts), token["idx"]))
            if len(possible) == 1:
                value, idx = possible[0]
                used.add(idx)
        used.add(rt["idx"])
        d["components"][:] = [c for c in d["components"] if c["ref"] not in discard]
        d["terminals"][:] = [z for z in d["terminals"] if z["ref"] not in discard]
        d["review_flags"][:] = [z for z in d["review_flags"] if z["target"] not in discard]
        d["components"].append(
            dict(
                ref=ref,
                box=list(box),
                center=[(l + r) / 2, (t + b) / 2],
                value=value,
                category="ic_or_connector",
                status="ok",
                flags=["outline_recovery"],
            )
        )
        d["review_flags"].append(
            dict(
                code="outline_recovery",
                target=ref,
                detail="Check pin captions on recovered outline",
            )
        )
        interpolate_captions(row, ch)
        seen = set()
        for i, job in enumerate(row):
            pin = job.get("pin")
            if job.get("idx") is not None:
                used.add(job["idx"])
            xy = job["xy"]
            g = job["group"]
            if g is None:
                g = _attach_point_to_wire(*xy, front["wires"], 0.36 * ch)
            valid = pin and pin not in seen
            seen.add(pin)
            d["terminals"].append(
                dict(
                    ref=ref,
                    pin=pin if valid else f"P{i+1}",
                    xy=list(map(float, xy)),
                    group=g,
                    evidence="body_edge",
                    role=(
                        "inferred_order"
                        if job.get("interpolated")
                        else ("printed_pin" if valid else "unprinted_pin")
                    ),
                )
            )


def interpolate_captions(row, ch):
    """Correct a single unread lead between two agreeing progressions."""
    counts = Counter(p.get("pin") for p in row)
    proposals = []
    for axis, sign in {(p["axis"], p["sign"]) for p in row}:
        side = sorted(
            (p for p in row if (p["axis"], p["sign"]) == (axis, sign)),
            key=lambda p: p["xy"][1 - axis],
        )
        for i in range(2, len(side) - 2):
            job = side[i]
            if job.get("pin") and counts[job["pin"]] == 1:
                continue
            neighbors = side[i - 2 : i] + side[i + 1 : i + 3]
            if not all(t.get("pin") and counts[t["pin"]] == 1 for t in neighbors):
                continue
            spacing = np.diff([t["xy"][1 - axis] for t in side[i - 2 : i + 3]])
            if min(spacing) < 0.8 * ch or np.ptp(spacing) > 0.18 * np.median(spacing):
                continue
            a, b, c, d = [int(p["pin"]) for p in neighbors]
            step = b - a
            if abs(step) in (1, 2) and d - c == step and c - b == 2 * step and b + step > 0:
                pin = str(b + step)
                if pin not in counts:
                    proposals.append((job, pin))
    claimed = Counter(p for _, p in proposals)
    for job, pin in proposals:
        if claimed[pin] == 1:
            job.update(pin=pin, interpolated=True)
