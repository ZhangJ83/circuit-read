"""Resolve repeated captions anchored at wire ends or bare connector stems."""

from collections import Counter, defaultdict
import re
import cv2
import numpy as np


def compound_labels(texts, used, ch):
    """Join separated words only if the full spelling occurs independently."""
    candidates = [
        t for t in texts if t.get("valid_json") and t.get("text") and t["idx"] not in used
    ]
    names = {re.sub(r"^\d+\s+", "", t["text"]) for t in candidates}
    prefixes = {s.split("_", 1)[0] for s in names if "_" in s}
    for left in candidates:
        if left["text"] not in prefixes or left["idx"] in used:
            continue
        a, b, u, v = left["box"]
        for right in candidates:
            x, y, r, z = right["box"]
            if not 0 < x - u < 1.25 * ch or abs(y + z - b - v) > 0.45 * ch:
                continue
            full = left["text"] + "_" + right["text"]
            if full in names and right["idx"] not in used:
                left.update(text=full, box=[a, min(b, y), r, max(v, z)])
                used.add(right["idx"])
                break


def bare_headers(front, d):
    """Look for aligned, numbered lead strokes without a surrounding frame."""
    from topology_solver import _attach_point_to_wire

    ch = front["scale"].char_h
    ink = front["strong_ink"].astype(np.uint8)
    known = {c["ref"] for c in d["components"]}
    texts = d["all_texts"]
    refs = [
        t
        for t in texts
        if t["text"] not in known
        and t.get("valid_json")
        and re.fullmatch(r"[A-Z]{1,3}\d{1,5}", t.get("text") or "")
    ]
    if not refs:
        return
    numbers = []
    for t in texts:
        match = re.fullmatch(r"(\d{1,4})(?:\s+(\S+))?", t.get("text") or "")
        if not match or not t.get("valid_json"):
            continue
        a, b, u, v = t["box"]
        if v - b > 2 * ch:
            continue
        numbers.append((a if match[2] else (a + u) / 2, (b + v) / 2, int(match[1]), t))
    if len(numbers) < 5:
        return
    # A collinear run can extend past a row's common endpoint if a wire
    # is attached. Use the modal short span for contact coordinates.
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, round(2.1 * ch)), np.uint8))
    lines = [
        tuple(map(int, (x, x + w - 1, y + h // 2)))
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(bars)[2][1:]
        if h < 0.45 * ch
    ]
    for rt in refs:
        if rt["text"] in known:
            continue
        a, b, u, v = rt["box"]
        x = (a + u) / 2
        for sign in (1, -1):
            near = [
                (l if sign == 1 else r, r - l, y)
                for l, r, y in lines
                if abs((l if sign == 1 else r) - x) < 1.2 * ch and v < y < v + 75 * ch
            ]
            if len(near) < 5:
                continue
            near.sort(key=lambda z: z[2])
            if near[0][2] - v > 5 * ch:
                continue
            y0 = near[0][2]
            mode = np.median([p[0] for p in near[:5]])
            group = []
            for q in near:
                if abs(q[0] - mode) > 0.25 * ch:
                    continue
                if group and q[2] - group[-1][2] > 4 * ch:
                    break
                group.append(q)
            if len(group) < 5 or len(group) > 48:
                continue
            spans = np.array([q[1] for q in group])
            length = np.median(spans)
            gaps = np.diff([p[2] for p in group])
            if (
                not 2 * ch < length < 6 * ch
                or np.mean(abs(spans - length) < 0.25 * ch) < 0.6
                or gaps.min() < 1.1 * ch
                or np.ptp(gaps) > 0.22 * np.median(gaps)
            ):
                continue
            observed = []
            for i, (px, w, y) in enumerate(group):
                nums = [
                    (num, t)
                    for nx, ny, num, t in numbers
                    if 0.5 * ch < (nx - px) * sign < length - 0.1 * ch
                    and 0.2 * ch < y - ny < 1.5 * ch
                ]
                if len(nums) == 1:
                    observed.append((i, *nums[0]))
            if len(observed) < max(4, 0.7 * len(group)):
                continue
            fits = Counter((step, n - step * i) for i, n, _ in observed for step in (1, -1, 2, -2))
            (step, start), support = fits.most_common(1)[0]
            if support < len(observed) or min(start, start + (len(group) - 1) * step) < 1:
                continue
            points = [(round(px + sign * length), y) for px, _, y in group]
            if any(
                min(np.linalg.norm(np.subtract(q, z["xy"])) for q in points) < 0.6 * ch
                for z in d["terminals"]
            ):
                continue
            # A projecting mark, thicker than the stem itself, must
            # repeat at the same end of the lines.
            marks = 0
            for px, _, y in group:
                rr = round(0.23 * ch)
                cols = px + sign * np.arange(round(0.9 * ch))
                profile = ink[y - rr : y + rr + 1, cols].sum(0)
                if np.max(profile) >= 1.6 * max(1, np.median(profile[-max(1, rr) :])):
                    marks += 1
            if marks < 0.7 * len(group):
                continue
            ref = rt["text"]
            known.add(ref)
            d["used_text_indices"].add(rt["idx"])
            for _, _, token in observed:
                if token["text"].isdigit():
                    d["used_text_indices"].add(token["idx"])
            y1 = group[-1][2]
            d["components"].append(
                dict(
                    ref=ref,
                    value="",
                    center=[x, (y0 + y1) / 2],
                    box=[int(x - ch / 2), y0, int(x + ch / 2), y1],
                    category="ic_or_connector",
                    status="ok",
                    flags=["numbered_stems"],
                )
            )
            for i, (px, y) in enumerate(points):
                g = _attach_point_to_wire(px, y, front["wires"], 0.35 * ch)
                d["terminals"].append(
                    dict(
                        ref=ref,
                        pin=str(start + step * i),
                        xy=[px, y],
                        group=g,
                        role=(
                            "printed_pin"
                            if any(j == i for j, _, _ in observed)
                            else "inferred_order"
                        ),
                        evidence="numbered_stems",
                    )
                )
            d["review_flags"].append(
                dict(code="numbered_stems", target=ref, detail="Check recovered stem sequence")
            )
            break


def local_contacts(discovered, ch, valid):
    """Associate a repeated label directly touching an isolated new pin."""
    used = discovered["used_text_indices"]
    texts = [
        t
        for t in discovered["all_texts"]
        if t.get("valid_json") and t.get("text") and t["idx"] not in used
    ]
    by_name = defaultdict(list)
    for t in texts:
        name = re.sub(r"^\d+\s+", "", t["text"])
        if valid(name):
            by_name[name].append(t)
    terms = discovered["terminals"]
    new = {
        c["ref"]
        for c in discovered["components"]
        if set(c["flags"]) & {"numbered_stems", "outline_recovery"}
    }
    fresh = min([0, *(t["group"] for t in terms if t.get("group") is not None)]) - 1
    for t in terms:
        if t["ref"] not in new or t.get("group") is not None:
            continue
        x, y = t["xy"]
        matches = set()
        for name, boxes in by_name.items():
            if len(boxes) < 2:
                continue
            for token in boxes:
                a, b, u, v = token["box"]
                if (
                    max(a - x, x - u, 0) < 0.52 * ch
                    and -0.25 * ch < y - v < 0.7 * ch
                    and b < y
                    and any(
                        abs(q["box"][1] - b) > 2 * ch or abs(q["box"][0] - a) > 5 * ch
                        for q in boxes
                    )
                ):
                    matches.add(name)
        if len(matches) == 1:
            t["group"] = fresh
            yield fresh, matches.pop()
            fresh -= 1


def displaced_captions(d, ch):
    """Resolve a stacked field stolen from an adjacent orthogonal part.

    One pair of fields must be centered above a horizontal symbol, the
    other left aligned beside its vertical neighbor. Avoid reassignment
    from a unique printed reference on the neighbor.
    """
    from orphan_parts import center

    parts = d["components"]
    terms = defaultdict(list)
    tokens = defaultdict(list)
    for t in d["all_texts"]:
        if t.get("text") and t.get("valid_json"):
            tokens[t["text"]].append(t)
    for t in d["terminals"]:
        terms[t["ref"]].append(t)
    claimed = {c["ref"] for c in parts}
    free = [
        t
        for name, entries in tokens.items()
        if name not in claimed and re.fullmatch(r"[A-Z]{1,3}\d+", name)
        for t in entries
    ]

    def orientation(c, axis):
        pair = terms[c["ref"]]
        if len(pair) != 2 or c["category"] != "discrete_2pin":
            return False
        diff = np.abs(np.subtract(pair[0]["xy"], pair[1]["xy"]))
        return diff[axis] > 2 * ch and diff[1 - axis] < 0.3 * ch

    for h in parts:
        old = h["ref"]
        if (
            not orientation(h, 0)
            or not re.fullmatch(r"[A-Z]{1,3}\d+", old)
            or len(tokens[old]) != 1
        ):
            continue
        token = tokens[old][0]
        x, y = h["center"]
        a, b = center(token)
        if b < y + 0.55 * ch or b > y + 2.5 * ch or abs(a - x) > 2 * ch:
            continue
        side_values = [
            s
            for s in tokens[h.get("value")]
            if abs(s["box"][0] - token["box"][0]) < 0.48 * ch
            and 0.7 * ch < center(s)[1] - b < 2.2 * ch
        ]
        if len(side_values) != 1:
            continue
        vertical = [
            v
            for v in parts
            if orientation(v, 1)
            and v["ref"] != old
            and 0.9 * ch < a - v["center"][0] < 3.8 * ch
            and abs(v["center"][1] - (b + center(side_values[0])[1]) / 2) < 0.7 * ch
            and (len(tokens[v["ref"]]) > 1 or v["ref"].startswith("ANON_"))
        ]
        if len(vertical) != 1:
            continue
        choices = []
        for t in free:
            new = t["text"]
            if new in claimed:
                continue
            u, v = center(t)
            if abs(u - x) > 1.2 * ch or not 2 * ch < y - v < 4.5 * ch:
                continue
            for text, entries in tokens.items():
                if not any(k.isdigit() for k in text) or len(text) < 2 or text in claimed:
                    continue
                for field in entries:
                    fx, fy = center(field)
                    if (
                        abs(fx - u) < 0.5 * ch
                        and 0.8 * ch < fy - v < 2.4 * ch
                        and y - 2 * ch < fy < y - 0.65 * ch
                    ):
                        choices.append((t, field))
        if len(choices) != 1:
            continue
        rt, val = choices[0]
        new = rt["text"]
        neighbor = vertical[0]
        other = neighbor["ref"]
        for t in terms[old]:
            t["ref"] = new
        for t in terms[other]:
            t["ref"] = old
        terms[new], terms[old] = terms[old], terms.pop(other)
        neighbor.update(ref=old, value=h["value"], status=h["status"])
        h.update(ref=new, value=val["text"])
        for flag in d["review_flags"]:
            if flag["target"] in (old, other):
                flag["target"] = new if flag["target"] == old else old
                flag["detail"] = "Check reassigned field stack"
        for t in (rt, val, token, side_values[0]):
            d["used_text_indices"].add(t["idx"])
        claimed.add(new)
