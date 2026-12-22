"""Reconcile independent observations on the same drawing."""

from collections import Counter, defaultdict
import re

import cv2
import numpy as np


def recover_rows(gray, components, terms, wires, ch):
    """Recover a collapsed terminal row using a verified peer on this sheet.

    The end leads anchor translation. Require the same value, the same
    printed contact pattern and independent conductors at all positions.
    Only transfer identity, never the donor's electrical membership.
    """
    grouped = defaultdict(list)
    for t in terms:
        grouped[t["ref"]].append(t)
    peers = defaultdict(list)
    for c in components:
        m = re.fullmatch(r"([A-Za-z]+)\d+[A-Za-z]?", c["ref"])
        if m and len(c.get("value") or "") >= 3:
            peers[m[1], c["value"]].append(c)
    tips = []
    for line, g in zip(wires["segments"], wires["groups"]):
        tips.extend([(line[:2], g), (line[2:], g)])
    if not tips:
        return
    from scipy.spatial import cKDTree

    tree = cKDTree([t[0] for t in tips])
    for family in peers.values():
        if len(family) < 2:
            continue
        for c in family:
            old = grouped[c["ref"]]
            if len(old) != 2 or any(t["role"] != "inferred_order" for t in old):
                continue
            axis = int(np.argmax(np.ptp([t["xy"] for t in old], axis=0)))
            other = 1 - axis
            old = sorted(old, key=lambda t: t["xy"][axis])
            ends = np.array([t["xy"] for t in old])
            if np.ptp(ends[:, other]) > 0.25 * ch:
                continue
            options = {}
            for peer in family:
                row = sorted(grouped[peer["ref"]], key=lambda t: t["xy"][axis])
                if not 3 <= len(row) <= 64 or any(t["role"] != "printed_pin" for t in row):
                    continue
                pins = tuple(t["pin"] for t in row)
                if not all(p.isdecimal() for p in pins) or len(set(pins)) != len(pins):
                    continue
                xy = np.array([t["xy"] for t in row])
                if np.ptp(xy[:, other]) > 0.25 * ch or np.min(np.diff(xy[:, axis])) < 0.75 * ch:
                    continue
                offset = ends - xy[[0, -1]]
                if np.ptp(offset, axis=0).max() > 0.3 * ch:
                    continue
                shift = np.rint(offset.mean(0)).astype(int)
                a, b, u, v = peer["box"]
                lo = np.floor(np.minimum(xy.min(0), [a, b])).astype(int)
                hi = np.ceil(np.maximum(xy.max(0), [u, v])).astype(int)
                pad = max(1, round(0.18 * ch))
                l, t = lo + shift - pad
                r, bot = hi + shift + pad
                if min(l, t, *lo) < 0 or r > gray.shape[1] or bot > gray.shape[0]:
                    continue
                src = gray[lo[1] : hi[1], lo[0] : hi[0]]
                if not src.size or src.std() < 1:
                    continue
                corr = cv2.matchTemplate(gray[t:bot, l:r], src, cv2.TM_CCOEFF_NORMED)
                _, score, _, delta = cv2.minMaxLoc(corr)
                if score < 0.85:
                    continue
                move = shift + np.array(delta) - pad
                distances, indices = tree.query(xy + move)
                contacts = [tips[j] for j in indices]
                if max(distances) > 0.32 * ch or len({g for pt, g in contacts}) != len(row):
                    continue
                if [contacts[j][1] for j in (0, -1)] != [t["group"] for t in old]:
                    continue
                options[pins] = contacts, peer, move
            if len(options) != 1:
                continue
            pins, (contacts, peer, move) = next(iter(options.items()))
            terms[:] = [t for t in terms if t["ref"] != c["ref"]]
            for pin, (pt, g) in zip(pins, contacts):
                terms.append(
                    dict(
                        ref=c["ref"],
                        pin=pin,
                        group=g,
                        xy=list(map(float, pt)),
                        role="inferred_order",
                        evidence="aligned_row",
                    )
                )
            c.update(
                category=peer["category"],
                box=(peer["box"] + np.tile(move, 2)).tolist(),
                center=(peer["center"] + move).tolist(),
            )
            c["flags"].append("aligned_row")


def reconcile_frames(frames, texts, ch, valid):
    """Prefer a centered, repeated token when a frame spans adjacent rows."""
    counts = Counter(x.get("text") for x in frames if x.get("valid_json"))
    for f in frames:
        if not f.get("tip_xy") or f.get("rotated") or not f.get("frame"):
            continue
        x, y = f["tip_xy"]
        a, b, u, v = f["frame"]
        if v - b < 2.35 * ch or abs((b + v) / 2 - y) < 0.55 * ch:
            continue
        choices = set()
        for t in texts:
            l, top, r, bot = t["box"]
            s = t.get("text")
            if (
                t.get("valid_json")
                and s
                and counts[s] >= 2
                and valid(s)
                and a <= l < r <= u
                and abs((top + bot) / 2 - y) < 0.28 * ch
                and 0.5 * ch < bot - top < 1.8 * ch
            ):
                choices.add(s)
        if len(choices) == 1:
            f["text"] = choices.pop()


def split_short(front, discovered):
    """Separate two disjoint stubs incorrectly fused across a device.

    One end must terminate on an explicit rail symbol and the other on
    an independent component. Do not split loops, branches, or crossings.
    """
    wires = front["wires"]
    ch = front["scale"].char_h
    segs = defaultdict(list)
    for line, g in zip(wires["segments"], wires["groups"]):
        segs[g].append(line)
    parts = defaultdict(list)
    nodes = defaultdict(list)
    for t in discovered["terminals"]:
        parts[t["ref"]].append(t)
        nodes[t["group"]].append(t)
    fresh = min([0, *segs]) - 1
    for pair in parts.values():
        if len(pair) != 2 or pair[0]["group"] != pair[1]["group"]:
            continue
        g = pair[0]["group"]
        if g is None or len(segs[g]) != 2 or len(nodes[g]) != 3:
            continue
        rail = [p for p in discovered["supply_tips"] if p["group"] == g]
        if len(rail) != 1 or any(f.get("group") == g for f in discovered["framed_labels"]):
            continue
        pts = np.array(segs[g]).reshape(2, 2, 2)
        axis = int(np.argmax(np.ptp(pts.reshape(-1, 2), axis=0)))
        if np.ptp(pts[:, :, 1 - axis]) > 0.25 * ch:
            continue
        idx = pts[:, :, axis].min(1).argsort()
        low, high = pts[idx[0]], pts[idx[1]]
        if high[:, axis].min() - low[:, axis].max() < 1.5 * ch:
            continue
        ends = sorted(pair, key=lambda t: t["xy"][axis])
        if (
            abs(ends[0]["xy"][axis] - low[:, axis].max()) > 0.25 * ch
            or abs(ends[1]["xy"][axis] - high[:, axis].min()) > 0.25 * ch
        ):
            continue
        outer = [low[low[:, axis].argmin()], high[high[:, axis].argmax()]]
        tip = [rail[0]["x"], rail[0]["y"]]
        neighbor = next(t for t in nodes[g] if t not in pair)
        for j in range(2):
            if (
                np.linalg.norm(outer[j] - neighbor["xy"]) < 0.25 * ch
                and np.linalg.norm(outer[1 - j] - tip) < 0.25 * ch
            ):
                neighbor["group"] = ends[j]["group"] = fresh
                fresh -= 1
                break


def read_collapsed(reader, image, components, terms, wires, ch, batch):
    """Validate an apparent two-pin side against intermediate wire ends.

    Each recovered contact needs an outward wire, a continuous stem into
    the same outline and a legible number in a regularly spaced sequence.
    """
    if not reader or not wires["segments"]:
        return
    by_ref = defaultdict(list)
    for t in terms:
        by_ref[t["ref"]].append(t)
    lines = np.array(wires["segments"], dtype=int).reshape(-1, 2, 2)
    proposals = []
    crops = []
    for c in components:
        row = by_ref[c["ref"]]
        if (
            c["category"] != "discrete_2pin"
            or len(row) != 2
            or any(t["role"] != "inferred_order" for t in row)
        ):
            continue
        xy = np.array([t["xy"] for t in row])
        axis = int(np.argmax(np.ptp(xy, axis=0)))
        k = 1 - axis
        if np.ptp(xy[:, axis]) < 2.4 * ch or np.ptp(xy[:, k]) > 0.24 * ch:
            continue
        a, b = np.sort(xy[:, axis])
        x = xy[:, k].mean()
        # Both leads must be on the same side of the detected body.
        delta = c["center"][k] - x
        if abs(delta) < 1.45 * ch:
            continue
        sign = int(np.sign(delta))
        near = np.where(
            (np.abs(lines[:, :, k] - x) < 0.32 * ch)
            & (lines[:, :, axis] >= a - 0.25 * ch)
            & (lines[:, :, axis] <= b + 0.25 * ch)
            & (np.abs(np.diff(lines[:, :, axis], axis=1)) < 0.16 * ch)
            & ((lines[:, :, k] - lines[:, ::-1, k]) * sign > 0.25 * ch)
        )
        candidates = sorted(
            (int(lines[i, j, axis]), int(lines[i, j, k]), wires["groups"][i]) for i, j in zip(*near)
        )
        if not 3 <= len(candidates) <= 32 or len(set(g for _, _, g in candidates)) != len(
            candidates
        ):
            continue
        if {row[0]["group"], row[1]["group"]} != {candidates[0][2], candidates[-1][2]}:
            continue
        gaps = np.diff([t[0] for t in candidates])
        pitch = float(np.median(gaps))
        if pitch < 0.9 * ch or np.max(abs(gaps - pitch)) > 0.2 * pitch:
            continue
        if len(crops) + len(candidates) > 48:
            break
        jobs = []
        for y, z, g in candidates:
            lo, hi = sorted((z + sign * 0.2 * ch, z + sign * min(3 * ch, abs(delta) * 0.58)))
            top = y - min(1.48 * ch, 0.9 * pitch)
            bot = y - 0.14 * ch
            box = (lo, top, hi, bot) if k == 0 else (top, lo, bot, hi)
            patch = image.crop(tuple(map(round, box)))
            jobs.append(patch.rotate(-90, expand=True) if k else patch)
        proposals.append((c, axis, candidates, len(crops)))
        crops.extend(jobs)
    if not crops:
        return
    results = reader.ocr_crops(crops, batch_size=batch)
    for c, axis, row, start in proposals:
        pins = [
            o.get("text") if o.get("valid_json") else None
            for o in results[start : start + len(row)]
        ]
        if not all(re.fullmatch(r"\d{1,4}", s or "") for s in pins):
            continue
        steps = np.diff(list(map(int, pins)))
        if abs(steps[0]) not in (1, 2) or np.ptp(steps):
            continue
        terms[:] = [t for t in terms if t["ref"] != c["ref"]]
        for pin, (y, x, g) in zip(pins, row):
            terms.append(
                dict(
                    ref=c["ref"],
                    pin=pin,
                    xy=[float(x), float(y)][:: 2 * axis - 1],
                    role="printed_pin",
                    group=g,
                    evidence="aligned_row",
                )
            )
        c["category"] = "ic_or_connector"
        c["flags"] = [f for f in c["flags"] if f != "unprinted_pin_order"] + ["aligned_row"]


def fill_rows(front, d):
    from topology_solver import _attach_point_to_wire

    ch = front["scale"].char_h
    ink = front["strong_ink"]
    by_ref = defaultdict(list)
    for t in d["terminals"]:
        by_ref[t["ref"]].append(t)
    for c in d["components"]:
        ts = by_ref[c["ref"]]
        if len(ts) < 8 or any(not t["pin"].isdecimal() for t in ts):
            continue
        pins = {int(t["pin"]) for t in ts}
        if len(pins) != len(ts) or min(pins) < 1 or max(pins) > 4 * len(ts):
            continue
        for axis in [0, 1]:
            k = 1 - axis
            xy = np.array([t["xy"] for t in ts])
            if np.ptp(xy[:, k]) < 1.5 * ch:
                continue
            midpoint = (np.min(xy[:, k]) + np.max(xy[:, k])) / 2
            sides = [[z for z in ts if (z["xy"][k] < midpoint) == left] for left in (True, False)]
            if (
                min(map(len, sides)) < 4
                or max(np.ptp([z["xy"][k] for z in row]) for row in sides) > 0.5 * ch
            ):
                continue
            ys = np.array(sorted(t["xy"][axis] for t in ts))
            gaps = np.diff(ys)
            gaps = gaps[gaps > 0.5 * ch]
            if not len(gaps):
                continue
            pitch = np.median(gaps)
            if not 0.85 * ch < pitch < 5 * ch:
                continue
            indexes = np.rint((ys - ys[0]) / pitch)
            if len(set(indexes)) < 4 or max(indexes) > 2 * len(ts):
                continue
            pitch, origin = np.polyfit(indexes, ys, 1)
            if np.max(abs(indexes * pitch + origin - ys)) > 0.2 * pitch:
                continue
            plans = []
            for side, row in enumerate(sides):
                xx = round(float(np.median([z["xy"][k] for z in row])))
                ids = [(round((z["xy"][axis] - origin) / pitch), int(z["pin"])) for z in row]
                fits = Counter((step, n - step * j) for j, n in ids for step in (-2, -1, 1, 2))
                (step, start), n = fits.most_common(1)[0]
                if n != len(ids):
                    continue
                plans.append((xx, step, start, ids))
            if len(plans) != 2 or plans[0][1] != plans[1][1]:
                continue
            if abs(plans[0][1]) == 2 and abs(plans[0][2] - plans[1][2]) != 1:
                continue
            for i, (x, step, start, ids) in enumerate(plans):
                boundary = round(c["box"][k + 2 * i])
                length = abs(x - boundary)
                if not 0.9 * ch < length < 6 * ch:
                    continue
                m = ink.T if axis == 0 else ink
                left, right = sorted((x, boundary))
                radius = max(1, round(0.14 * ch))
                for j in range(min(j for j, _ in ids) + 1, max(j for j, _ in ids)):
                    pin = start + step * j
                    if pin in pins or pin < 1:
                        continue
                    y = round(origin + pitch * j)
                    band = m[max(0, y - radius) : y + radius + 1, left:right]
                    if not band.size or not band.any(0).all() or band.mean() > 0.85:
                        continue
                    point = [x, y] if axis == 1 else [y, x]
                    group = _attach_point_to_wire(*point, front["wires"], 0.55 * ch)
                    # Independent pin caption ink above the outward lead.
                    y1 = max(0, round(y - min(1.45 * ch, 0.88 * pitch)))
                    mark = m[y1 : y - radius, left + radius : right - radius]
                    if mark.sum() < 0.9 * ch or mark.mean() > 0.65:
                        continue
                    if group is None:
                        continue
                    d["terminals"].append(
                        dict(
                            ref=c["ref"],
                            pin=str(pin),
                            role="inferred_order",
                            xy=point,
                            group=group,
                            evidence="interpolated_stem",
                        )
                    )
                    pins.add(pin)
                    if "interpolated_stem" not in c["flags"]:
                        c["flags"].append("interpolated_stem")
                        d["review_flags"].append(
                            dict(
                                code="interpolated_stem",
                                target=c["ref"],
                                detail="Check positions within the repeated pin grid",
                            )
                        )
            break


def complete_single_side(front, d):
    """Fill gaps only within an observed number progression on one side."""
    from topology_solver import _attach_point_to_wire

    ch = front["scale"].char_h
    mask = front["strong_ink"]
    by_ref = defaultdict(list)
    for t in d["terminals"]:
        by_ref[t["ref"]].append(t)
    for c in d["components"]:
        row = by_ref[c["ref"]]
        if c["category"] != "ic_or_connector" or not 3 <= len(row) <= 64:
            continue
        if any(
            t["role"] != "printed_pin" or not t["pin"].isdecimal() or len(t["pin"]) > 6 for t in row
        ):
            continue
        xy = np.array([t["xy"] for t in row])
        axis = int(np.argmax(np.ptp(xy, axis=0)))
        k = 1 - axis
        if np.ptp(xy[:, k]) > 0.28 * ch:
            continue
        row = sorted(row, key=lambda t: t["xy"][axis])
        nums = np.array([int(t["pin"]) for t in row])
        delta = np.diff(nums)
        if (delta == 0).any() or not ((delta > 0).all() or (delta < 0).all()):
            continue
        step = int(np.min(abs(delta)))
        if step not in [1, 2] or (delta % step).any():
            continue
        pos = abs(nums - nums[0]) // step
        if not len(row) <= pos[-1] < 1.8 * len(row):
            continue
        ys = np.array([t["xy"][axis] for t in row])
        slope, base = np.polyfit(pos, ys, 1)
        if not 0.95 * ch < slope < 5 * ch or np.max(abs(ys - (pos * slope + base))) > 0.15 * ch:
            continue
        x = round(float(np.median(xy[:, k])))
        boundary = round(c["box"][k + 2 * int(x > c["center"][k])])
        if not 0.85 * ch < abs(boundary - x) < 5 * ch:
            continue
        lo, hi = sorted((boundary, x))
        radius = max(1, round(0.12 * ch))
        m = mask if axis else mask.T
        for j in range(1, pos[-1]):
            if j in pos:
                continue
            y = round(base + j * slope)
            band = m[max(0, y - radius) : y + radius + 1, lo:hi]
            digits = m[
                max(0, y - round(min(0.8 * slope, 1.5 * ch))) : y - radius,
                lo + radius : hi - radius,
            ]
            if not band.size or not band.any(0).all() or band.mean() > 0.85 or digits.sum() < ch:
                continue
            pt = [x, y] if axis else [y, x]
            g = _attach_point_to_wire(*pt, front["wires"], 0.36 * ch)
            if g is None:
                continue
            pin = str(nums[0] + int(np.sign(delta[0])) * step * j)
            d["terminals"].append(
                dict(
                    ref=c["ref"],
                    xy=pt,
                    group=g,
                    pin=pin,
                    evidence="interpolated_stem",
                    role="inferred_order",
                )
            )
            if "interpolated_stem" not in c["flags"]:
                c["flags"].append("interpolated_stem")
                d["review_flags"].append(
                    dict(
                        code="interpolated_stem",
                        target=c["ref"],
                        detail="Check numbering between printed leads",
                    )
                )


def reconcile_duplicates(gray, components, terminals, flags, ch):
    """Correct duplicate OCR readings using two independently numbered peers.

    Compare the body and all contacts under translation. Do not propagate
    corrections, infer missing nets or assume a package numbering scheme.
    """
    groups = defaultdict(list)
    for t in terminals:
        groups[t["ref"]].append(t)
    exemplars = defaultdict(list)
    targets = []
    for c in components:
        value = c.get("value") or ""
        row = groups[c["ref"]]
        if c["category"] != "ic_or_connector" or len(value) < 3 or not 4 <= len(row) <= 128:
            continue
        if any(t["role"] != "printed_pin" or t["evidence"] != "body_edge" for t in row):
            continue
        if "duplicate_pin" in c["flags"]:
            targets.append(c)
        elif len(set(t["pin"] for t in row)) == len(row) and all(t["pin"].isdecimal() for t in row):
            exemplars[value, len(row)].append(c)
    for c in targets:
        row = groups[c["ref"]]
        peers = exemplars[c["value"], len(row)]
        if len(peers) < 2:
            continue
        points = np.array([t["xy"] for t in row])
        old = [t["pin"].split("_dup")[0] for t in row]
        l, top, r, b = map(round, c["box"])
        image = gray[top:b, l:r]
        if min(l, top) < 0 or not image.size or image.std() < 1:
            continue
        votes = Counter()
        for peer in peers:
            shift = np.subtract(c["center"], peer["center"])
            if (
                np.linalg.norm(shift) < ch
                or np.max(abs(np.subtract(c["box"], peer["box"]) - np.tile(shift, 2))) > 0.25 * ch
            ):
                continue
            other = groups[peer["ref"]]
            xy = np.array([t["xy"] for t in other]) + shift
            distances = np.linalg.norm(points[:, None, :] - xy[None, :, :], axis=2)
            valid = distances < 0.32 * ch
            if not (valid.sum(0) == 1).all() or not (valid.sum(1) == 1).all():
                continue
            pad = max(1, round(0.15 * ch))
            x, y = np.rint([l, top] - shift).astype(int)
            region = gray[max(0, y - pad) : y + b - top + pad, max(0, x - pad) : x + r - l + pad]
            if any(a < b_ for a, b_ in zip(region.shape, image.shape)):
                continue
            if cv2.matchTemplate(region, image, cv2.TM_CCOEFF_NORMED).max() < 0.80:
                continue
            pins = tuple(other[j]["pin"] for j in distances.argmin(1))
            votes[pins] += 1
        if len(votes) != 1 or sum(votes.values()) < 2:
            continue
        pins = next(iter(votes))
        if sum(p == q for p, q in zip(pins, old)) < 0.6 * len(old):
            continue
        for t, p in zip(row, pins):
            if t["pin"] != p:
                t.update(pin=p, role="inferred_order", evidence="aligned_row")
        c["flags"].remove("duplicate_pin")
        c["flags"].append("peer_consensus")
        flags[:] = [
            f for f in flags if not (f["target"] == c["ref"] and f["code"] == "duplicate_pin")
        ]
        flags.append(
            dict(
                code="peer_consensus",
                target=c["ref"],
                detail="Check pin numbers inferred from agreeing repeated symbols",
            )
        )


def reject_internal_marks(wires, components, terminals, flags, ch):
    """An isolated overbar inside a closed body cannot be an exterior lead."""
    groups = defaultdict(list)
    for seg, g in zip(wires["segments"], wires["groups"]):
        groups[g].append(seg)
    occupancy = Counter(t["group"] for t in terminals)
    rows = defaultdict(list)
    for t in terminals:
        rows[t["ref"]].append(t)
    for c in components:
        if "duplicate_pin" not in c["flags"] or c["category"] != "ic_or_connector":
            continue
        row = rows[c["ref"]]
        l, top, r, b = c["box"]
        if min(r - l, b - top) < 3 * ch or len(row) < 4:
            continue
        for t in row:
            g = t["group"]
            if (
                g is None
                or occupancy[g] != 1
                or len(groups[g]) != 1
                or "_dup" not in t["pin"]
                or t["evidence"] != "body_edge"
            ):
                continue
            base = t["pin"].split("_dup")[0]
            if not any(
                p["pin"] == base
                and max(l - p["xy"][0], p["xy"][0] - r, top - p["xy"][1], p["xy"][1] - b) > 0.5 * ch
                for p in row
            ):
                continue
            pts = np.asarray(groups[g][0]).reshape(2, 2)
            if np.linalg.norm(pts[0] - pts[1]) > 5 * ch:
                continue
            if all(min(x - l, r - x, y - top, b - y) > 0.25 * ch for x, y in [*pts, t["xy"]]):
                terminals.remove(t)
        if not any("_dup" in t["pin"] for t in terminals if t["ref"] == c["ref"]):
            c["flags"].remove("duplicate_pin")
            flags[:] = [
                f for f in flags if not (f["target"] == c["ref"] and f["code"] == "duplicate_pin")
            ]


def parallel_contacts(front, d):
    """Reassemble a split device with two independently shorted contact pairs.

    All four corners need distinct printed pin numbers, an actual full
    conductor on each side, and a single exterior designator at mid-span.
    """
    from orphan_parts import center

    ch = front["scale"].char_h
    wires = front["wires"]
    texts = [t for t in d["all_texts"] if t.get("valid_json") and t.get("text")]
    numbers = [(np.array(center(t)), t) for t in texts if re.fullmatch(r"\d{1,3}", t["text"])]
    if len(numbers) < 4:
        return
    lines = np.asarray(wires["segments"]).reshape(-1, 2, 2)
    if not len(lines):
        return
    rows = defaultdict(list)
    for z in d["terminals"]:
        rows[z["ref"]].append(z)
    removed = set()
    for c in d["components"]:
        ref = c["ref"]
        pair = rows[ref]
        if (
            ref in removed
            or len(pair) != 2
            or pair[0]["group"] is None
            or pair[0]["group"] != pair[1]["group"]
        ):
            continue
        points = np.array([z["xy"] for z in pair])
        axis = int(np.argmax(np.ptp(points, axis=0)))
        k = 1 - axis
        points = points[points[:, axis].argsort()]
        span = np.ptp(points[:, axis])
        if not 1.5 * ch < span < 6 * ch or np.ptp(points[:, k]) > 0.15 * ch:
            continue
        aligns = (
            np.max(abs(np.sort(lines[:, :, axis], axis=1) - points[:, axis]), axis=1) < 0.22 * ch
        )
        aligns &= np.ptp(lines[:, :, k], axis=1) < 0.12 * ch
        if not any(
            wires["groups"][i] == pair[0]["group"]
            and abs(lines[i, 0, k] - points[0, k]) < 0.22 * ch
            for i in np.where(aligns)[0]
        ):
            continue
        options = []
        for i in np.where(aligns)[0]:
            g = wires["groups"][i]
            delta = lines[i, 0, k] - points[0, k]
            if g == pair[0]["group"] or not 0.8 * span < abs(delta) < 3 * span:
                continue
            other = lines[i][lines[i, :, axis].argsort()]
            mid = (points[0, k] + other[0, k]) / 2
            captions = [
                t
                for t in texts
                if t["text"] == ref
                and abs(center(t)[k] - mid) < ch
                and 0
                < max(points[0, axis] - center(t)[axis], center(t)[axis] - points[1, axis])
                < 3 * ch
            ]
            if len(captions) != 1:
                continue
            pins = []
            for ends, sign in [(points, np.sign(delta)), (other, -np.sign(delta))]:
                for pt in ends:
                    tokens = [
                        t
                        for xy, t in numbers
                        if abs(xy[axis] - pt[axis]) < 1.1 * ch
                        and 0.3 * ch < (xy[k] - pt[k]) * sign < min(0.42 * abs(delta), 1.6 * ch)
                    ]
                    if len(tokens) == 1:
                        pins.append(tokens[0])
            if len(set(t["text"] for t in pins)) != 4:
                continue
            options.append((other, g, pins))
        if len(options) != 1:
            continue
        other, g, pins = options[0]
        # Only absorb a second fragment if both contacts match and its
        # supposed designator is visibly outside the paired device.
        occupied = [
            z
            for z in d["terminals"]
            if z["group"] == g and np.linalg.norm(other - z["xy"], axis=1).min() < 0.35 * ch
        ]
        if occupied:
            r = occupied[0]["ref"]
            if len(occupied) != 2 or len(rows[r]) != 2 or occupied[1]["ref"] != r:
                continue
            evidence = [t for t in texts if t["text"] == r]
            if not r.startswith("ANON_"):
                if (
                    len(evidence) != 1
                    or np.linalg.norm(other - center(evidence[0]), axis=1).min() < 4 * ch
                ):
                    continue
                d["used_text_indices"].discard(evidence[0]["idx"])
            removed.add(r)
        allpts = np.vstack([points, other])
        lo = allpts.min(0)
        hi = allpts.max(0)
        c.update(
            box=np.rint(np.r_[lo, hi]).astype(int).tolist(),
            center=((lo + hi) / 2).tolist(),
            category="ic_or_connector",
        )
        if "unprinted_pin_order" in c["flags"]:
            c["flags"].remove("unprinted_pin_order")
            d["review_flags"][:] = [
                z
                for z in d["review_flags"]
                if not (z["target"] == ref and z["code"] == "unprinted_pin_order")
            ]
        c["flags"].append("paired_contacts")
        d["review_flags"].append(
            dict(
                code="paired_contacts",
                target=ref,
                detail="Check the four printed contacts on paired conductors",
            )
        )
        for z in pair + occupied:
            d["terminals"].remove(z)
        for j, (pt, pin) in enumerate(zip(allpts, pins)):
            d["used_text_indices"].add(pin["idx"])
            d["terminals"].append(
                dict(
                    ref=ref,
                    pin=pin["text"],
                    group=pair[0]["group"] if j < 2 else g,
                    xy=pt.tolist(),
                    role="printed_pin",
                    evidence="paired_contacts",
                )
            )
        rows[ref] = d["terminals"][-4:]
    if removed:
        d["components"][:] = [c for c in d["components"] if c["ref"] not in removed]
        d["review_flags"][:] = [z for z in d["review_flags"] if z["target"] not in removed]


def complete_value_tokens(d,ch):
    """Restore a clipped final word using an independent local OCR token.

    Require a unique full spelling observed on multiple parts of the
    same type and pin count. Never extrapolate an unseen suffix.
    """
    counts = Counter(t["ref"] for t in d["terminals"])
    families = defaultdict(Counter)
    parts = []
    for c in d["components"]:
        match = re.fullmatch(r"([A-Za-z]+)\d+[A-Za-z]?", c["ref"])
        word = c.get("value") or ""
        if not match or len(word)<6 or counts[c["ref"]]<3:
            continue
        family=(match[1], counts[c["ref"]])
        families[family][word]+=1
        parts.append((c,family,word))
    for c,family,word in parts:
        candidates = [s for s,n in families[family].items()
                      if n>=2 and s.startswith(word) and len(word)<len(s)]
        if len(candidates)!=1:
            continue
        full=candidates[0]
        tail=re.split(r"[_\s\-./]+",full)[-1]
        if len(tail)==len(full) or len(tail)-(len(full)-len(word))<3:
            continue
        l,t,r,b=c["box"]
        for token in d["all_texts"]:
            if not token.get("valid_json") or token.get("text") not in (tail,full):
                continue
            x,y,u,v=token["box"]
            if max(t-v,y-b,l-u,x-r)>ch*max(2,len(word)) or v-y>2*ch:
                continue
            left=x if token["text"]==full else u-(u-x)*len(full)/len(tail)
            prefix=re.split(r"[_\s\-./]+",full)[0]
            starts=[a["box"][0] for a in d["all_texts"] if a.get("valid_json") and
                    len(prefix)>=3 and a.get("text")==prefix and abs(a["box"][1]-y)<.25*ch
                    and abs(a["box"][0]-left)<.25*(u-left) and a["box"][2]<x]
            if len(starts)==1:
                left=starts[0]
            if (abs((y+v)/2-c["center"][1])<ch and min(abs(left-r),abs(u-l))<2*ch
                  or abs((left+u)/2-c["center"][0])<1.5*ch and min(abs(y-b),abs(v-t))<2*ch):
                c["value"]=full
                d["used_text_indices"].add(token["idx"])
                break
