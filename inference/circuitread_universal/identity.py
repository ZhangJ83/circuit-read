"""Image-space checks for ambiguous identities, repeated leads and passive arrays."""

from collections import Counter, defaultdict
from math import hypot
import re
import cv2
import numpy as np


def cathode_index(gray, terminals, scale):
    """Find a bar followed by the narrow end of a symmetric wedge.

    Measure both sides of the lead axis, so lettering or an emission
    arrow on just one side cannot determine polarity.
    """
    a, b = np.array([t["xy"] for t in terminals], dtype=float)
    axis = b - a
    if np.linalg.norm(axis) < scale.px(20):
        return None
    normal = np.array([-axis[1], axis[0]])
    y, x = np.mgrid[-14:14, :48]
    coords = a + ((x[..., None] + 0.5) * axis + (y[..., None] + 0.5) * normal) / 48
    patch = cv2.remap(
        gray, coords.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    bg, ink = np.percentile(patch, [90, 5])
    if bg - ink < 22:
        return None
    mask = patch < bg - 0.24 * (bg - ink)
    radii = np.arange(14)[:, None]
    widths = np.minimum((mask[14:] * radii).max(0), (mask[13::-1] * radii).max(0))
    if min(widths[13:20].max(), widths[28:35].max()) < 5:
        return None
    left, right = np.median(widths[19:23]), np.median(widths[25:29])
    if abs(left - right) < 1.8 or min(left, right) > 6:
        return None
    if np.median(widths[22:26]) > max(left, right) + 1:
        return None
    return int(left > right)


def orient_discretes(gray, components, terminals, scale):
    by_ref = defaultdict(list)
    for t in terminals:
        by_ref[t["ref"]].append(t)
    for c in components:
        ref = c["ref"]
        pair = by_ref[ref]
        if len(pair) != 2 or c["category"] != "discrete_2pin":
            continue
        if re.fullmatch(r"(?:D|LED|ZD)\d+[A-Za-z]?", ref, re.I):
            if {t["pin"] for t in pair} in ({"A", "K"}, {"+", "-"}):
                continue
            first = cathode_index(gray, pair, scale)
            if first is None:
                continue
            for j, t in enumerate(pair):
                t.update(pin="1" if j == first else "2", role="inferred_order")
        elif re.fullmatch(r"[RCL]\d+[A-Za-z]?", ref, re.I):
            if {t["pin"] for t in pair} == {"1", "2"}:
                continue
            # A partial transistor caption next to a passive is not a pin.
            if not set(t["pin"] for t in pair) & {"C", "E", "B", "G", "D", "S"}:
                continue
            axis = int(np.argmax(np.abs(np.subtract(pair[0]["xy"], pair[1]["xy"]))))
            for j, t in enumerate(sorted(pair, key=lambda t: t["xy"][axis]), 1):
                t.update(pin=str(j), role="inferred_order")


def split_arrays(components, terminals, texts, ch, reader=None, image=None, batch=4):
    """Separate opposed leads only with independent, aligned printed references."""
    by_ref = defaultdict(list)
    used = {c["ref"] for c in components}
    for t in terminals:
        by_ref[t["ref"]].append(t)
    jobs = []
    added = []
    for c in components:
        match = re.fullmatch(r"([RCL])\d+", c["ref"], re.I)
        terms = by_ref[c["ref"]]
        if not match or len(terms) < 4 or len(terms) % 2 or len(terms) > 80:
            continue
        prefix = match.group(1)
        for axis in [0, 1]:
            along = 1 - axis
            order = sorted(terms, key=lambda t: t["xy"][along])
            rows = [
                sorted(order[j : j + 2], key=lambda t: t["xy"][axis]) for j in range(0, len(order), 2)
            ]
            ends = np.array([[t["xy"] for t in row] for row in rows])
            if np.max(np.ptp(ends[:, :, axis], axis=0)) > 0.55 * ch:
                continue
            if np.max(np.ptp(ends[:, :, along], axis=1)) > 0.35 * ch:
                continue
            centers = ends.mean(1)
            pitch = np.diff(centers[:, along])
            if pitch.min() < 0.7 * ch or pitch.max() > 4 * ch:
                continue
            lengths = np.ptp(ends[:, :, axis], axis=1)
            if lengths.min() < 1.7 * ch or lengths.max() > 10 * ch:
                continue
            candidates = []
            for t in texts:
                ref = t.get("text") or ""
                if not re.fullmatch(prefix + r"\d+", ref) or (ref in used and ref != c["ref"]):
                    continue
                x, y, u, v = t["box"]
                mid = np.array([(x + u) / 2, (y + v) / 2])
                off = mid - centers
                j = np.argmin(abs(off[:, along] + 0.45 * ch))
                lateral = abs(off[j, axis])
                if lateral > lengths[j] * 0.5 + 3 * ch or abs(off[j, along]) > 1.1 * ch:
                    continue
                cost = abs(off[j, along] + 0.45 * ch) + 0.15 * lateral
                candidates.append((cost, int(j), ref))
            refs = {}
            for cost, j, ref in sorted(candidates):
                if j not in refs and ref not in refs.values():
                    refs[j] = ref
            if len(refs) < max(2, 0.6 * len(rows)) or c["ref"] not in refs.values():
                continue
            anchors = []
            for j, s in refs.items():
                boxes = [t["box"] for t in texts if t.get("text") == s]
                if boxes:
                    box = min(boxes, key=lambda b: hypot(b[0] - centers[j, 0], b[1] - centers[j, 1]))
                    anchors.append(np.subtract(box, [*centers[j], *centers[j]]))
            delta = np.median(anchors, axis=0) if anchors else None
            # Do not invent a designator to fill an unreadable position.
            for j, row in enumerate(rows):
                ref = refs.get(j)
                if ref is None:
                    suffix = 1
                    while f"ANON_{suffix}" in used:
                        suffix += 1
                    ref = f"ANON_{suffix}"
                used.add(ref)
                p = centers[j]
                radius = np.full(2, 0.48 * ch)
                radius[axis] = lengths[j] * 0.33
                item = dict(
                    c,
                    ref=ref,
                    center=p.tolist(),
                    box=np.r_[p - radius, p + radius].astype(int).tolist(),
                    category="discrete_2pin",
                    status="anonymous" if j not in refs else "ok",
                    flags=["array_split", "unprinted_pin_order"],
                    value="",
                )
                if reader is not None and len(jobs) < 64:
                    # Crop inside the plate/outline rather than including
                    # the next row's lettering in a large region prompt.
                    radius[axis] = lengths[j] * 0.276
                    radius[along] = min(0.53 * ch, 0.33 * float(np.median(pitch)))
                    box = tuple(np.rint(np.r_[p - radius, p + radius]).astype(int))
                    crop = image.crop(box)
                    if axis:
                        crop = crop.rotate(-90, expand=True)
                    jobs.append((ref, "value", crop, prefix))
                    if j not in refs and delta is not None:
                        box = delta + [*p, *p] + ch * np.array([-0.15, -0.03, 0.56, 0.05])
                        jobs.append((ref, "ref", image.crop(tuple(np.rint(box).astype(int))), prefix))
                for k, t in enumerate(row, 1):
                    t.update(ref=ref, pin=str(k), role="inferred_order", evidence="split_pair")
                if ref == c["ref"]:
                    item["value"] = c["value"]
                    c.update(item)
                else:
                    added.append(item)
            break
    components.extend(added)
    if jobs:
        items = {c["ref"]: c for c in components}
        changes = {}
        results = reader.ocr_crops([job[2] for job in jobs], batch_size=batch)
        for (ref, field, _, prefix), result in zip(jobs, results):
            text = result.get("text") or ""
            if not result.get("valid_json"):
                continue
            if field == "ref" and text not in used and re.fullmatch(prefix + r"\d+", text):
                changes[ref] = text
                used.add(text)
            elif field == "value" and re.fullmatch(r"\d+(?:[.,]\d+)?[a-zA-ZµΩ]{0,3}\d*", text):
                items[ref]["value"] = text
        for old, new in changes.items():
            items[old].update(ref=new, status="ok")
            for t in terminals:
                if t["ref"] == old:
                    t["ref"] = new


def clean_contacts(parts, ch):
    """Suppress short interior caption strokes paired with a real outer lead."""
    for part in parts:
        stems = part.get("stems", [])
        if len(stems) < 3:
            continue
        x, y, u, v = part["box"]
        inside = []
        for t in stems:
            a, b = t["xy"]
            if not (x < a < u and y < b < v):
                continue
            for other in stems:
                px, py = other["xy"]
                horizontal = abs(py - b) < 0.32 * ch and (px < x < a or a < u < px)
                vertical = abs(px - a) < 0.32 * ch and (py < y < b or b < v < py)
                if (horizontal or vertical) and hypot(px - a, py - b) < 3.5 * ch:
                    if (
                        str(t.get("pin_text") or "").isdigit()
                        and not str(other.get("pin_text") or "").isdigit()
                    ):
                        other.update(pin_text=t["pin_text"], pin_valid=True)
                    inside.append(t)
                    break
        for t in stems:
            if t.get("wire_group") is not None or t in inside:
                continue
            for other in stems:
                if (
                    not t.get("side")
                    or t["side"] != other.get("side")
                    or other.get("wire_group") is None
                ):
                    continue
                axis = int(t["side"] in ("top", "bottom"))
                delta = np.abs(np.subtract(t["xy"], other["xy"]))
                if delta[1 - axis] < 0.42 * ch and 0.25 * ch < delta[axis] < 1.65 * ch:
                    if (
                        str(t.get("pin_text") or "").isdigit()
                        and not str(other.get("pin_text") or "").isdigit()
                    ):
                        other.update(pin_text=t["pin_text"], pin_valid=True)
                    inside.append(t)
                    break
        if len(stems) - len(inside) >= 2:
            stems[:] = [t for t in stems if t not in inside]


def pin_progressions(parts, ch):
    """Fit regular rows using the contact coordinates even on a broken core."""
    for part in parts:
        stems = part.get("stems", [])
        if len(stems) < 3 or any(t.get("sequence_verified") for t in stems):
            continue
        votes = {}
        for axis in (0, 1):
            bands = []
            for t in sorted(stems, key=lambda t: t["xy"][axis]):
                if not bands or t["xy"][axis] - bands[-1][0]["xy"][axis] > 0.42 * ch:
                    bands.append([])
                bands[-1].append(t)
            for row in bands:
                n = len(row)
                if n < 3:
                    continue
                row.sort(key=lambda t: t["xy"][1 - axis])
                gaps = np.diff([t["xy"][1 - axis] for t in row])
                pitch = np.median(gaps)
                steps = np.rint(gaps / max(pitch, 1)).astype(int)
                if (
                    pitch < 0.6 * ch
                    or steps.min() < 1
                    or steps.max() > 3
                    or max(abs(gaps - steps * pitch)) > 0.23 * pitch
                ):
                    continue
                positions = [0, *np.cumsum(steps).tolist()]
                values = [str(t.get("pin_text") or "") for t in row]
                if len(set(values)) == n and all(s.isdigit() for s in values) and steps.max() == 1:
                    continue
                candidates = Counter()
                for i, s in enumerate(values):
                    if not s.isdecimal() or len(s) > 4:
                        continue
                    for step in (1, -1, 2, -2):
                        start = int(s) - positions[i] * step
                        if min(start, start + positions[-1] * step) > 0:
                            candidates[start, step] += 1
                top = candidates.most_common(2)
                if not top or top[0][1] < max(2 if n <= 4 else 3, 0.45 * n):
                    continue
                if len(top) > 1 and top[0][1] == top[1][1]:
                    continue
                first, step = top[0][0]
                proposed = [str(first + i * step) for i in positions]
                outside = {t.get("pin_text") for t in stems if t not in row}
                if len(outside.intersection(proposed)) > 0:
                    continue
                for t, s in zip(row, proposed):
                    votes.setdefault(id(t), set()).add(s)
        for t in stems:
            options = votes.get(id(t), set())
            if len(options) == 1:
                t.update(pin_text=next(iter(options)), pin_valid=True, sequence_verified=True)


def verify_stems(reader, image, parts, ch, batch):
    """Read along the outward stem, excluding inner names and adjacent rows."""
    jobs = []
    for part in parts:
        stems = part.get("stems", [])
        if not 3 <= len(stems) <= 64:
            continue
        values = Counter(t.get("pin_text") for t in stems)

        def shifted(t):
            box = t.get("pin_box")
            if box is None or not t.get("side"):
                return False
            axis = int(t["side"] in ("left", "right"))
            return (box[axis] + box[axis + 2]) * 0.5 > t["xy"][axis] + 0.05 * ch or box[axis + 2] - box[
                axis
            ] > 1.8 * ch

        if (
            len(values) == len(stems)
            and all(str(s or "").isdigit() for s in values)
            and not any(map(shifted, stems))
        ):
            continue
        center = np.median(np.array([t["xy"] for t in stems]), axis=0)
        for t in stems:
            if t.get("sequence_verified"):
                continue
            old = t.get("pin_text")
            if old and old.isdigit() and values[old] == 1 and len(old) > 1:
                continue
            x, y = t["xy"]
            side = t.get("side")
            if side not in ("left", "right", "top", "bottom"):
                continue
            # If the core is fragmented, recover orientation from the aligned leads.
            nx = sum(abs(s["xy"][0] - x) < 0.36 * ch for s in stems)
            ny = sum(abs(s["xy"][1] - y) < 0.36 * ch for s in stems)
            if nx >= 3 and ny < nx and abs(center[0] - x) > ch:
                side = "left" if x < center[0] else "right"
            if ny >= 3 and nx < ny and abs(center[1] - y) > ch:
                side = "top" if y < center[1] else "bottom"
            vertical = side in ("top", "bottom")
            sign = 1 if side in ("left", "top") else -1
            a, b = (y, x) if vertical else (x, y)
            boundary = part["box"][{"left": 0, "top": 1, "right": 2, "bottom": 3}[side]]
            distance = (boundary - a) * sign
            length = (
                distance
                if 1.1 * ch < distance < 4.5 * ch
                else min(3.5 * ch, max(1.65 * ch, t.get("stem_len") or 0))
            )
            lo, hi = sorted((a + sign * 0.06 * ch, a + sign * (length - 0.08 * ch)))
            top, bottom = b - 1.37 * ch, b - 0.1 * ch
            box = (top, lo, bottom, hi) if vertical else (lo, top, hi, bottom)
            crop = image.crop(tuple(map(round, box)))
            if vertical:
                crop = crop.rotate(-90, expand=True)
            jobs.append((t, crop, values, shifted(t)))
    jobs = jobs[:72]
    if not jobs:
        return
    for (t, _, counts, displaced), res in zip(
        jobs, reader.ocr_crops([job[1] for job in jobs], batch_size=batch)
    ):
        s = res.get("text") or ""
        if res.get("valid_json") and re.fullmatch(r"[1-9]\d{0,3}", s):
            old = t.get("pin_text")
            if (
                not old
                or displaced
                or counts[old] > 1
                or not old.isdigit()
                or (len(s) > len(old) and s.endswith(old))
            ):
                t.update(pin_text=s, pin_valid=True)


def align_reference_rows(reader, image, parts, refs, plan, pairs, ch, batch):
    """Use consensus lettering offsets to break a cascade of displaced matches."""
    jobs = []
    handled = set()
    for axis in (0, 1):
        rows = []
        for j in sorted(range(len(parts)), key=lambda i: parts[i]["center"][1 - axis]):
            part = parts[j]
            if part.get("category") != "discrete_2pin" or len(part["terminals"]) != 2:
                continue
            if (
                not rows
                or abs(part["center"][1 - axis] - parts[rows[-1][0]]["center"][1 - axis]) > 0.6 * ch
            ):
                rows.append([])
            rows[-1].append(j)
        for row in rows:
            if len(row) < 4:
                continue
            pool = defaultdict(list)
            for j in row:
                pt = parts[j]["center"]
                for r in refs:
                    m = re.fullmatch(r"([A-Z]{1,3})\d+[A-Z]?", r["text"])
                    if not m or r["rotated"]:
                        continue
                    a, b, c, d = r["box"]
                    delta = (a - pt[0], (b + d) / 2 - pt[1])
                    if hypot(*delta) < 6 * ch:
                        pool[m[1]].append((j, delta, r))
            for prefix, options in pool.items():
                if len(options) < 3:
                    continue
                good = [a for a in options if a[2]["text"] == plan[a[0]]["ref"]]
                if len(good) < 3:
                    continue
                offset = np.median([a[1] for a in good], axis=0)
                match = {j: r for j, delta, r in options if np.linalg.norm(delta - offset) < 0.77 * ch}
                if len(match) < max(3, 0.5 * len(row)):
                    continue
                widths = [r["box"][2] - r["box"][0] for r in match.values()]
                width = max(widths) + 0.95 * ch
                for j in row:
                    if j in handled or (j in match and plan[j]["ref"] == match[j]["text"]):
                        continue
                    if plan[j]["ref"] and not plan[j]["ref"].startswith(prefix):
                        continue
                    x, y = np.add(parts[j]["center"], offset)
                    if min(x, y) < ch or max(x + width - image.width, y + ch - image.height) > 0:
                        continue
                    crop = image.crop(
                        (
                            round(x - 0.45 * ch),
                            round(y - 0.79 * ch),
                            round(x + width),
                            round(y + 0.79 * ch),
                        )
                    )
                    jobs.append((j, crop, prefix, match.get(j)))
                    handled.add(j)
    jobs = jobs[:32]
    if not jobs:
        return
    proposals = {}
    for (j, _, prefix, r), res in zip(jobs, reader.ocr_crops([q[1] for q in jobs], batch_size=batch)):
        s = res.get("text") or ""
        if r:
            proposals[j] = r["text"]
        elif res["valid_json"] and re.fullmatch(prefix + r"\d+[A-Z]?", s):
            proposals[j] = s
    # Only apply a collision-free reassignment, including moves along chains.
    while proposals:
        used = Counter(p["ref"] for i, p in plan.items() if i not in proposals)
        used.update(proposals.values())
        collisions = [j for j, s in proposals.items() if used[s] > 1]
        if not collisions:
            break
        for j in collisions:
            proposals.pop(j)
    for j, s in proposals.items():
        if plan[j]["ref"] == s:
            continue
        plan[j].update(ref=s, src=0, orig=s, extra=["aligned_ref"])
        if j in pairs and pairs[j][0] != s:
            pairs.pop(j)


def join_fragments(components, terms, texts, ch, used, reader=None, image=None, batch=4):
    """Join parallel fragments only with four distinct printed pin numbers."""
    by_ref = defaultdict(list)
    for t in terms:
        by_ref[t["ref"]].append(t)
    pieces = [c for c in components if len(by_ref[c["ref"]]) == 2 and c["category"] == "discrete_2pin"]
    tokens = [
        t for t in texts if t.get("valid_json") and re.fullmatch(r"[1-9]\d?", t.get("text") or "")
    ]
    if len(tokens) < 4:
        return
    removed = set()
    for left in pieces:
        ref = left["ref"]
        if ref.startswith("ANON_") or "_DUP" in ref or ref in removed:
            continue
        for right in pieces:
            partner = right["ref"]
            if partner in removed or partner == ref:
                continue
            if not (partner.startswith(ref + "_DUP") or partner.startswith("ANON_")):
                continue
            l, t, r, b = left["box"]
            x, y, u, v = right["box"]
            if max(l - u, x - r, t - v, y - b) > 1.7 * ch:
                continue
            if partner.startswith("ANON_"):
                a1, a2 = left.get("value", ""), right.get("value", "")
                if (
                    not a1
                    or not a2
                    or min(len(a1), len(a2)) < 3
                    or not (a1.startswith(a2) or a2.startswith(a1))
                ):
                    continue
            contacts = by_ref[ref] + by_ref[partner]
            xy = np.array([q["xy"] for q in contacts])
            axis = int(np.argmax(np.ptp(xy[:2], axis=0)))
            other = 1 - axis
            if (
                np.ptp(xy[:2, other]) > 0.42 * ch
                or np.ptp(xy[2:, other]) > 0.42 * ch
                or np.ptp(xy[:, other]) < 2 * ch
                or np.max(abs(np.sort(xy[:2, axis]) - np.sort(xy[2:, axis]))) > 0.6 * ch
            ):
                continue
            pins = []
            center = np.mean(xy, axis=0)
            for tip in xy:
                candidates = []
                for token in tokens:
                    tx, ty, tu, tv = token["box"]
                    delta = np.array([(tx + tu) * 0.5, (ty + tv) * 0.5]) - tip
                    inward = delta[other] * np.sign(center[other] - tip[other])
                    across = -delta[axis]
                    if 0.05 * ch < inward < 3.8 * ch and -0.1 * ch < across < 1.8 * ch:
                        candidates.append(
                            (abs(inward - ch) + abs(across - 0.75 * ch), token["text"], token["idx"])
                        )
                pins.append(min(candidates) if candidates else None)
            if pins.count(None)==1 and reader is not None and len({p[1] for p in pins if p})==3:
                # Locate the missing printed caption by reflection in
                # the row axis. Do not fill the missing number by subtraction.
                j=pins.index(None)
                pt=xy[j]
                sign=np.sign(center[other]-pt[other])
                dx=[abs(((t["box"][other]+t["box"][other+2])/2)-xy[i,other])
                    for i,p in enumerate(pins) if p for t in tokens if t["idx"]==p[2]]
                offset=np.median(dx) if dx else ch
                pos=pt.copy()
                pos[other]+=sign*offset
                pos[axis]-=.75*ch
                crop=image.crop(tuple(np.rint(np.r_[pos-.7*ch,pos+.7*ch]).astype(int)))
                result=reader.ocr_crops([crop if axis else crop.rotate(-90,expand=True)], batch_size=batch)[0]
                if result.get("valid_json") and result.get("text"):
                    pins[j]=(0,result["text"],None)
            if None in pins or {p[1] for p in pins} != {"1", "2", "3", "4"}:
                continue
            for q, (_, pin, idx) in zip(contacts, pins):
                q.update(ref=ref, pin=pin, role="printed_pin")
                if idx is not None:
                    used.add(idx)
            left.update(
                center=center.tolist(),
                box=[min(l, x), min(t, y), max(r, u), max(b, v)],
                category="ic_or_connector",
                flags=["joined_fragments"],
                value=max((left.get("value") or "", right.get("value") or ""), key=len),
            )
            removed.add(partner)
            break
    components[:] = [c for c in components if c["ref"] not in removed]


def caption_penalty(part, token, texts, ch):
    """Penalize a rotated designator overlapping an independent pin read."""
    if not token.get("rotated") or not part.get("stems"):
        return 0.0
    x, y, u, v = token["box"]
    if not any(x - ch < s["xy"][0] < u + ch and y - ch < s["xy"][1] < v + ch for s in part["stems"]):
        return 0.0
    for t in texts:
        if not t.get("rotated") and str(t.get("text") or "").isdigit():
            a, b, c, d = t["box"]
            if x < (a + c) / 2 < u and y < (b + d) / 2 < v:
                return 4 * ch
    return 0.0
