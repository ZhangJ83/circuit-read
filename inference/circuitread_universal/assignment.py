"""Assignment costs use observed typography, contact directions and page-local OCR."""
from collections import Counter, defaultdict
from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

NORMAL = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}


def edge_cost(point, side, box, length, ch):
    """Mismatch between an observed lead and its intercept on a proposed outline."""
    x, y = point
    l, t, r, b = box
    if side not in NORMAL:
        return hypot(max(l-x, 0, x-r), max(t-y, 0, y-b)) / ch
    nx, ny = NORMAL[side]
    depth = nx * (x - (r if nx > 0 else l)) + ny * (y - (b if ny > 0 else t))
    lateral = max(t-y, 0, y-b) if nx else max(l-x, 0, x-r)
    return (lateral + .35 * abs(depth - length) + max(0, -depth)) / ch


def owners(parts, maps, ch):
    """Solve disconnected sets of boundary slots independently, preserving capacity."""
    slots = [(i, t) for i, part in enumerate(parts) for t in part.get("stems", ())]
    if maps is None or not slots:
        return
    xy = np.asarray([t["xy"] for _, t in slots], float)
    centers = np.asarray([parts[i]["center"] for i, _ in slots])
    tree = cKDTree(xy)
    radius = max(1, round(.7 * ch))
    adjacency = tree.query_ball_tree(tree, 2.2 * ch)
    costs = {}
    for i, (x, y) in enumerate(xy):
        if all(slots[i][0] == slots[j][0] for j in adjacency[i]):
            continue
        l, t = max(0, round(x)-radius), max(0, round(y)-radius)
        heat = maps[5, t:round(y)+radius+1, l:round(x)+radius+1]
        if not heat.size or heat.max() <= .48:
            continue
        dy, dx = np.unravel_index(heat.argmax(), heat.shape)
        vector = maps[6:8, t+dy, l+dx].astype(float)
        vote = np.array([l+dx, t+dy]) + vector
        stem = slots[i][1]
        for j in adjacency[i]:
            owner, target = slots[j]
            if j != i and slots[i][0] == owner:
                continue
            side = target.get("side")
            normal = NORMAL.get(side, (0, 0))
            direction = max(0., np.dot(normal, vector)) / max(ch, np.linalg.norm(vector))
            outline = edge_cost(xy[i], side, parts[owner]["box"], stem.get("stem_len") or 0, ch)
            costs[i, j] = (np.linalg.norm(xy[i]-xy[j])/ch +
                           .7 * min(6., np.linalg.norm(vote-centers[j])/ch) +
                           .55 * min(outline, 4.) + direction + .5 * (i != j))
    # Every stationary slot is feasible. Unsupported observations cannot move.
    edges = defaultdict(set)
    for i, j in costs:
        if i != j and (j, j) in costs:
            edges[i].add(j)
            edges[j].add(i)
    while edges:
        todo = [next(iter(edges))]
        block = set()
        while todo:
            i = todo.pop()
            block.add(i)
            todo.extend(edges.pop(i, set()) - block)
        ids = sorted(block)
        matrix = np.array([[costs.get((i, j), np.inf) for j in ids] for i in ids])
        row, col = linear_sum_assignment(matrix)
        for i, j in zip(row, col):
            if i == j:
                continue
            src, dst = slots[ids[i]][1], slots[ids[j]][1]
            # Keep slot orientation and caption boxes. Move only physical observations.
            src.setdefault("_observation", (src["xy"], src.get("wire_group")))
            dst.setdefault("_observation", (dst["xy"], dst.get("wire_group")))
            dst["xy"], dst["wire_group"] = src["_observation"]
        for i in ids:
            slots[i][1].pop("_observation", None)


def expected_numbers(stems, ch):
    """Two independent anchors must imply the same integer at the missing position."""
    result = {}
    for side, normal in NORMAL.items():
        axis = int(bool(normal[0]))
        row = sorted((s for s in stems if s.get("side") == side), key=lambda s: s["xy"][axis])
        if len(row) < 3:
            continue
        x = np.asarray([s["xy"][axis] for s in row])
        pitch = np.median(np.diff(x))
        if pitch < .6 * ch:
            continue
        index = (x-x[0])/pitch
        if np.max(abs(index - np.rint(index))) > .22:
            continue
        index = np.rint(index).astype(int)
        for i, stem in enumerate(row):
            votes = Counter()
            for j, anchor in enumerate(row):
                token = anchor.get("pin_text") or ""
                if i == j or not token.isdecimal() or len(token) > 4:
                    continue
                for sign in (-1, 1):
                    votes[int(token)+sign*int(index[i]-index[j])] += 1
            best = votes.most_common(2)
            if best and best[0][1] >= 2 and (len(best)==1 or best[0][1]>best[1][1]):
                result[id(stem)] = str(best[0][0])
    return result


def pin_cost(stem, token, ch, expected):
    x, y = stem["xy"]
    l, t, r, b = token["box"]
    distance = hypot(max(l-x, 0, x-r), max(t-y, 0, y-b)) / ch
    nx, ny = NORMAL.get(stem.get("side"), (0, 0))
    dx, dy = ((l+r)/2-x)/ch, ((t+b)/2-y)/ch
    outside = max(0, nx*dx + ny*dy)
    cross = abs(nx*dy - ny*dx)
    rotation = bool(ny) != bool(token.get("rotated"))
    continuity = 0 if expected is None else (-.8 if expected == token["text"] else .85)
    return (distance + .6*outside + .45*cross + .3*rotation +
            .45*(not token.get("valid_json", False)) + continuity) * ch


def pair_layout(ref, value, ch):
    # A pair needs two independent, confident captions. A single pin
    # digit next to a caption does not establish a repeated text layout.
    if not ref.get("valid_json") or not value.get("valid_json"):
        return 0.
    if len(value.get("text") or "")<2 or value.get("text")==ref.get("text"):
        return 0.
    l, t, r, b = ref["box"]
    x, y, u, v = value["box"]
    if ref.get("rotated", False) != value.get("rotated", False):
        return 0.
    if ref.get("rotated"):
        l,t,r,b,x,y,u,v = t,l,b,r,y,x,v,u
    alignment = min(abs(l-x), abs(r-u), abs(l+r-x-u)/2)
    gap = max(y-b, t-v, 0)
    if alignment > .25*ch or gap > ch or abs(y+v-t-b) < .8*ch:
        return 0.
    return max(0., 1 - alignment/ch - .3*gap/ch)


def couple_captions(parts, refs, values, cost, ch, distance):
    """Factor a shared ref/value layout term into both bipartite objectives."""
    if not values:
        return
    for ri, ref in enumerate(refs):
        neighbors = [(v, pair_layout(ref, v, ch)) for v in values
                     if distance(ref["box"], v["box"]) < 1.5*ch]
        for pi, part in enumerate(parts):
            if cost[pi, ri] >= cost[pi, -1]:
                continue
            gap = distance(part["box"], ref["box"])
            evidence = max((quality for v, quality in neighbors
                            if distance(part["box"], v["box"]) <= gap + .6*ch), default=0.)
            cost[pi, ri] -= .12*ch*evidence

def combine_units(components, terminals, flags, texts, reads=None):
    """Treat repeated printed refs as units only with disjoint, independently read pins."""
    by_ref = {c["ref"]:c for c in components}
    groups = defaultdict(list)
    for t in terminals:
        groups[t["ref"]].append(t)
    occurrences = Counter(t.get("text") for t in texts if t.get("valid_json"))
    for ref, component in list(by_ref.items()):
        original, sep, suffix = ref.rpartition("_DUP")
        if not sep or not suffix.isdecimal() or original not in by_ref or occurrences[original]<2:
            continue
        first = by_ref[original]
        # The joint region read can disagree on the value across subunits.
        # Require independent designator crops and collision-free printed pins.
        if reads is not None and (reads.get(ref)!=original or reads.get(original)!=original):
            continue
        a, b = groups[original], groups[ref]
        if not a or not b or any(t["role"]!="printed_pin" for t in a+b):
            continue
        pins = [t["pin"].strip() for t in a+b]
        if any(not n or "_dup" in n.lower() for n in pins) or len(set(pins))!=len(pins):
            continue
        if not first.get("value"):
            first["value"] = component.get("value","")
        elif component.get("value") and first["value"]!=component["value"]:
            flags.append(dict(code="unit_value_conflict",target=original,
                              detail="Separate units have conflicting value captions"))
        for f in flags:
            if f.get("target")==ref and f["code"]!="duplicate_ref":
                f["target"]=original
        for t in b:
            t["ref"] = original
        groups[original].extend(b)
        components.remove(component)
        flags[:] = [f for f in flags if not (f["code"]=="duplicate_ref" and f["target"]==ref)]
        flags.append(dict(code="shared_ref_units",target=original,detail="Separate printed units with disjoint pin sets"))


def order_pin_tokens(parts, ch, valid):
    """Assign distinct observed captions along a bank, including valid but swapped OCR.

    Leave sequence-verified contacts fixed. Require a regular bank, two anchors
    per correction and strictly fewer sequence violations after the permutation.
    """
    from local_review import penalty
    for part in parts:
        stems = part.get("stems", ())
        expected = expected_numbers(stems, ch)
        if not expected:
            continue
        for side in NORMAL:
            row = [s for s in stems if s.get("side")==side and s.get("pin_box") is not None
                   and valid(s.get("pin_text")) and not s.get("sequence_verified")]
            if not 2<=len(row)<=512:
                continue
            labels = [s["pin_text"] for s in row]
            targets = [expected.get(id(s)) for s in row]
            if sum(v!=t and t is not None for v,t in zip(labels,targets)) < 2:
                continue
            tokens = [dict(text=s["pin_text"], box=s["pin_box"], rotated=s.get("rotated"),
                           valid_json=s.get("pin_valid",True)) for s in row]
            matrix = np.full((len(row),len(row)),np.inf)
            for i,stem in enumerate(row):
                for j,token in enumerate(tokens):
                    if i!=j and targets[i]!=token["text"]:
                        continue
                    matrix[i,j] = pin_cost(stem,token,ch,targets[i]) + .15*ch*(i!=j)
            _,cols = linear_sum_assignment(matrix)
            proposed = [labels[j] for j in cols]
            if penalty(proposed,valid,targets) >= penalty(labels,valid,targets):
                continue
            for i,j in enumerate(cols):
                if i!=j:
                    token = tokens[j]
                    row[i].update(pin_text=token["text"],pin_box=token["box"],
                                  pin_valid=token["valid_json"],rotated=token["rotated"])
