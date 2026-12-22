"""Join broken orthogonal chains using jointly observed stubs and ink."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def continuous_links(front, terminals, components):
    wires = front["wires"]
    scale = front["scale"]
    ch = scale.char_h
    radius = max(1, round(0.8 * scale.stroke_w))
    mask = front.get("strong_ink")
    if mask is None or not wires["segments"]:
        return []
    maps = getattr(front.get("geom_provider"), "instances", None)
    if maps is not None and maps.shape[1:] != mask.shape:
        maps = None
    # Preserve component boundaries, including narrow open switches.
    ends = defaultdict(list)
    for term in terminals:
        if term.get("group") is not None:
            ends[term["ref"]].append(term["group"])
    forbidden = {frozenset(pair) for pair in ends.values() if len(pair) == 2}
    tips = []
    for s, g in zip(wires["segments"], wires["groups"]):
        x, y, u, v = map(int, s)
        if (x != u and y != v) or abs(u - x) + abs(v - y) < 0.8 * ch:
            continue
        axis = int(x == u)
        sign = 1 if x + y > u + v else -1
        tips.extend([((x, y), axis, sign, g), ((u, v), axis, -sign, g)])
    if len(tips) < 2:
        return []
    result = set()
    for i, j in sorted(cKDTree([t[0] for t in tips]).query_pairs(1.6 * ch)):
        a, axis, d, g = tips[i]
        b, other, e, h = tips[j]
        if g == h or frozenset((g, h)) in forbidden:
            continue
        dx = (b[axis] - a[axis]) * d
        dy = (a[other] - b[other]) * e
        if min(dx, dy) < 0:
            continue
        if axis == other and (d == e or abs(a[1 - axis] - b[1 - axis]) > radius):
            continue
        if axis != other and max(dx, dy) > 0.8 * ch:
            continue
        # For turns, both arms must end at a visible elbow or solid dot.
        corner = list(a)
        corner[axis] = b[axis]
        if axis != other:
            x, y = corner
            if (
                min(x, y) < 3 * radius
                or x + 3 * radius >= mask.shape[1]
                or y + 3 * radius >= mask.shape[0]
            ):
                continue
            disc = mask[y - radius : y + radius + 1, x - radius : x + radius + 1]
            # If either line continues past a turn, require an
            # independently visible junction. Two continuing arms
            # at an unmarked crossing must pass straight through.
            arms = 0
            for k, direction in ((axis, d), (other, e)):
                view = mask.T if k else mask
                mid = corner[1 - k]
                extension = corner[k] + direction * np.arange(radius + 1, 3 * radius + 1)
                arms += int(view[mid - radius : mid + radius + 1, extension].any(0).all())
            if arms and not disc.all():
                continue
            if arms == 2 and (maps is None or maps[3, y, x] < 0.6):
                continue
            if maps is not None and maps[4, y, x] > 0.35 and maps[4, y, x] >= maps[3, y, x]:
                continue
        ok = True
        for pt, k, end in [(a, axis, b if axis == other else corner), (b, other, corner)]:
            lo, hi = sorted((pt[k], end[k]))
            if hi == lo:
                continue
            z = pt[1 - k]
            band = (slice(max(0, z - radius), z + radius + 1), slice(lo, hi + 1))
            m = mask.T if k else mask
            ink = m[band].any(0)
            if not ink.all() or hi - lo > 0.8 * ch:
                if maps is None or axis != other or ink.mean() < 0.75:
                    ok = False
                    break

                def prob(channel):
                    view = maps[channel].T if k else maps[channel]
                    return view[band].max(0)

                if (
                    prob(0).min() < 0.46
                    or prob(1).max() > 0.42
                    or prob(4).max() > 0.35
                    or prob(5).max() > 0.45
                ):
                    ok = False
                    break
        if ok:
            result.add((min(g, h), max(g, h)))
    return sorted(result)


def consolidate(links, terms):
    """Select entire unambiguous components of the proposed wire graph."""
    adjacency = defaultdict(set)
    for a, b in links:
        adjacency[a].add(b)
        adjacency[b].add(a)
    groups = defaultdict(list)
    for t in terms:
        if t.get("group") is not None:
            groups[t["ref"]].append(t["group"])
    pairs = [set(g) for g in groups.values() if len(g) == 2 and g[0] != g[1]]
    result = []
    seen = set()
    for seed in sorted(adjacency):
        if seed in seen:
            continue
        todo = [seed]
        cluster = set()
        while todo:
            p = todo.pop()
            if p not in cluster:
                cluster.add(p)
                todo.extend(adjacency[p] - cluster)
        seen.update(cluster)
        if len(cluster) <= 12 and not any(pair <= cluster for pair in pairs):
            result.append(sorted(cluster))
    return result
