"""Conservative cross-segment and cross-label connectivity checks."""

from collections import defaultdict
import re


def bridge_occlusions(front, terms, components):
    """Reconnect long collinear traces through short continuous ink runs."""
    wires = front["wires"]
    ink = front.get("strong_ink")
    ch = front["scale"].char_h
    stroke = front["scale"].stroke_w
    if ink is None:
        return []
    links = []
    for axis in (0, 1):
        mask = ink.T if axis else ink
        starts = defaultdict(list)
        ends = []
        for seg, g in zip(wires["segments"], wires["groups"]):
            a, b, c, d = map(int, seg)
            if axis:
                a, b, c, d = b, a, d, c
            if b != d or abs(c - a) < 2.5 * ch:
                continue
            starts[b].append((min(a, c), g))
            ends.append((max(a, c), b, g))
        tol = max(1, round(0.5 * stroke))
        for x, y, g in ends:
            for row in range(y - tol, y + tol + 1):
                for u, h in starts[row]:
                    if h == g or not 0 < u - x <= min(0.55 * ch, 3.5 * stroke):
                        continue
                    band = mask[max(0, y - tol) : y + tol + 1, x : u + 1]
                    if not band.size or not band.any(0).all():
                        continue
                    links.append((g, h))
    # A collapsed two-pin observation at a single point has no direction
    # and cannot electrically short an otherwise continuous trace.
    by_ref = defaultdict(list)
    for t in terms:
        by_ref[t["ref"]].append(t)
    bad = {r for r, pair in by_ref.items() if len(pair) == 2 and pair[0]["xy"] == pair[1]["xy"]}
    if bad:
        terms[:] = [t for t in terms if t["ref"] not in bad]
        components[:] = [c for c in components if c["ref"] not in bad]
    return links


def link_labels(names, scopes, framed, links):
    """Two valid frames physically tied together may name the same conductor."""
    observed = defaultdict(set)
    for g, labels in framed.items():
        for label in labels:
            observed[label].add(g)
    aliases = {}
    for g, labels in framed.items():
        if len(labels) != 2:
            continue
        a, b = sorted(labels)
        if not (
            len(observed[a]) > 1
            or len(observed[b]) > 1
            or any(k != g and n in labels for k, n in names.items())
        ):
            continue
        if a.startswith("~") != b.startswith("~") or {a[-1], b[-1]} == {"+", "-"}:
            continue
        if any(re.search(r"\s", n) for n in labels):
            continue
        # Refuse contradictory signed rails and aliases involving multiple
        # independently drawn frame pairs.
        if any(len(framed[k]) > 1 and framed[k] != labels for n in labels for k in observed[n]):
            continue
        if all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?V\d*", n, re.I) for n in labels):
            continue
        aliases[b] = a
        names[g] = a
        scopes[g] = "global"
    for g, n in list(names.items()):
        if n in aliases:
            names[g] = aliases[n]
            scopes[g] = "global"
    for g, h in links:
        x = names.get(g)
        y = names.get(h)
        if x and y and x != y and not (x.startswith("#") or y.startswith("#")):
            continue
        origin = g if x and not x.startswith("#") else h
        label = names.get(origin, f"#wire-{min(g, h)}")
        scope = scopes.get(origin, "anonymous")
        names[g] = names[h] = label
        scopes[g] = scopes[h] = scope


def power_stubs(wires, texts, excluded, ch, valid, supply):
    """Attach a power caption only to an isolated, aligned outward endpoint."""
    tips = []
    for x, g in zip(wires["segments"], wires["groups"]):
        a, b, c, d = map(int, x)
        if a != c and b != d:
            continue
        length = max(abs(c - a), abs(b - d))
        if length < 0.22 * ch:
            continue
        dx, dy = (c - a) / length, (d - b) / length
        tips.extend([(a, b, -dx, -dy, g), (c, d, dx, dy, g)])
    for t in texts:
        name = t.get("text")
        if (
            t.get("idx") in excluded
            or not name
            or not name.startswith(("+", "-"))
            or not supply.fullmatch(name)
            or not valid(name)
            or not t.get("valid_json")
        ):
            continue
        a, b, c, d = t["box"]
        scores = {}
        for x, y, dx, dy, g in tips:
            rx, ry = (a + c) / 2 - x, (b + d) / 2 - y
            off = abs(rx * dy - ry * dx)
            along = rx * dx + ry * dy
            gap = along - 0.5 * (abs(dx) * (c - a) + abs(dy) * (d - b))
            if -0.25 * ch <= gap <= 4.6 * ch and off < 0.58 * ch:
                scores[g] = min(scores.get(g, float("inf")), abs(gap) + 2 * off)
        ranked = sorted(scores, key=scores.get)
        if ranked and (len(ranked) == 1 or scores[ranked[1]] - scores[ranked[0]] > 0.75 * ch):
            yield ranked[0], t


def reconcile_symbol_names(names, scopes, tips, texts, framed, terminals):
    """A repeated literal caption can disambiguate an inferred symbol name.

    Never coalesce two explicitly printed spellings or a hierarchical path.
    Reject an alias that shorts distinct terminals of the same two-pin device.
    """
    from collections import Counter
    observed = Counter(t.get("text") for t in texts if t.get("valid_json"))
    inferred = {t["group"]:t["symbol_net"] for t in tips if t.get("symbol_net")}
    by_name = defaultdict(set)
    for group, name in names.items():
        if not name.startswith("#"):
            by_name[name].add(group)
    by_ref = defaultdict(list)
    for term in terminals:
        by_ref[term["ref"]].append(term["group"])
    for label in sorted(set(inferred.values())):
        if label not in by_name or observed[label] or "/" in label:
            continue
        sources = by_name[label]
        if not all(inferred.get(g)==label and not framed.get(g) for g in sources):
            continue
        choices = [n for n in by_name if n!=label and n.casefold()==label.casefold()]
        if len(choices)!=1:
            continue
        printed = choices[0]
        if observed[printed]<2 or not all(scopes.get(g)=="local" for g in by_name[printed]):
            continue
        if any(len(gs)==2 and sources.intersection(gs) and by_name[printed].intersection(gs)
               for gs in by_ref.values()):
            continue
        for group in sources:
            names[group], scopes[group] = printed, "local"
