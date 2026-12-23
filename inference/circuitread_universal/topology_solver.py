"""Universal Topology Assembly, Net Labeling & Self-Audit.

Assembles monochrome geometry + dual-path discovered components/terminals into a
canonical CircuitRead universal document (ready for Markdown & JSON export).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import hypot
import re
from typing import Any

from dual_discovery import SUPPLY_RE, box_center, box_distance, net_name_ok
from monochrome_front import PageScale


def _point_to_segment_dist(px: float, py: float, seg: list[int]) -> float:
    x1, y1, x2, y2 = seg
    if y1 == y2:
        if x1 <= px <= x2:
            return abs(py - y1)
        return min(hypot(px - x1, py - y1), hypot(px - x2, py - y2))
    if y1 <= py <= y2:
        return abs(px - x1)
    return min(hypot(px - x1, py - y1), hypot(px - x2, py - y2))


def _attach_point_to_wire(px: float, py: float, wires: dict[str, Any], tol: float) -> int | None:
    if "path_tree" in wires:
        d, idx = wires["path_tree"].query([px, py])
        return int(wires["path_groups"][idx]) if d <= tol else None
    best_g = None
    best_d = tol
    for seg, grp in zip(wires["segments"], wires["groups"], strict=True):
        d = _point_to_segment_dist(px, py, seg)
        if d <= best_d:
            best_d = d
            best_g = grp
    return best_g


def assemble_circuit(
    source_name: str,
    image_size: tuple[int, int],
    checkpoint_label: str,
    weights_sha256: str,
    front: dict[str, Any],
    discovered: dict[str, Any],
    mode: str = "universal-monochrome-v1",
) -> dict[str, Any]:
    """Assemble wire networks, explicit net labels, power symbols, and self-audit flags."""
    scale: PageScale = front["scale"]
    wires = front["wires"]
    provider = front.get("geom_provider")
    components = discovered["components"]
    terminals = discovered["terminals"]
    from rail_solver import bridge_occlusions, link_labels
    from repeated_evidence import split_short, fill_rows, complete_single_side
    complete_single_side(front, discovered)
    fill_rows(front, discovered)
    from rail_contacts import recover_contacts
    recover_contacts(front, discovered)
    split_short(front, discovered)
    links = bridge_occlusions(front, terminals, components)
    from stub_links import continuous_links, consolidate
    clusters = consolidate(continuous_links(front, terminals, components), terminals)
    from layout_evidence import outline_groups
    from instance_solver import predictions
    unsupported = outline_groups(wires, terminals, predictions(front), scale)
    if provider is not None and hasattr(provider,"instances"):
        provider.instances = None
    comp_refs = {c["ref"] for c in components}
    comp_values = {c.get("value") for c in components if c.get("value")}
    framed_names = defaultdict(set)

    rail_counts = Counter(t["text"] for t in discovered.get("all_texts",[])
                          if t.get("text") and SUPPLY_RE.fullmatch(t["text"])
                          and t.get("idx") not in discovered.get("used_text_indices",set()))

    def eligible_label(name):
        if not name or name in comp_refs or (name in comp_values and rail_counts[name]<2):
            return False
        return net_name_ok(name)

    review_flags = list(discovered["review_flags"])

    attach_tol = max(scale.px(10), 0.75 * scale.char_h)

    # 1. Ensure every terminal is mapped to a wire group if touching any wire segment
    for t in terminals:
        if t.get("no_net"):
            t["group"] = None
            continue
        if t.get("group") is None:
            t["group"] = _attach_point_to_wire(t["xy"][0], t["xy"][1], wires, attach_tol)

    # 2. Collect wire-group labels from:
    #    (a) Framed global/hierarchical net labels
    #    (b) 1-tip power/ground symbols + adjacent supply text
    #    (c) Remaining free text labels sitting right along a wire segment (local net labels)
    group_labels: dict[int, set[str]] = defaultdict(set)
    label_scopes: dict[str, str] = {}
    ground_groups: set[int] = set()
    used_label_ids: set[int] = set(discovered.get("used_text_indices", set()))

    # A repeated enclosed caption is independent evidence even when
    # another instance of its text was misread as a designator.
    repeated_frames = Counter(fl.get("text") for fl in discovered["framed_labels"]
                              if fl.get("valid_json") and fl.get("group") is not None)
    # (a) Framed labels -> global/hierarchical
    for fl in discovered["framed_labels"]:
        txt = fl.get("text")
        grp = fl.get("group")
        bare = txt[2:-1] if txt and txt.startswith("~{") and txt.endswith("}") else txt
        if (grp is not None and txt and len(bare) >= 2 and not bare.isdigit()
                and (eligible_label(txt) or (repeated_frames[txt] >= 2 and net_name_ok(txt)
                     and txt not in comp_values))):
            if fl.get("valid_json"):
                framed_names[grp].add(txt)
            group_labels[grp].add(txt)
            label_scopes[txt] = "global"

    # (b) Power/ground symbol tips (Class 2): search ALL unassigned text boxes located
    # outside the symbol's non-wire (open) end along its outward stem axis. No narrow
    # regex filter: any printed power label (GND, +3V3, VBAT, PWR_IN, AGND, ...) binds.
    label_pool = [tb for tb in discovered.get("all_texts", [])
                  if tb.get("text") and tb.get("idx") not in used_label_ids]
    corroborated_returns = {}
    for st in discovered["supply_tips"]:
        sx, sy = st["x"], st["y"]
        dx, dy = st["dir"]
        sbox = st["symbol_box"]
        best_txt = None
        best_score = 1e9
        best_idx = None
        for sb in label_pool:
            if sb.get("idx") in used_label_ids:
                continue
            txt = sb["text"]
            if len(txt) > 24 or not eligible_label(txt):
                continue
            cx, cy = box_center(sb["box"])
            along = (cx - sx) * dx + (cy - sy) * dy
            across = abs((cx - sx) * dy - (cy - sy) * dx)
            d_box = hypot(max(0.0, sbox[0] - cx, cx - sbox[2]), max(0.0, sbox[1] - cy, cy - sbox[3]))
            if along >= -0.5 * scale.char_h and d_box <= 2.5 * scale.char_h and across <= 1.5 * scale.char_h:
                score = d_box + 0.35 * across
                if score < best_score:
                    best_score = score
                    best_txt = txt
                    best_idx = sb.get("idx")
        if st.get("rail_label"):
            best_txt=st["rail_label"]
        if best_txt:
            group_labels[st["group"]].add(best_txt)
            label_scopes[best_txt] = "power"
            if best_idx is not None:
                used_label_ids.add(best_idx)
        if st.get("symbol_net") and st["group"] is not None:
            # Symbol-only ground geometry is strong evidence; add it alongside any text
            # so conflict resolution can prefer the real GND over a power-flag token.
            group_labels[st["group"]].add(st["symbol_net"])
            label_scopes.setdefault(st["symbol_net"], "power")
            ground_groups.add(st["group"])
            # An independently printed return caption at the symbol
            # outweighs a component rating floating above the same rail.
            if any(t["text"]==st["symbol_net"] and
                   box_distance(t["box"],sbox)<.9*scale.char_h for t in label_pool):
                corroborated_returns[st["group"]]=st["symbol_net"]

    # Supply texts without a confirmed symbol fall through to the tight local-net-label
    # path (c) below, which requires the text to physically sit on a wire segment.

    # Learned attachment-channel peaks (prob[5]) mark where labels/symbols bind to wires.
    # Resolve each peak to its wire group once; labels near a peak inherit that group even
    # when the text box itself does not touch any wire segment.
    peak_groups: list[tuple[float, float, int]] = []
    peak_tol = max(scale.px(10), 0.8 * scale.char_h)
    for ap in front.get("attachment_points", []):
        g = _attach_point_to_wire(ap["x"], ap["y"], wires, peak_tol)
        if g is not None:
            peak_groups.append((ap["x"], ap["y"], g))
    peak_r = max(scale.px(26), 2.4 * scale.char_h)

    def _nearest_peak_group(cx: float, cy: float, box: list[float] | None = None) -> int | None:
        best_g = None
        best_d = peak_r
        for px, py, g in peak_groups:
            if box is not None:
                d = hypot(max(0.0, box[0] - px, px - box[2]), max(0.0, box[1] - py, py - box[3]))
            else:
                d = hypot(cx - px, cy - py)
            if d < best_d:
                best_d = d
                best_g = g
        return best_g

    # (b2) Unmatched supply texts bind via an attachment peak ONLY when a power-symbol
    # geometry corroborates the same location (peak alone is too loose -> false GND merges).
    sym_boxes = [st["symbol_box"] for st in discovered["supply_tips"]]
    supply_boxes = discovered["supply_boxes"]
    for sb in supply_boxes:
        if sb.get("idx") in used_label_ids or not eligible_label(sb.get("text")):
            continue
        cx, cy = box_center(sb["box"])
        g = _nearest_peak_group(cx, cy, sb["box"])
        if g is None:
            continue
        corroborated = any(
            box_distance(sb["box"], sbox) <= 2.0 * scale.char_h for sbox in sym_boxes
        )
        if corroborated:
            group_labels[g].add(sb["text"])
            label_scopes[sb["text"]] = "power"
            used_label_ids.add(sb["idx"])

    from rail_solver import power_stubs
    for g,t in power_stubs(wires, label_pool, used_label_ids, scale.char_h, eligible_label, SUPPLY_RE):
        if not group_labels.get(g):
            group_labels[g].add(t["text"])
            label_scopes[t["text"]]="power"
            used_label_ids.add(t["idx"])

    # Single best wire end per caption, after explicit symbols and frames.
    for idx,g,name,power,cost in sorted(discovered.get("free_labels",()), key=lambda t:t[-1]):
        if idx in used_label_ids or group_labels.get(g) or name in comp_refs or name in comp_values:
            continue
        group_labels[g].add(name)
        label_scopes.setdefault(name,"power" if power else "local")
        used_label_ids.add(idx)

    # (c) Class 3 — wire-adjacent local net labels: an unassigned text box PARALLEL to a
    # straight wire segment, perpendicular distance <= 0.65*char_h, longitudinal overlap
    # >= 40% (or one text end within 0.5*char_h of a wire endpoint), and clearly closer
    # to this wire than to any competing component body.
    from dual_discovery import REF_RE

    local_perp = 0.75 * scale.char_h
    tip_perp = 0.9 * scale.char_h
    tip_tol = 0.9 * scale.char_h

    def _box_pt_dist(box: list[float], px: float, py: float) -> float:
        return hypot(max(box[0] - px, 0.0, px - box[2]), max(box[1] - py, 0.0, py - box[3]))

    comp_boxes = [(c["box"], c["ref"]) for c in components if "box" in c]
    for tb in discovered["label_candidates"]:
        if tb.get("idx") in used_label_ids:
            continue
        txt = tb.get("text")
        if not txt or len(txt) > 40:
            continue
        if re.fullmatch(r"[\W_]+", txt):
            continue
        bare = txt[2:-1] if txt.startswith("~{") and txt.endswith("}") else txt
        if not eligible_label(txt):
            continue
        if bare[0].isdigit() and not SUPPLY_RE.fullmatch(bare):
            continue
        if len(bare) < 2 and not SUPPLY_RE.fullmatch(bare):
            continue
        if txt in comp_refs:
            continue
        x0, y0, x1, y1 = tb["box"]
        d_body, nearest_ref = 1e9, None
        for cb, cref in comp_boxes:
            d = box_distance(tb["box"], cb)
            if d < d_body:
                d_body, nearest_ref = d, cref
        # An unclaimed designator beside a still-anonymous component is a missed ref,
        # never a net name.
        if REF_RE.fullmatch(txt) and nearest_ref is not None and nearest_ref.startswith("ANON"):
            continue
        best_g = None
        best_score = 1e9
        for seg, grp in zip(wires["segments"], wires["groups"], strict=True):
            sx1, sy1, sx2, sy2 = seg
            is_h = sy1 == sy2
            is_v = sx1 == sx2
            if not (is_h or is_v):
                continue
            if tb["rotated"] == is_h:
                continue
            if is_h:
                perp = min(abs(y1 - sy1), abs(y0 - sy1))
                ov = max(0, min(x1, sx2) - max(x0, sx1))
                ov_frac = ov / max(1, x1 - x0)
                end_near = min(abs(x0 - sx1), abs(x0 - sx2), abs(x1 - sx1), abs(x1 - sx2)) <= 0.6 * scale.char_h
            else:
                perp = min(abs(x1 - sx1), abs(x0 - sx1))
                ov = max(0, min(y1, sy2) - max(y0, sy1))
                ov_frac = ov / max(1, y1 - y0)
                end_near = min(abs(y0 - sy1), abs(y0 - sy2), abs(y1 - sy1), abs(y1 - sy2)) <= 0.6 * scale.char_h
            if perp >= d_body:
                continue
            tip_d = min(_box_pt_dist(tb["box"], sx1, sy1), _box_pt_dist(tb["box"], sx2, sy2))
            overlap_ok = perp <= local_perp and (ov_frac >= 0.30 or end_near)
            tip_ok = tip_d <= tip_tol and perp <= tip_perp
            if not (overlap_ok or tip_ok):
                continue
            score = perp + 0.2 * (1.0 - ov_frac) * scale.char_h
            if score < best_score:
                best_score, best_g = score, grp
        if best_g is None and not wires["segments"]:
            cx, cy = box_center(tb["box"])
            best_g = _nearest_peak_group(cx, cy, tb["box"])
        if best_g is not None:
            group_labels[best_g].add(txt)
            # A free caption on the trace has sheet scope. A power
            # symbol or an enclosed global label takes precedence.
            label_scopes.setdefault(txt, "local")
            used_label_ids.add(tb["idx"])

    from caption_links import local_contacts
    for group, caption in local_contacts(discovered, scale.char_h, eligible_label):
        group_labels[group].add(caption)
        label_scopes.setdefault(caption, "local")

    from lead_captions import bind_floating
    bind_floating(discovered,group_labels,label_scopes,scale.char_h)
    # 3. Resolve conflicting labels on the same physical wire group
    resolved_group_name: dict[int, str] = {}
    resolved_group_scope: dict[int, str] = {}
    for grp, names in group_labels.items():
        clean = set(names)
        # If both "5V" and "+5V" appear on same wire, prefer signed "+5V"
        for n in list(clean):
            if n and n[0].isdigit() and f"+{n}" in clean and SUPPLY_RE.fullmatch(n):
                clean.discard(n)
        if len(clean) == 1:
            name = next(iter(clean))
            resolved_group_name[grp] = name
            resolved_group_scope[grp] = label_scopes.get(name, "local")
        elif len(clean) > 1:
            # Priority on one wire net: an explicit printed hierarchical '/NET' wire label
            # is preserved over a generic power symbol; then Class 1 framed global >
            # Class 2 power > Class 3 local.
            powers = sorted(n for n in clean if label_scopes.get(n) == "power")
            globals_ = sorted(n for n in clean if label_scopes.get(n) == "global")
            locals_ = sorted(n for n in clean if label_scopes.get(n) == "local")
            explicit = sorted(n for n in clean if n.startswith("/"))
            # A symbol-only GND must never overwrite a unique printed power/signal label
            # sharing the group due to an ornament misbind.
            printed_other = [n for n in (explicit + globals_ + powers) if n != "GND"]
            if grp in ground_groups and "GND" in clean and not printed_other:
                chosen = "GND"
            elif len(explicit) == 1:
                chosen = explicit[0]
            elif len(framed_names.get(grp, ())) == 1 and len(globals_) > 1:
                # A remote occurrence of a global name does not make a
                # loose text box here stronger than an attached frame.
                chosen = next(iter(framed_names[grp]))
            elif len(globals_) == 1:
                chosen = globals_[0]
            elif grp in corroborated_returns and not globals_:
                chosen = corroborated_returns[grp]
            elif len(printed_other) == 1:
                chosen = printed_other[0]
            elif len(powers) == 1:
                chosen = powers[0]
            elif len(locals_) == 1:
                chosen = locals_[0]
            else:
                chosen = f"#wire-{grp}"
            resolved_group_name[grp] = chosen
            resolved_group_scope[grp] = label_scopes.get(chosen, "anonymous") if not chosen.startswith("#") else "anonymous"
            review_flags.append({
                "code": "conflicting_net_labels",
                "target": f"wire_group_{grp}",
                "detail": f"Multiple labels observed on same wire: {sorted(clean)} (selected '{chosen}')",
            })

    # A repeated annotation on opposite rails can short an entire
    # decoupling bank. Keep the geometrically identified return separate
    # when several independent components contradict that interpretation.
    terminals_by_part = defaultdict(list)
    for term in terminals:
        terminals_by_part[term["ref"]].append(term.get("group"))
    opposed = Counter(tuple(sorted(pair)) for pair in terminals_by_part.values()
                      if len(pair)==2 and None not in pair and pair[0]!=pair[1])
    for (g,h), count in opposed.items():
        if count<2 or not resolved_group_name.get(g) or resolved_group_name.get(g)!=resolved_group_name.get(h):
            continue
        if (g in ground_groups)==(h in ground_groups) or framed_names.get(g) or framed_names.get(h):
            continue
        return_group=g if g in ground_groups else h
        ground_names={st["symbol_net"] for st in discovered["supply_tips"]
                      if st["group"]==return_group and st.get("symbol_net")}
        if len(ground_names)==1:
            resolved_group_name[return_group]=next(iter(ground_names))
            resolved_group_scope[return_group]="power"
    link_labels(resolved_group_name, resolved_group_scope, framed_names, links)

    for cluster in clusters:
        named = {resolved_group_name[g] for g in cluster if g in resolved_group_name
                 and not resolved_group_name[g].startswith("#")}
        if len(named) > 1:
            continue
        label = next(iter(named), f"#wire-{cluster[0]}")
        scope = next((resolved_group_scope[g] for g in cluster
                      if resolved_group_name.get(g) == label), "anonymous")
        for g in cluster:
            resolved_group_name[g] = label
            resolved_group_scope[g] = scope

    from rail_solver import reconcile_symbol_names
    reconcile_symbol_names(resolved_group_name, resolved_group_scope, discovered["supply_tips"],
                           discovered["all_texts"], framed_names, terminals)

    # Use a root-qualified path for sheet-local signals. Preserve the
    # printed spelling of global labels, explicit paths and power rails.
    for group,name in list(resolved_group_name.items()):
        if resolved_group_scope.get(group)=="local" and not name.startswith(("/", "#")):
            resolved_group_name[group]="/"+name

    # Only abstain on an unverified anonymous connection. A supported
    # printed label or explicit supply still takes precedence.
    for group in sorted(unsupported):
        if not resolved_group_name.get(group, "#").startswith("#"):
            continue
        for t in terminals:
            if t.get("group")==group:
                t.update(group=None, no_net=True)
        review_flags.append(dict(code="unverified_outline",target=str(group),
                                 detail="Symbol outline lacks wire support across contacts"))

    # 4. Direct pin-to-pin contact fallback (for touching terminals without intermediate wire segment)
    direct_parent = list(range(len(terminals)))

    def dfind(i: int) -> int:
        while direct_parent[i] != i:
            direct_parent[i] = direct_parent[direct_parent[i]]
            i = direct_parent[i]
        return i

    def dunion(i: int, j: int) -> None:
        ri, rj = dfind(i), dfind(j)
        if ri != rj:
            direct_parent[rj] = ri

    pin_touch_tol = max(scale.px(8), 0.55 * scale.char_h)
    for i in range(len(terminals)):
        if terminals[i]["group"] is not None or terminals[i].get("no_net"):
            continue
        for j in range(i + 1, len(terminals)):
            if terminals[j]["group"] is not None or terminals[j].get("no_net") \
                    or terminals[i]["ref"] == terminals[j]["ref"]:
                continue
            if hypot(terminals[i]["xy"][0] - terminals[j]["xy"][0], terminals[i]["xy"][1] - terminals[j]["xy"][1]) <= pin_touch_tol:
                dunion(i, j)

    touch_clusters: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(terminals):
        if t["group"] is None:
            touch_clusters[dfind(i)].append(i)

    # 5. Assign final net names to every terminal & build net table
    net_endpoints: dict[str, list[dict[str, Any]]] = defaultdict(list)
    net_scope_map: dict[str, str] = {}
    final_terminals: list[dict[str, Any]] = []

    for i, t in enumerate(terminals):
        grp = t["group"]
        if grp is not None:
            if grp in resolved_group_name:
                net_name = resolved_group_name[grp]
                scope = resolved_group_scope[grp]
            else:
                net_name = f"#wire-{grp}"
                scope = "anonymous"
        else:
            root = dfind(i)
            if len(touch_clusters[root]) >= 2:
                net_name = f"#touch-{root}"
                scope = "anonymous"
            else:
                net_name = f"#open-{t['ref']}-{t['pin']}"
                scope = "anonymous"

        rec = {
            "ref": t["ref"],
            "pin": t["pin"],
            "role": t["role"],
            "xy": [round(float(t["xy"][0]), 2), round(float(t["xy"][1]), 2)],
            "net": net_name,
            "evidence": "geometric_only" if t.get("no_net") else t["evidence"],
        }
        final_terminals.append(rec)
        net_endpoints[net_name].append({"ref": rec["ref"], "pin": rec["pin"], "xy": rec["xy"]})
        net_scope_map[net_name] = scope

    # Universal ERC pass: prune phantom ANON_* fragments — no printed value and no wire
    # connection to any named component (terminals isolated/open or only touching other
    # anonymous parts). Removes furniture/border specks mistaken for anonymous parts
    # without touching real components (cross-EDA, hue-blind, dimensionless).
    named_refs = {c["ref"] for c in components if not c["ref"].startswith("ANON")}
    net_has_named: dict[str, bool] = defaultdict(bool)
    for t in final_terminals:
        if t["ref"] in named_refs:
            net_has_named[t["net"]] = True
    comp_map0 = {c["ref"]: c for c in components}
    terms_by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in final_terminals:
        terms_by_ref[t["ref"]].append(t)
    phantom_refs: set[str] = set()
    for ref, tlist in terms_by_ref.items():
        if not ref.startswith("ANON"):
            continue
        comp = comp_map0.get(ref)
        v = comp.get("value") if comp else None
        weak = (not v) or len(v) <= 1 or re.fullmatch(r"[\W_]+", v) is not None
        if not weak:
            continue
        if any(net_has_named.get(t["net"], False) for t in tlist):
            continue
        phantom_refs.add(ref)
    if phantom_refs:
        final_terminals = [t for t in final_terminals if t["ref"] not in phantom_refs]
        net_endpoints = defaultdict(list)
        for t in final_terminals:
            net_endpoints[t["net"]].append({"ref": t["ref"], "pin": t["pin"], "xy": t["xy"]})
        review_flags.append({
            "code": "erc_pruned_phantom_anon",
            "target": "page",
            "detail": f"Pruned {len(phantom_refs)} isolated valueless ANON fragments: {sorted(phantom_refs)}",
        })

    # 6. Self-audit: flag 2-pin discrete components shorted to the same net
    by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in final_terminals:
        by_ref[t["ref"]].append(t)
    comp_map = {c["ref"]: c for c in components}
    for ref, tlist in by_ref.items():
        if len(tlist) == 2 and tlist[0]["net"] == tlist[1]["net"] and not tlist[0]["net"].startswith("#open-"):
            if ref in comp_map and "same_net_both_terminals" not in comp_map[ref]["flags"]:
                comp_map[ref]["flags"].append("same_net_both_terminals")
            review_flags.append({
                "code": "same_net_both_terminals",
                "target": ref,
                "detail": f"Both terminals attached to '{tlist[0]['net']}'",
            })

    nets = [
        {"name": name, "scope": net_scope_map.get(name, "anonymous"), "endpoints": eps}
        for name, eps in sorted(net_endpoints.items())
    ]

    front["_group_names"] = resolved_group_name
    clean_components = [
        {
            "ref": c["ref"],
            "value": c["value"],
            "category": c["category"],
            "status": c["status"],
            "center": c["center"],
            "flags": sorted(set(c["flags"])),
        }
        for c in components
        if c["ref"] in by_ref
    ]

    # Silent-empty guard: a page with real ink but (almost) no extracted components is
    # a degenerate extraction, never a valid empty result. Universal color-agnostic ink
    # coverage; downstream callers must always see an explicit critical review flag.
    ink_ratio = float(front["soft_ink"].mean()) if front.get("soft_ink") is not None else 0.0
    if len(clean_components) == 0 or (len(clean_components) <= 1 and ink_ratio > 0.003):
        review_flags.append({
            "code": "empty_or_degenerate_extraction",
            "severity": "critical",
            "target": "page",
            "detail": (f"components={len(clean_components)} terminals={len(final_terminals)} "
                       f"ink_coverage={ink_ratio:.4f} — extraction collapsed on a non-empty page"),
        })

    if "coord_origin" in discovered:
        origin, ratio = discovered["coord_origin"], discovered["coord_ratio"]
        def restore(xy):
            return [round(start + factor * value, 2)
                    for start, factor, value in zip(origin, ratio, xy)]
        for c in clean_components:
            c["center"] = restore(c["center"])
        for terminal in final_terminals:
            terminal["xy"] = restore(terminal["xy"])
        for net in nets:
            for endpoint in net["endpoints"]:
                endpoint["xy"] = restore(endpoint["xy"])

    from invariants import finalize
    from consensus import reconcile
    graph = finalize(reconcile({
        "metadata": {
            "source": source_name,
            "size": [int(image_size[0]), int(image_size[1])],
            "checkpoint": checkpoint_label,
            "weights_sha256": weights_sha256,
            "mode": mode,
        },
        "components": clean_components,
        "terminals": final_terminals,
        "nets": nets,
        "review_flags": review_flags,
    }))

    from contact_banks import confirm_rail_nodes, printed_pair_order
    printed_pair_order(graph, discovered["all_texts"])
    return confirm_rail_nodes(graph,front,discovered)

