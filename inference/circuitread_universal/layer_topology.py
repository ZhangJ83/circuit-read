"""Unsupervised W-S-T layer topology (hue-invariant, zero symbol library).

When chroma_layers.segment_layers reports a multi-color EDA page (k >= 2), the main
geometric topology is built DIRECTLY on the unsupervised layers:

  W (wire layer)   : skeleton tracing that keeps EVERY genuine wire pixel — short
                     4-18 px pin stubs and 45-degree diagonals included. T-junctions
                     always conduct; a 4-way crossing conducts ONLY with a solder
                     junction dot (distance-transform peak / circular blob); undotted
                     crossings bridge straight-through as two independent nets.
  S (symbol layer) : connected ink blobs = physical device entities. Text is suppressed
                     only inside closed body interiors, never cutting protruding pin
                     stems. Split 2-plate discretes (caps/switches/crystals) are paired
                     explicitly; floating ornaments are absorbed.
  T (contacts)     : EVERY W-S touch (hanging tips, mid-wire T-contacts, multi-wire
                     taps) is a physical pin contact, plus direct pin-to-pin touches
                     and X no-connect markers.

Entity contact count drives classification (no template library):
  1 contact + enclosed text -> framed global/hierarchical net label (not a device).
  1 contact, no text        -> power/ground symbol or split-discrete fragment.
  2 contacts                -> 2-pin discrete, printed pin numbers read along stems.
  >=3                       -> multi-pin body with a true stem-free core box.

Generality contract: zero hardcoded hue/RGB, zero KiCad library, zero model/drawing IDs.
"""
from __future__ import annotations

from math import hypot
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from monochrome_front import PageScale, body_edge_side

_DIRS8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _odd(v: float) -> int:
    k = int(round(v))
    return k if k % 2 == 1 else k + 1


def _bbox_of(mask: np.ndarray) -> list[int] | None:
    yy, xx = np.where(mask)
    if not len(xx):
        return None
    return [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]


def _union_find(n: int):
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    return find, union


def layer_wire_paths(
    wire_mask: np.ndarray,
    scale: PageScale,
    inner_bounds: tuple[int, int, int, int],
    bridge_boxes: list[dict[str, Any]] | None = None,
    *, junction_map=None, crossing_map=None, calibration=None,
) -> dict[str, Any]:
    """Skeleton wire tracing on the clean unsupervised wire layer W.

    No destructive long-kernel opening: short stubs and 45-degree wires survive.
    Only tiny isolated dust specks are removed. Junction arbitration uses the solder
    dot distance-transform peak; undotted 4-way crossings bridge straight-through.
    """
    from scipy.spatial import cKDTree

    h, w = wire_mask.shape
    ix0, iy0, ix1, iy1 = inner_bounds
    work = np.zeros((h, w), dtype=np.uint8)
    work[iy0:iy1, ix0:ix1] = wire_mask[iy0:iy1, ix0:ix1].astype(np.uint8)

    # Dust only: tiny isolated specks (never touches a real junction by size).
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    dust_area = max(6, int(round(scale.stroke_w ** 2)))
    dust_dim = max(scale.px(4), int(round(1.5 * scale.stroke_w)))
    for i in range(1, n):
        x, y, bw, bh, area = stats[i].tolist()
        if area < dust_area and max(bw, bh) < dust_dim:
            work[y:y + bh, x:x + bw][lbl[y:y + bh, x:x + bw] == i] = 0

    skel = cv2.ximgproc.thinning(work * 255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN) > 0
    deg = cv2.filter2D(skel.astype(np.uint8), -1,
                       np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8),
                       borderType=cv2.BORDER_CONSTANT)
    deg = np.where(skel, deg, 0).astype(np.int32)
    dt = cv2.distanceTransform(work, cv2.DIST_L2, 3)

    def neighbors(y: int, x: int) -> list[tuple[int, int]]:
        out = []
        for dy, dx in _DIRS8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
                out.append((ny, nx))
        return out

    node_pix = skel & (deg != 2)
    node_set = set(map(tuple, np.argwhere(node_pix)))
    # Thick strokes yield 2x2 node blocks (and staircase corners) at one physical
    # junction; cluster nearby node pixels so arbitration sees ONE junction with all
    # its arms, scaled by the measured stroke width.
    site_r = max(1, int(round(0.8 * scale.stroke_w)))
    ncl, nlbl = cv2.connectedComponents(
        cv2.dilate(node_pix.astype(np.uint8),
                   np.ones((2 * site_r + 1, 2 * site_r + 1), np.uint8)), connectivity=8)
    node_cid = np.where(node_pix, nlbl, 0)
    cluster_pixels: dict[int, list[tuple[int, int]]] = {}
    for (ny, nx) in sorted(node_set):
        cluster_pixels.setdefault(int(node_cid[ny, nx]), []).append((ny, nx))
    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[list[tuple[int, int]]] = []

    def walk(start: tuple[int, int], nxt: tuple[int, int]) -> list[tuple[int, int]]:
        path = [start, nxt]
        visited.add((start, nxt))
        visited.add((nxt, start))
        prev, cur = start, nxt
        while cur not in node_set:
            cands = [r for r in neighbors(*cur) if r != prev and (cur, r) not in visited]
            if not cands:
                break
            nr = cands[0]
            visited.add((cur, nr))
            visited.add((nr, cur))
            path.append(nr)
            prev, cur = cur, nr
        return path

    for p in sorted(node_set):
        for q in neighbors(*p):
            if (p, q) not in visited:
                chains.append(walk(p, q))
    # Closed loops with no node (rare): start from any unvisited skeleton pixel.
    ys, xs = np.where(skel)
    for p in zip(ys.tolist(), xs.tolist()):
        if deg[p] == 2 and all((p, q) not in visited for q in neighbors(*p)):
            q = neighbors(*p)[0]
            chains.append(walk(p, q))

    # Prune thinning spurs: dead-end branches shorter than ~stroke_w at a junction.
    spur_max = max(scale.px(3), int(round(1.1 * scale.stroke_w)))
    kept_chains: list[list[tuple[int, int]]] = []
    for ch in chains:
        if len(ch) - 1 < spur_max and (deg[ch[0]] >= 3 or deg[ch[-1]] >= 3) \
                and (deg[ch[0]] == 1 or deg[ch[-1]] == 1):
            continue
        kept_chains.append(ch)
    chains = kept_chains

    # Split each chain into maximal straight segments (H / V / 45-degree).
    raw_segs: list[tuple[list[int], int]] = []
    for ci, ch in enumerate(chains):
        if len(ch) < 2:
            continue
        run_start = 0
        d0 = (ch[1][0] - ch[0][0], ch[1][1] - ch[0][1])
        for i in range(2, len(ch)):
            d = (ch[i][0] - ch[i - 1][0], ch[i][1] - ch[i - 1][1])
            if d != d0:
                a, b = ch[run_start], ch[i - 1]
                raw_segs.append(([a[1], a[0], b[1], b[0]], ci))
                run_start = i - 1
                d0 = d
        a, b = ch[run_start], ch[-1]
        raw_segs.append(([a[1], a[0], b[1], b[0]], ci))
    # Drop segments internal to a junction cluster (the 1px diagonal inside a crossing).
    segments: list[list[int]] = []
    seg_chain: list[int] = []
    kept_raw: list[bool] = []
    for seg, ci in raw_segs:
        x1, y1, x2, y2 = seg
        ca, cb = int(nlbl[y1, x1]), int(nlbl[y2, x2])
        seg_len = abs(x2 - x1) + abs(y2 - y1)
        keep = not (ca != 0 and ca == cb and seg_len <= 2 * site_r + 3)
        kept_raw.append(keep)
        if keep:
            segments.append(seg)
            seg_chain.append(ci)
    # Consecutive segments of one chain meet at a corner -> always conduct, but never
    # across a dropped junction-internal segment.
    corner_links: list[tuple[int, int]] = []
    kept_idx = [i for i, k in enumerate(kept_raw) if k]
    pos = {ri: si for si, ri in enumerate(kept_idx)}
    for a, b in zip(kept_idx, kept_idx[1:]):
        if raw_segs[a][1] == raw_segs[b][1] and b == a + 1:
            corner_links.append((pos[a], pos[b]))

    find, union = _union_find(len(segments))
    for a, b in corner_links:
        union(a, b)
    by_chain: dict[int, list[int]] = {}
    for si, ci in enumerate(seg_chain):
        by_chain.setdefault(ci, []).append(si)

    def seg_dir(si: int, from_pt: tuple[int, int]) -> tuple[float, float]:
        x1, y1, x2, y2 = segments[si]
        vx, vy = x2 - x1, y2 - y1
        if (x1, y1) != from_pt:
            vx, vy = -vx, -vy
        nrm = hypot(vx, vy) or 1.0
        return vx / nrm, vy / nrm

    # Incident segments per junction node (endpoint within 1.5 px of the node).
    junctions: list[list[int]] = []
    crossings: list[list[int]] = []
    end_tol = max(scale.px(3), int(round(1.2 * scale.stroke_w)))
    # Measure the true wire half-width from the distance transform on the skeleton:
    # the stroke_w estimate alone under-sizes thin wires and makes plain crossings
    # pass the solder-dot threshold.
    wire_half_w = max(1.0, float(np.median(dt[skel])) if skel.any() else scale.stroke_w / 2.0)
    # A plain cross intersection reaches ~2.2-2.9x the median skeleton half-width in
    # distance transform; a solder dot blob reaches >=4x. Keep a clear margin above
    # the cross geometry so undotted crossings never conduct.
    dot_thr = max(.9 * scale.stroke_w, 3.2 * wire_half_w)
    dot_r = max(scale.px(3), int(round(2.5 * wire_half_w)) + 1)
    half = max(1, int(round(wire_half_w)) + 1)
    # Pixel endpoints lie on the integer lattice. A radius of 1.5 pixels
    # covers exactly the surrounding 3 by 3 neighborhood. Preserve the
    # original segment iteration order, including first-end priority.
    endpoint_index = {}
    for si, (x1, y1, x2, y2) in enumerate(segments):
        for point in ((x1, y1), (x2, y2)):
            endpoint_index.setdefault(point, []).append(si)

    for cid, pix in sorted(cluster_pixels.items()):
        ny = int(round(sum(p[0] for p in pix) / len(pix)))
        nx = int(round(sum(p[1] for p in pix) / len(pix)))
        incident = []
        nearby = {si for py, px in pix for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                  for si in endpoint_index.get((px + dx, py + dy), ())}
        for si in sorted(nearby):
            x1, y1, x2, y2 = segments[si]
            if any(hypot(x1 - px, y1 - py) <= 1.5 for py, px in pix):
                incident.append((si, (x1, y1)))
            elif any(hypot(x2 - px, y2 - py) <= 1.5 for py, px in pix):
                incident.append((si, (x2, y2)))
        d = len(incident)
        if d < 2:
            continue
        if d == 2:
            # Two arms meeting at a node cluster are a plain corner (staircase
            # thinning can make a deg!=2 cluster at an L bend) -> always conduct.
            union(incident[0][0], incident[1][0])
            continue
        peak = max(float(dt[py, px]) for py, px in pix)
        is_dot = peak >= dot_thr
        learned = d >= 4 and junction_map is not None and crossing_map is not None
        if not is_dot or (learned and peak < 1.15 * dot_thr):
            y_lo, y_hi = max(0, ny - dot_r), min(h, ny + dot_r + 1)
            x_lo, x_hi = max(0, nx - dot_r), min(w, nx + dot_r + 1)
            patch = work[y_lo:y_hi, x_lo:x_hi].astype(bool)
            yy, xx = np.ogrid[y_lo - ny : y_hi - ny, x_lo - nx : x_hi - nx]
            diag = (np.abs(xx) >= half) & (np.abs(yy) >= half) & (xx * xx + yy * yy <= dot_r * dot_r)
            coverage = float(patch[diag].mean()) if diag.any() else 0.
            # Diagonal occupancy alone is ambiguous around touching outlines.
            # Require an inscribed blob diameter of at least 1.8 strokes.
            is_dot = is_dot or (coverage >= .75 and peak >= .9 * scale.stroke_w
                               and peak >= 1.8 * wire_half_w)
        if learned:
            # A wide stroke can look like a dot, so test the neural
            # crossing hypothesis even at visually dense four-way nodes.
            radius = max(1, round(scale.stroke_w))
            region = np.s_[max(0,ny-radius):ny+radius+1,max(0,nx-radius):nx+radius+1]
            cross, join = float(crossing_map[region].max()), float(junction_map[region].max())
            cuts = calibration or {}
            if cross >= cuts.get("crossing", .7) and cross > join:
                is_dot = False
            elif join >= cuts.get("junction", .65) and join > cross:
                is_dot = True
        if d == 3 or is_dot:
            # T-junctions always conduct; dotted crossings conduct fully.
            for si, _ in incident[1:]:
                union(incident[0][0], si)
            junctions.append([nx, ny])
        else:
            # Undotted 4-way+: bridge straight-through opposite arms only.
            dirs = [seg_dir(si, pt) for si, pt in incident]
            paired: set[int] = set()
            for i in range(len(incident)):
                if i in paired:
                    continue
                best_j, best_dot = None, -0.7
                for j in range(i + 1, len(incident)):
                    if j in paired:
                        continue
                    dp = dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1]
                    if dp < best_dot:
                        best_dot, best_j = dp, j
                if best_j is not None:
                    union(incident[i][0], incident[best_j][0])
                    paired.add(i)
                    paired.add(best_j)
            crossings.append([nx, ny])

    # Bridge small anti-aliasing gaps between separate chains: collinear end-to-end
    # or a true T-touch (endpoint on another segment's interior). Never re-join arms
    # of an undotted crossing: their endpoints meet at the crossing node by design.
    cross_mask = np.zeros((h, w), dtype=bool)
    for (cx, cy) in crossings:
        cross_mask[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = True
    # Bounding-box rejection for both gap tests. Sorting candidate
    # indices preserves the union order and hence the wire IDs.
    cells = {}
    cell = max(scale.px(16), int(round(2 * scale.char_h)))

    def covering(segment, pad):
        x, y, u, v = segment
        for col in range((min(x, u) - pad) // cell, (max(x, u) + pad) // cell + 1):
            for row in range((min(y, v) - pad) // cell, (max(y, v) + pad) // cell + 1):
                yield col, row

    for i, seg in enumerate(segments):
        for key in covering(seg, 0):
            cells.setdefault(key, []).append(i)

    def neighbors(i, pad):
        return sorted({j for key in covering(segments[i], pad)
                       for j in cells.get(key, ()) if j > i})

    for i in range(len(segments)):
        x1, y1, x2, y2 = segments[i]
        for j in neighbors(i, end_tol):
            if find(i) == find(j):
                continue
            a1, b1, a2, b2 = segments[j]
            close_pair = None
            for p, q in (((x1, y1), (a1, b1)), ((x1, y1), (a2, b2)),
                         ((x2, y2), (a1, b1)), ((x2, y2), (a2, b2))):
                if hypot(p[0] - q[0], p[1] - q[1]) <= end_tol:
                    close_pair = (p, q)
                    break
            if close_pair is not None:
                (px, py), (qx, qy) = close_pair
                mx, my = int((px + qx) / 2), int((py + qy) / 2)
                if cross_mask[min(h - 1, my), min(w - 1, mx)]:
                    continue
                union(i, j)
                continue
            for (ex, ey) in ((x1, y1), (x2, y2)):
                if cross_mask[ey, ex]:
                    continue
                if b1 == b2 and b1 - end_tol <= ey <= b1 + end_tol and a1 - end_tol <= ex <= a2 + end_tol:
                    union(i, j)
                    break
                if a1 == a2 and a1 - end_tol <= ex <= a1 + end_tol and b1 - end_tol <= ey <= b2 + end_tol:
                    union(i, j)
                    break

    # Collinear gap bridging (skeleton corner breaks and wires interrupted by carved text).
    # Only collinear H/V ends join; perpendicular arms at an undotted crossing stay separate.
    gap_tol = max(scale.px(4), int(round(2.0 * scale.stroke_w)), int(round(0.25 * scale.char_h)))

    def _collinear_gap_ok(a: list[int], b: list[int]) -> bool:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        if ay1 == ay2 and by1 == by2 and abs(ay1 - by1) <= gap_tol:
            alo, ahi = min(ax1, ax2), max(ax1, ax2)
            blo, bhi = min(bx1, bx2), max(bx1, bx2)
            if alo <= bhi and blo <= ahi:
                return False
            gap = max(alo, blo) - min(ahi, bhi)
            return 0 < gap <= gap_tol
        if ax1 == ax2 and bx1 == bx2 and abs(ax1 - bx1) <= gap_tol:
            alo, ahi = min(ay1, ay2), max(ay1, ay2)
            blo, bhi = min(by1, by2), max(by1, by2)
            if alo <= bhi and blo <= ahi:
                return False
            gap = max(alo, blo) - min(ahi, bhi)
            return 0 < gap <= gap_tol
        return False

    for i in range(len(segments)):
        for j in neighbors(i, gap_tol):
            if find(i) == find(j):
                continue
            if not _collinear_gap_ok(segments[i], segments[j]):
                continue
            a = segments[i]
            b = segments[j]
            if a[1] == a[3] and b[1] == b[3]:
                mx = (max(min(a[0], a[2]), min(b[0], b[2])) + min(max(a[0], a[2]), max(b[0], b[2]))) // 2
                my = (a[1] + b[1]) // 2
            else:
                my = (max(min(a[1], a[3]), min(b[1], b[3])) + min(max(a[1], a[3]), max(b[1], b[3]))) // 2
                mx = (a[0] + b[0]) // 2
            if cross_mask[min(h - 1, my), min(w - 1, mx)]:
                continue
            union(i, j)

    # Bridge collinear wire segments across carved text boxes: endpoints on opposite
    # sides of the same text box, aligned within gap_tol.
    if bridge_boxes:
        h_idx = [i for i, (x1, y1, x2, y2) in enumerate(segments) if y1 == y2]
        v_idx = [i for i, (x1, y1, x2, y2) in enumerate(segments) if x1 == x2]
        for tb in bridge_boxes:
            bx0, by0, bx1, by1 = [int(round(v)) for v in tb["box"]]
            pad_x = max(scale.px(2), bx1 - bx0) + 2 * gap_tol
            pad_y = max(scale.px(2), by1 - by0) + 2 * gap_tol
            cand_h = []
            for i in h_idx:
                x1, y1, x2, y2 = segments[i]
                if not (by0 - gap_tol <= y1 <= by1 + gap_tol):
                    continue
                alo, ahi = min(x1, x2), max(x1, x2)
                if ahi < bx0 - gap_tol or alo > bx1 + gap_tol:
                    continue
                cand_h.append((i, alo, ahi))
            cand_h.sort(key=lambda t: t[1])
            for a in range(len(cand_h)):
                i, alo, ahi = cand_h[a]
                y1 = segments[i][1]
                for b in range(a + 1, len(cand_h)):
                    j, blo, bhi = cand_h[b]
                    if blo > bx1 + gap_tol:
                        break
                    if find(i) == find(j):
                        continue
                    if abs(y1 - segments[j][1]) > gap_tol:
                        continue
                    if alo <= blo:
                        gap = blo - ahi
                        if ahi <= bx1 + 2 and blo >= bx0 - 2 and 0 <= gap <= (bx1 - bx0) + 2 * gap_tol:
                            union(i, j)
                    else:
                        gap = alo - bhi
                        if bhi <= bx1 + 2 and alo >= bx0 - 2 and 0 <= gap <= (bx1 - bx0) + 2 * gap_tol:
                            union(i, j)
            cand_v = []
            for i in v_idx:
                x1, y1, x2, y2 = segments[i]
                if not (bx0 - gap_tol <= x1 <= bx1 + gap_tol):
                    continue
                alo, ahi = min(y1, y2), max(y1, y2)
                if ahi < by0 - gap_tol or alo > by1 + gap_tol:
                    continue
                cand_v.append((i, alo, ahi))
            cand_v.sort(key=lambda t: t[1])
            for a in range(len(cand_v)):
                i, alo, ahi = cand_v[a]
                x1 = segments[i][0]
                for b in range(a + 1, len(cand_v)):
                    j, blo, bhi = cand_v[b]
                    if blo > by1 + gap_tol:
                        break
                    if find(i) == find(j):
                        continue
                    if abs(x1 - segments[j][0]) > gap_tol:
                        continue
                    if alo <= blo:
                        gap = blo - ahi
                        if ahi <= by1 + 2 and blo >= by0 - 2 and 0 <= gap <= (by1 - by0) + 2 * gap_tol:
                            union(i, j)
                    else:
                        gap = alo - bhi
                        if bhi <= by1 + 2 and alo >= by0 - 2 and 0 <= gap <= (by1 - by0) + 2 * gap_tol:
                            union(i, j)

    remap: dict[int, int] = {}
    groups = [remap.setdefault(find(i), len(remap) + 1) for i in range(len(segments))]

    hanging_tips: list[dict[str, Any]] = []
    for ci, ch in enumerate(chains):
        for end_i in (0, -1):
            p = ch[end_i]
            if deg[p] != 1:
                continue
            q = ch[1] if end_i == 0 else ch[-2]
            dy, dx = p[0] - q[0], p[1] - q[1]
            nrm = hypot(dx, dy) or 1.0
            sis = by_chain.get(ci, [])
            if not sis:
                continue
            si = sis[0] if end_i == 0 else sis[-1]
            x1, y1, x2, y2 = segments[si]
            hanging_tips.append({"x": int(p[1]), "y": int(p[0]),
                                 "dir": [int(round(dx / nrm)), int(round(dy / nrm))],
                                 "seg": si, "group": groups[si],
                                 "len": int(abs(x2 - x1) + abs(y2 - y1))})

    pts: list[tuple[float, float]] = []
    gids: list[int] = []
    for (x1, y1, x2, y2), g in zip(segments, groups, strict=True):
        length = int(hypot(x2 - x1, y2 - y1))
        npts = max(2, length // 2 + 1)
        for t in np.linspace(0.0, 1.0, npts):
            pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
            gids.append(g)
    points = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    wire_out = np.zeros((h, w), dtype=np.uint8)
    thick = max(scale.px(2), int(round(scale.stroke_w)))
    for x1, y1, x2, y2 in segments:
        cv2.line(wire_out, (x1, y1), (x2, y2), 1, thick)
    return {
        "segments": segments, "groups": groups, "junctions": junctions, "crossings": crossings,
        "hanging_tips": hanging_tips, "wire_mask": wire_out.astype(bool),
        "path_points": points, "path_groups": np.asarray(gids, dtype=np.int32),
        "path_tree": cKDTree(points), "step": 4,
    }


def _entities(symbol_mask: np.ndarray, front: dict[str, Any], scale: PageScale,
              count_only: bool = False, merge_r_override: int | None = None) -> Any:
    """Aggregate symbol-layer ink into device entities.

    Text suppression is interior-only: DBNet boxes strictly inside a closed body
    interior are erased; protruding pin stems and body perimeters are NEVER cut.
    A tiny 1-2 px closing heals anti-aliasing breaks without fusing neighbors.

    count_only=True returns just the number of surviving entities, computing each
    component's pixel count on its bounding-box crop instead of allocating and
    retaining a full-page mask per component (the rescue gate only needs the count;
    retaining hundreds of full-page masks exhausted RAM on dense pages like sensor).
    """
    h, w = symbol_mask.shape
    ix0, iy0, ix1, iy1 = front["inner_bounds"]
    sym = symbol_mask.copy()
    sym[:iy0, :] = False
    sym[iy1:, :] = False
    sym[:, :ix0] = False
    sym[:, ix1:] = False
    # Sheet furniture: ruler ticks / numbers hug a full-span frame line near a page
    # edge; the title block is a large closed rectangle anchored to a page edge.
    ch = scale.char_h
    strong = front["strong_ink"]
    band = int(round(2.5 * ch))
    my, mx = int(0.08 * h), int(0.08 * w)
    row_cov = strong.mean(axis=1)
    col_cov = strong.mean(axis=0)
    edge_rows = list(np.flatnonzero(row_cov[:my] > 0.7)) + list(np.flatnonzero(row_cov[h - my:] > 0.7) + h - my)
    edge_cols = list(np.flatnonzero(col_cov[:mx] > 0.7)) + list(np.flatnonzero(col_cov[w - mx:] > 0.7) + w - mx)
    for r in edge_rows:
        sym[max(0, r - band):min(h, r + band + 1), :] = False
    for c in edge_cols:
        sym[:, max(0, c - band):min(w, c + band + 1)] = False
    for b in front["bodies"]:
        x, y, u, v = b["box"]
        if (u - x) * (v - y) > (6 * ch) ** 2 and (
                x <= 0.03 * w or u >= 0.97 * w or y <= 0.03 * h or v >= 0.97 * h):
            sym[max(0, y):min(h, v), max(0, x):min(w, u)] = False
    # Title block: a COMPACT closed rectangle flush against the inner frame edge. The
    # page-spanning decorative wire web is already excluded from symbol_mask upstream
    # (chroma_layers rescue), so erasing compact corner rectangles here never wipes the web.
    cnts, _ = cv2.findContours(sym.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh > (8 * ch) ** 2 and bw > 4 * ch and bh > 3 * ch and (
                x + bw >= ix1 - 4 * ch or y + bh >= iy1 - 4 * ch
                or x <= ix0 + 4 * ch or y <= iy0 + 4 * ch):
            sym[y:y + bh, x:x + bw] = False
    for fl in front["framed_labels"]:
        x, y, u, v = fl["frame"]
        sym[max(0, y - 2) : min(h, v + 3), max(0, x - 2) : min(w, u + 3)] = False

    # Suppress only text strictly inside closed interiors (pin names inside ICs).
    filled = binary_fill_holes(sym)
    holes = filled & ~sym
    for tb in front["text_boxes"]:
        x, y, u, v = tb["box"]
        x, y = max(0, x), max(0, y)
        u, v = min(w, u), min(h, v)
        if u <= x or v <= y:
            continue
        box_area = (u - x) * (v - y)
        if int(holes[y:v, x:u].sum()) >= 0.5 * box_area:
            sym[y:v, x:u] = False

    merge_r = max(scale.px(2), int(round(0.45 * scale.stroke_w))) if merge_r_override is None else max(1, merge_r_override)
    k = 2 * merge_r + 1
    dil = cv2.dilate(sym.astype(np.uint8), np.ones((k, k), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    min_area = max(8, int(round(scale.stroke_w * 3)))
    out: list[dict[str, Any]] = []
    count = 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i].tolist()
        if area < min_area:
            continue
        if bw > 0.9 * (ix1 - ix0) or bh > 0.9 * (iy1 - iy0):
            continue
        sub = sym[y:y + bh, x:x + bw] & (lbl[y:y + bh, x:x + bw] == i)
        npix = int(sub.sum())
        if npix < min_area:
            continue
        if count_only:
            count += 1
            continue
        ys_s, xs_s = np.where(sub)
        xlo, xhi = int(xs_s.min()), int(xs_s.max()) + 1
        ylo, yhi = int(ys_s.min()), int(ys_s.max()) + 1
        bbox = [int(x + xlo), int(y + ylo), int(x + xhi), int(y + yhi)]
        out.append({"sub": sub[ylo:yhi, xlo:xhi].copy(), "bbox": bbox, "npix": npix})
    return count if count_only else out


def _entity_crop(e: dict[str, Any], rx0: int, ry0: int, rx1: int, ry1: int) -> np.ndarray:
    """Slice an entity's bbox-local boolean mask into page window [ry0:ry1, rx0:rx1]."""
    out = np.zeros((max(0, ry1 - ry0), max(0, rx1 - rx0)), dtype=bool)
    ex0, ey0, ex1, ey1 = e["bbox"]
    ix0, iy0 = max(rx0, ex0), max(ry0, ey0)
    ix1, iy1 = min(rx1, ex1), min(ry1, ey1)
    if ix1 > ix0 and iy1 > iy0:
        out[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0] = e["sub"][iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]
    return out


def _is_x_marker(mask: np.ndarray, bbox: list[int], scale: PageScale) -> bool:
    """Small symmetric diagonal X (no-connect marker) purely from mask geometry."""
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    if not (0.3 * scale.char_h <= max(bw, bh) <= 0.95 * scale.char_h):
        return False
    if min(bw, bh) < 0.7 * max(bw, bh):
        return False
    sub = mask[y0:y1, x0:x1]
    ch, cw = sub.shape
    # A true X has ink at its center; hollow triangles / circles / boxes do not.
    cy0, cy1 = int(0.35 * ch), max(int(0.65 * ch), int(0.35 * ch) + 1)
    cx0, cx1 = int(0.35 * cw), max(int(0.65 * cw), int(0.35 * cw) + 1)
    if float(sub[cy0:cy1, cx0:cx1].mean()) < 0.3:
        return False
    dil = cv2.dilate(sub.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    steps = np.linspace(0.1, 0.9, 16)
    ys = np.rint(steps * (ch - 1)).astype(int)
    xs1 = np.rint(steps * (cw - 1)).astype(int)
    xs2 = np.rint((1.0 - steps) * (cw - 1)).astype(int)
    return bool(min(dil[ys, xs1].mean(), dil[ys, xs2].mean()) >= 0.7)


def _core_bbox(e_mask: np.ndarray, scale: PageScale) -> list[int]:
    """True body core: fill closed interior, then strip thin protruding pin stems."""
    filled = binary_fill_holes(e_mask).astype(np.uint8)
    for frac in (0.8, 0.45):
        k = _odd(max(scale.px(5), frac * scale.char_h))
        core = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        bb = _bbox_of(core > 0)
        if bb is not None and (bb[2] - bb[0]) * (bb[3] - bb[1]) >= scale.area(16):
            return bb
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(e_mask.astype(np.uint8), connectivity=8)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, 4]))
        x, y, bw, bh, _ = stats[big].tolist()
        return [int(x), int(y), int(x + bw), int(y + bh)]
    return _bbox_of(e_mask)


def _stem_pin_boxes(
    front: dict[str, Any],
    core: list[int],
    side: str,
    px: float,
    py: float,
    scale: PageScale,
) -> tuple[list[int] | None, list[list[int]], bool]:
    """Pin-number crop along a stem: prefer an existing DBNet box outside the core,
    else the grayscale word finder, else generous both-side candidate crops."""
    from dual_discovery import _pin_number_box

    ch = scale.char_h
    x, y, u, v = core
    rotated = side in ("top", "bottom")
    if side in ("left", "right"):
        ex = x if side == "left" else u
        lo, hi = sorted((ex, px))
        corridor = [lo - 0.3 * ch, py - 1.6 * ch, hi + 0.3 * ch, py + 1.6 * ch]
    else:
        ey = y if side == "top" else v
        lo, hi = sorted((ey, py))
        corridor = [px - 1.6 * ch, lo - 0.3 * ch, px + 1.6 * ch, hi + 0.3 * ch]

    def _outside_core(b: list[int]) -> bool:
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        return not (x - 2 <= cx <= u + 2 and y - 2 <= cy <= v + 2)

    best_tb = None
    best_d = 1e9
    for tb in front["text_boxes"]:
        b = tb["box"]
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        if not (corridor[0] <= cx <= corridor[2] and corridor[1] <= cy <= corridor[3]):
            continue
        if not _outside_core(b):
            continue
        d = hypot(cx - px, cy - py)
        if d < best_d:
            best_d, best_tb = d, tb
    if best_tb is not None:
        return list(best_tb["box"]), [], bool(best_tb["rotated"])

    pin_box = _pin_number_box(front["strong_ink"], core, side, px, py, scale)
    if pin_box is not None:
        return pin_box, [], rotated

    # No detected box: crop both perpendicular sides of the stem midpoint for OCR.
    mx = (px + (x if side == "left" else u if side == "right" else px)) / 2.0
    my = (py + (y if side == "top" else v if side == "bottom" else py)) / 2.0
    cands: list[list[int]] = []
    if side in ("left", "right"):
        cands.append([int(mx - 1.1 * ch), int(py - 1.7 * ch), int(mx + 1.1 * ch), int(py - 0.3 * ch)])
        cands.append([int(mx - 1.1 * ch), int(py + 0.3 * ch), int(mx + 1.1 * ch), int(py + 1.7 * ch)])
    else:
        cands.append([int(px - 1.7 * ch), int(my - 1.1 * ch), int(px - 0.3 * ch), int(my + 1.1 * ch)])
        cands.append([int(px + 0.3 * ch), int(my - 1.1 * ch), int(px + 1.7 * ch), int(my + 1.1 * ch)])
    h_img, w_img = front["strong_ink"].shape
    cands = [[max(0, b[0]), max(0, b[1]), min(w_img, b[2]), min(h_img, b[3])] for b in cands]
    cands = [b for b in cands if b[2] > b[0] + 3 and b[3] > b[1] + 3]
    return None, cands, rotated


def _discrete_pin_crops(
    front: dict[str, Any],
    part_box: list[int],
    cx: float,
    cy: float,
    scale: PageScale,
) -> tuple[list[int] | None, list[list[int]], bool]:
    """Printed pin-number crops for a 2-pin discrete terminal (Bug 7)."""
    ch = scale.char_h
    bcx, bcy = (part_box[0] + part_box[2]) / 2.0, (part_box[1] + part_box[3]) / 2.0
    horizontal = abs(cx - bcx) >= abs(cy - bcy)
    best_tb = None
    best_d = 1e9
    for tb in front["text_boxes"]:
        b = tb["box"]
        tx, ty = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        if part_box[0] - 2 <= tx <= part_box[2] + 2 and part_box[1] - 2 <= ty <= part_box[3] + 2:
            continue
        d = hypot(tx - cx, ty - cy)
        if d <= 1.3 * ch and d < best_d:
            best_d, best_tb = d, tb
    if best_tb is not None:
        return list(best_tb["box"]), [], bool(best_tb["rotated"])
    cands: list[list[int]] = []
    if horizontal:
        cands.append([int(cx - 1.0 * ch), int(cy - 1.7 * ch), int(cx + 1.0 * ch), int(cy - 0.3 * ch)])
        cands.append([int(cx - 1.0 * ch), int(cy + 0.3 * ch), int(cx + 1.0 * ch), int(cy + 1.7 * ch)])
    else:
        cands.append([int(cx - 1.7 * ch), int(cy - 1.0 * ch), int(cx - 0.3 * ch), int(cy + 1.0 * ch)])
        cands.append([int(cx + 0.3 * ch), int(cy - 1.0 * ch), int(cx + 1.7 * ch), int(cy + 1.0 * ch)])
    h_img, w_img = front["strong_ink"].shape
    cands = [[max(0, b[0]), max(0, b[1]), min(w_img, b[2]), min(h_img, b[3])] for b in cands]
    cands = [b for b in cands if b[2] > b[0] + 3 and b[3] > b[1] + 3]
    return None, cands, not horizontal


def _ground_symbol_net(mask: np.ndarray, bbox: list[float], contact: tuple[float, float],
                       ch: float) -> str | None:
    """Recognize a classic symbol-only ground from pure geometry (hue-invariant,
    cross-EDA): a downward stack of 2-3 horizontal bars of decreasing width, or a
    symmetric downward triangle, attached at the top to the wire. Returns 'GND' or
    None. No color, no symbol library, no page IDs."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    W, H = x1 - x0, y1 - y0
    if W < 1 or H < 1:
        return None
    if not (0.45 * ch <= W <= 2.4 * ch and 0.35 * ch <= H <= 2.4 * ch):
        return None
    cx, cy = contact
    # The wire attaches at the TOP of a downward-pointing ground symbol.
    if cy > y0 + 0.5 * H:
        return None
    sub = mask[y0:y1, x0:x1]
    widths = np.zeros(H, dtype=float)
    centers = np.zeros(H, dtype=float)
    for r in range(H):
        cols = np.nonzero(sub[r])[0]
        if len(cols):
            widths[r] = cols[-1] - cols[0] + 1
            centers[r] = (cols[-1] + cols[0]) / 2.0
    ink_rows = np.nonzero(widths > 0)[0]
    if len(ink_rows) < 3:
        return None
    w_top = float(np.max(widths[ink_rows]))
    if w_top < 0.5 * W:
        return None
    # Rows nearly erased by overlapping interior text suppression (or anti-alias
    # slivers) must not perturb the symmetry/shape axis of a genuine symbol.
    strong_rows = ink_rows[widths[ink_rows] > 1]
    if len(strong_rows) < 3:
        return None
    # Strict symmetry about a common vertical axis.
    cmed = float(np.median(centers[strong_rows]))
    if float(np.max(np.abs(centers[strong_rows] - cmed))) > 0.12 * W:
        return None
    widest_row = int(ink_rows[int(np.argmax(widths[ink_rows]))])
    if widest_row > 0.6 * H:
        return None
    # Split into contiguous horizontal ink bands (bars) separated by blank rows.
    bands: list[list[int]] = []
    cur: list[int] = []
    gap_max = 0
    last_row = None
    for r in range(H):
        if widths[r] > 0:
            if last_row is not None and r - last_row > 1:
                gap_max = max(gap_max, r - last_row - 1)
            cur.append(r)
            last_row = r
        elif cur:
            bands.append(cur)
            cur = []
    if cur:
        bands.append(cur)
    if len(bands) >= 2:
        # Graduated-bar ground: 2-5 centered horizontal bars, each narrower than the one above.
        if len(bands) > 5 or gap_max > 1.5 * ch:
            return None
        bar_w = [float(np.max(widths[b])) for b in bands]
        if bar_w[0] < 0.5 * W or bar_w[-1] > 0.75 * bar_w[0]:
            return None
        for k in range(1, len(bar_w)):
            if bar_w[k] >= 0.92 * bar_w[k - 1]:
                return None
            if float(np.max(widths[bands[k]])) - float(np.min(widths[bands[k]])) > 0.25 * W + 2.0:
                return None
        return "GND"
    # Single continuous shape: downward-pointing symmetric triangle (optionally stemmed).
    tri_rows = strong_rows[strong_rows >= widest_row]
    if len(tri_rows) < max(4, int(round(0.22 * H))):
        return None
    span = int(tri_rows[-1] - tri_rows[0]) + 1
    if len(tri_rows) < 0.7 * span:
        return None
    tw = widths[tri_rows]
    if float(np.mean((tw[1:] - tw[:-1]) <= 1.0)) < 0.9:
        return None
    if tw[-1] > 0.35 * tw[0]:
        return None
    if float(len(tri_rows)) < 0.35 * float(tw.max()):
        return None
    return "GND"


def _ground_stack_net(top_entity: dict[str, Any], contact: tuple[float, float],
                      entities: list[dict[str, Any]], ch: float):
    """A classic ground symbol is often drawn as 2-3 disconnected horizontal bars of
    decreasing width, so each bar becomes its own entity. Group the bars stacked below
    a wire-contacted top bar (x-aligned, narrowing downward, tight vertical gaps) and
    test the union for ground geometry. Returns (net, consumed_entities) or (None, [])."""
    cx, cy = contact
    tb = top_entity["bbox"]
    lower: list[dict[str, Any]] = []
    for e in entities:
        if e is top_entity:
            continue
        bb = e["bbox"]
        W, H = bb[2] - bb[0], bb[3] - bb[1]
        ecx = (bb[0] + bb[2]) / 2.0
        if abs(ecx - cx) > 0.5 * ch:
            continue
        if bb[1] < tb[3] - 0.3 * ch or bb[1] > cy + 2.8 * ch:
            continue
        if W < 0.35 * ch or W > 2.5 * ch or H > 0.8 * ch or W < 1.1 * H:
            continue
        lower.append(e)
    if not lower:
        return None, []
    lower.sort(key=lambda e: e["bbox"][1])
    stack = [top_entity] + lower
    widths = [e["bbox"][2] - e["bbox"][0] for e in stack]
    for k in range(1, len(stack)):
        if widths[k] > widths[k - 1] + 0.2 * ch:
            return None, []
        if stack[k]["bbox"][1] - stack[k - 1]["bbox"][3] > 1.8 * ch:
            return None, []
    x0, y0, x1, y1 = stack[0]["bbox"]
    for e in stack[1:]:
        bb = e["bbox"]
        x0, y0 = min(x0, bb[0]), min(y0, bb[1])
        x1, y1 = max(x1, bb[2]), max(y1, bb[3])
    um = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for e in stack:
        bx0, by0, bx1, by1 = e["bbox"]
        um[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] |= e["sub"]
    gnet = _ground_symbol_net(um, [0, 0, x1 - x0, y1 - y0], (contact[0] - x0, contact[1] - y0), ch)
    if gnet is None:
        return None, []
    return gnet, stack


def parallel_terminal_rows(front, geom, calibration):
    """Recover bodyless, facing rows of leads in a collapsed layer split.

    Only pair repeated rows with independent straight wire paths between them.
    Short gaps from overprinted strokes can close along the path, never across it.
    """
    from collections import defaultdict
    from dual_discovery import box_center

    scale = front["scale"]
    ch = scale.char_h
    mask = front["chroma"]["wire_mask"].astype(np.uint8)
    if not mask.any() or geom[0][mask > 0].mean() < calibration["wire"]:
        return None
    span = _odd(max(scale.px(3), 1.5 * ch))
    line = np.ones((1, span), np.uint8)
    closed = (cv2.morphologyEx(mask, cv2.MORPH_CLOSE, line) |
              cv2.morphologyEx(mask, cv2.MORPH_CLOSE, line.T))
    trace = layer_wire_paths(closed > 0, scale, front["inner_bounds"],
                             junction_map=geom[3], crossing_map=geom[4], calibration=calibration)
    groups = defaultdict(list)
    for tip in trace["hanging_tips"]:
        groups[tip["group"]].append(tip)
    tol = max(scale.px(2), 2 * scale.stroke_w)
    rows = []
    for ends in groups.values():
        if len(ends) != 2:
            continue
        a, b = ends
        axis = "x" if abs(a["x"] - b["x"]) > abs(a["y"] - b["y"]) else "y"
        cross = "y" if axis == "x" else "x"
        if a[axis] > b[axis]:
            a, b = b, a
        if b[axis] - a[axis] < 3 * ch or abs(a[cross] - b[cross]) > tol:
            continue
        for direction, left, right, items in rows:
            if axis == direction and abs(left - a[axis]) <= tol and abs(right - b[axis]) <= tol:
                items.append((a, b))
                break
        else:
            rows.append((axis, a[axis], b[axis], [(a, b)]))
    bodies = []
    for axis, left, right, items in rows:
        if len(items) < 4:
            continue
        cross = "y" if axis == "x" else "x"
        items.sort(key=lambda pair: pair[0][cross])
        gaps = np.diff([pair[0][cross] for pair in items])
        pitch = float(np.median(gaps))
        multiples = np.clip(np.rint(gaps / max(1, pitch)), 1, 3)
        if pitch < tol or np.any(abs(gaps - multiples * pitch) > .25 * pitch):
            continue
        # Require learned symbol or pin support across the paired banks.
        r = max(1, round(scale.stroke_w))
        def supported(t):
            x, y = t["x"], t["y"]
            window = np.s_[max(0, y-r):y+r+1, max(0, x-r):x+r+1]
            return (geom[1][window].max() >= calibration["symbol"]
                    or geom[2][window].max() >= calibration["pin"])
        if sum(supported(t) for pair in items for t in pair) < len(items):
            continue
        for k, edge in enumerate((left, right)):
            side = ("right", "left")[k] if axis == "x" else ("bottom", "top")[k]
            lo, hi = items[0][k][cross], items[-1][k][cross]
            pad = round(.5 * pitch)
            x, u = sorted((edge, edge + (1 if k else -1) * round(2 * ch)))
            core = [x, lo-pad, u, hi+pad] if axis == "x" else [lo-pad, x, hi+pad, u]
            stems = []
            for pair in items:
                t = pair[k]
                px, py = t["x"], t["y"]
                box, candidates, rot = _stem_pin_boxes(front, core, side, px, py, scale)
                stems.append(dict(side=side, xy=[px, py], stem_len=0, pin_box=box,
                                  pin_box_candidates=candidates, rotated=rot,
                                  wire_group=t["group"], pin_idx=-1))
            bodies.append(dict(box=core, center=list(box_center(core)), stems=stems))
    if not bodies or sum(len(b["stems"]) for b in bodies) < len(groups):
        return None
    return trace, bodies


def discover_from_layers(
    front: dict[str, Any],
    merge_r_override: int | None = None, *, image=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build body_records / discrete_parts / supply_tips from ALL W-S contacts.

    Returns a 4th dict with extra framed global labels discovered from enclosed-text
    1-contact entities (Class 1 net labels) and no-connect marker count.
    """
    from dual_discovery import _is_crossed_dnp, box_center

    scale: PageScale = front["scale"]
    strong_ink: np.ndarray = front["strong_ink"]
    soft_ink: np.ndarray = front["soft_ink"]
    wires = front["wires"]
    chroma = front["chroma"]
    h, w = strong_ink.shape
    ch = scale.char_h
    r_touch = max(scale.px(2), int(round(scale.stroke_w)) + 1)
    if front.get("geom_route"):
        r_touch += 1
    kt = 2 * r_touch + 1

    from instance_solver import split_fused
    entities = _entities(chroma["symbol_mask"], front, scale, merge_r_override=merge_r_override)
    native = {id(e) for e in entities}
    entities = split_fused(entities, front, scale.char_h)
    if image is not None and merge_r_override is None:
        from local_review import reread_fusion
        reviewed = []
        for entity in entities:
            pieces = reread_fusion(entity, image, front, ch, split_fused) if id(entity) in native else None
            reviewed.extend(pieces or [entity])
        entities = reviewed
    extras: dict[str, Any] = {"framed_labels": [], "nc_markers": 0}
    if not entities:
        return [], [], [], extras

    # ALL wire-symbol contacts: hanging tips, mid-wire T-contacts, multi-wire taps.
    # Use the raw wire LAYER (includes solder-dot bulges and full stroke width), not
    # just the re-rendered skeleton strokes.
    wmask = (chroma["wire_mask"] | wires["wire_mask"]).astype(np.uint8)
    sym_all = np.zeros((h, w), dtype=np.uint8)
    for e in entities:
        ex0, ey0, ex1, ey1 = e["bbox"]
        sym_all[ey0:ey1, ex0:ex1] |= e["sub"].astype(np.uint8)
    w_dil = cv2.dilate(wmask, np.ones((kt, kt), np.uint8))
    s_dil = cv2.dilate(sym_all, np.ones((kt, kt), np.uint8))
    zone = (w_dil > 0) & (s_dil > 0)
    tree = wires.get("path_tree")
    pgroups = wires.get("path_groups")
    attach_tol = max(scale.px(5), 3.0 * scale.stroke_w)

    def wire_group_at(x: float, y: float) -> int | None:
        if tree is not None:
            d, idx = tree.query([x, y])
            if d <= attach_tol:
                return int(pgroups[idx])
        return None

    for e in entities:
        x0, y0, x1, y1 = e["bbox"]
        pad = r_touch + 2
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
        local_mask = _entity_crop(e, rx0, ry0, rx1, ry1)
        reach = cv2.dilate(local_mask.astype(np.uint8), np.ones((kt, kt), np.uint8)).astype(bool)
        cpix = zone[ry0:ry1, rx0:rx1] & reach
        e["center"] = box_center(e["bbox"])
        e["contacts"] = []
        if not cpix.any():
            continue
        closed = cv2.morphologyEx(cpix.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        nc, clbl, cstats, ccent = cv2.connectedComponentsWithStats(closed, connectivity=8)
        e_dil1 = cv2.dilate(local_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        contacts: list[dict[str, Any]] = []
        for ci in range(1, nc):
            # Restrict each contact calculation to its own connected component.
            lx, ly, cw, chh = cstats[ci, :4].tolist()
            roi = np.s_[ly:ly + chh, lx:lx + cw]
            ox0, oy0 = rx0 + lx, ry0 + ly
            cm = clbl[roi] == ci
            tip_px = cm & e_dil1[roi]
            if tip_px.any():
                yy, xx = np.where(tip_px)
                px, py = float(xx.mean()) + ox0, float(yy.mean()) + oy0
            else:
                px, py = float(ccent[ci][0]) + rx0, float(ccent[ci][1]) + ry0
            grp = wire_group_at(px, py)
            if grp is None:
                grp = wire_group_at(float(ccent[ci][0]) + rx0, float(ccent[ci][1]) + ry0)
            if grp is None and tree is not None:
                # The zone straddles stem and wire; attach via the zone pixel nearest
                # the wire centerline (the centroid can sit on the stem side).
                zy, zx = np.where(cm)
                if len(zy):
                    pts = np.stack([zx + ox0, zy + oy0], axis=1).astype(np.float64)
                    dd, ii = tree.query(pts)
                    k = int(np.argmin(dd))
                    if dd[k] <= attach_tol:
                        grp = int(pgroups[ii[k]])
            if grp is None:
                continue
            dx, dy = e["center"][0] - px, e["center"][1] - py
            if abs(dx) >= abs(dy):
                direction = [1 if dx >= 0 else -1, 0]
            else:
                direction = [0, 1 if dy >= 0 else -1]
            # The overlap-blob centroid can sit inset on the lead side of the junction
            # (lead tips absorbed into the wire layer). Snap onto the nearest wire
            # centerline sample so the terminal lands at the actual contact point.
            # Pin-number OCR crops stay at the centroid (printed digits sit body-side).
            ox, oy = px, py
            if tree is not None:
                dd, ii = tree.query([px, py])
                if max(1.0, 0.5 * scale.stroke_w) < dd <= max(scale.px(6), 0.5 * ch):
                    px, py = float(tree.data[ii][0]), float(tree.data[ii][1])
            if front.get("pin_peaks") is not None:
                local = front["pin_peaks"][ry0:ry1, rx0:rx1]
                scores = np.where(cm & cpix[roi], local[roi], 0)
                iy, ix = np.unravel_index(scores.argmax(), scores.shape)
                if scores[iy, ix] and wire_group_at(ix + ox0, iy + oy0) == grp:
                    px, py = ix + ox0, iy + oy0
            contacts.append({"x": int(round(px)), "y": int(round(py)),
                             "cx": int(round(ox)), "cy": int(round(oy)), "dir": direction,
                             "group": grp, "seg": -1, "len": 0})
        # Merge contacts closer than ~stroke_w (same stem tip tapped by several wires).
        merged: list[dict[str, Any]] = []
        for c in contacts:
            if any(hypot(c["x"] - m["x"], c["y"] - m["y"]) <= max(scale.px(3), scale.stroke_w) for m in merged):
                continue
            merged.append(c)
        e["contacts"] = merged

    # X no-connect markers: small symmetric X at a pin tip, no wire -> not a device.
    kept: list[dict[str, Any]] = []
    for e in entities:
        ex0, ey0, ex1, ey1 = e["bbox"]
        if len(e["contacts"]) <= 1 and _is_x_marker(e["sub"], [0, 0, ex1 - ex0, ey1 - ey0], scale):
            extras["nc_markers"] += 1
            continue
        kept.append(e)
    entities = kept

    body_records: list[dict[str, Any]] = []
    discrete_parts: list[dict[str, Any]] = []
    supply_tips: list[dict[str, Any]] = []
    ornaments: list[dict[str, Any]] = []
    single_frags: list[dict[str, Any]] = []
    ground_consumed: set[int] = set()

    for e in entities:
        contacts = e["contacts"]
        nc = len(contacts)
        bbox = e["bbox"]
        if nc == 0:
            ornaments.append(e)
            continue
        if nc == 1:
            # Class 1: framed global / hierarchical / port label (encloses text).
            enclosed = None
            holes_e = binary_fill_holes(e["sub"]) & ~e["sub"]
            ex0, ey0, ex1, ey1 = bbox
            for tb in front["text_boxes"]:
                b = tb["box"]
                ix = max(0, min(b[2], bbox[2]) - max(b[0], bbox[0]))
                iy = max(0, min(b[3], bbox[3]) - max(b[1], bbox[1]))
                box_area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                if ix * iy < 0.5 * box_area:
                    continue
                # A real frame encloses the text in a hollow interior; graphics that
                # DBNet mistook for text have no such hole.
                bx0, by0 = max(ex0, b[0]), max(ey0, b[1])
                bx1, by1 = min(ex1, b[2]), min(ey1, b[3])
                if bx1 <= bx0 or by1 <= by0:
                    continue
                hole_box = holes_e[by0 - ey0:by1 - ey0, bx0 - ex0:bx1 - ex0]
                if int(hole_box.sum()) < 0.5 * box_area:
                    continue
                # A label frame encloses actual glyph ink; a switch/diode circle's
                # hollow interior is empty white and must not count as enclosed text.
                ink_inside = int((strong_ink[by0:by1, bx0:bx1] & hole_box).sum())
                if ink_inside < max(4, int(0.05 * box_area)):
                    continue
                # A net name is a word: its text box is line-shaped (long side spans
                # several glyphs). A DBNet false-box on a small circle interior is
                # roughly one-glyph square and must not be treated as a framed label.
                if max(b[2] - b[0], b[3] - b[1]) < 1.15 * ch:
                    continue
                enclosed = tb
                break
            if enclosed is not None:
                t = contacts[0]
                extras["framed_labels"].append({
                    "box": list(enclosed["box"]), "frame": list(bbox),
                    "ends": [[t["x"], t["y"]]], "rotated": bool(enclosed["rotated"]),
                    "group": t["group"], "tip_xy": [t["x"], t["y"]],
                })
                continue
            single_frags.append(e)
            continue
        if nc == 2:
            ta, tb2 = contacts
            dx, dy = abs(ta["x"] - tb2["x"]), abs(ta["y"] - tb2["y"])
            if dy >= dx:
                first, second = sorted(contacts, key=lambda p: p["y"])
                names = ("top", "bottom")
            else:
                first, second = sorted(contacts, key=lambda p: p["x"])
                names = ("left", "right")
            terms = []
            for j, m in enumerate((first, second)):
                pb, cands, rot = _discrete_pin_crops(front, bbox, m["cx"], m["cy"], scale)
                pb2, cands2, rot2 = _discrete_pin_crops(front, bbox, m["x"], m["y"], scale)
                terms.append({"pin": names[j], "role": "physical_end", "xy": [m["x"], m["y"]],
                              "group": m["group"], "evidence": "ws_contact",
                              "pin_box": pb, "pin_box_candidates": cands, "pin_rotated": rot,
                              "pin_box_alt": pb2, "pin_box_alt_candidates": cands2,
                              "pin_alt_rotated": rot2})
            discrete_parts.append({"box": bbox, "center": list(box_center(bbox)),
                                   "category": "discrete_2pin",
                                   "dnp": _is_crossed_dnp(soft_ink, bbox, scale), "terminals": terms})
            continue

        # >=3 contacts: multi-pin body with a true stem-free core box.
        ex0, ey0, ex1, ey1 = bbox
        core_loc = _core_bbox(e["sub"], scale)
        core = [core_loc[0] + ex0, core_loc[1] + ey0, core_loc[2] + ex0, core_loc[3] + ey0]
        stems: list[dict[str, Any]] = []
        for t in contacts:
            px, py = float(t["cx"]), float(t["cy"])
            side = body_edge_side(px, py, core, scale, strong_ink)
            if side is None:
                x, y, u, v = core
                dl, dr = abs(px - x), abs(px - u)
                dt2, db = abs(py - y), abs(py - v)
                side = min((dl, "left"), (dr, "right"), (dt2, "top"), (db, "bottom"))[1]
            x, y, u, v = core
            dist = abs(px - x) if side == "left" else abs(px - u) if side == "right" else abs(py - y) if side == "top" else abs(py - v)
            pin_box, cands, rot = _stem_pin_boxes(front, core, side, px, py, scale)
            stems.append({"side": side, "xy": [float(t["x"]), float(t["y"])], "stem_len": int(round(dist)),
                          "pin_box": pin_box, "pin_box_candidates": cands, "rotated": rot,
                          "wire_group": t["group"], "pin_idx": -1})
        # Unconnected protruding stems keep the pin inventory complete.
        x, y, u, v = core
        max_stem = 1.6 * ch
        thick_max = max(scale.px(4), 2.5 * scale.stroke_w)
        pad_s = int(max_stem) + int(thick_max) + 4
        lx0, ly0 = max(0, x - pad_s), max(0, y - pad_s)
        lx1, ly1 = min(w, u + pad_s), min(h, v + pad_s)
        em = _entity_crop(e, lx0, ly0, lx1, ly1)
        for side in ("left", "right", "top", "bottom"):
            if side in ("left", "right"):
                ex = x if side == "left" else u
                sign = -1 if side == "left" else 1
                span = int(min(max_stem, ex if sign < 0 else w - 1 - ex))
                if span < scale.px(4):
                    continue
                for row in range(max(ly0, y), min(ly1, v)):
                    cols = ex + sign * np.arange(1, span + 1)
                    if not em[row - ly0, cols[0] - lx0]:
                        continue
                    run = 0
                    for c in cols:
                        if em[row - ly0, c - lx0]:
                            run += 1
                        else:
                            break
                    if run < scale.px(4) or run >= len(cols):
                        # A run still inking at the scan-window edge is not a stub end
                        # (it continues outward, typically to a wire-contact tip) -> skip
                        # instead of emitting a truncated phantom stem at the window cut.
                        continue
                    clo, chi = int(cols[:run].min()), int(cols[:run].max()) + 1
                    band = em[max(0, row - ly0 - int(thick_max)):row - ly0 + int(thick_max) + 1, clo - lx0:chi - lx0]
                    if band.sum() > thick_max * run * 1.6:
                        continue
                    tipx, tipy = float(cols[run - 1]), float(row)
                    if any(hypot(tipx - s["xy"][0], tipy - s["xy"][1]) <= 0.6 * ch for s in stems):
                        continue
                    if wire_group_at(tipx, tipy) is not None:
                        continue
                    pin_box, cands, rot = _stem_pin_boxes(front, core, side, tipx, tipy, scale)
                    stems.append({"side": side, "xy": [tipx, tipy], "stem_len": run,
                                  "pin_box": pin_box, "pin_box_candidates": cands, "rotated": rot,
                                  "wire_group": None, "pin_idx": -1})
            else:
                ey = y if side == "top" else v
                sign = -1 if side == "top" else 1
                span = int(min(max_stem, ey if sign < 0 else h - 1 - ey))
                if span < scale.px(4):
                    continue
                for col in range(max(lx0, x), min(lx1, u)):
                    rows = ey + sign * np.arange(1, span + 1)
                    if not em[rows[0] - ly0, col - lx0]:
                        continue
                    run = 0
                    for r in rows:
                        if em[r - ly0, col - lx0]:
                            run += 1
                        else:
                            break
                    if run < scale.px(4) or run >= len(rows):
                        continue
                    rlo, rhi = int(rows[:run].min()), int(rows[:run].max()) + 1
                    band = em[rlo - ly0:rhi - ly0, max(0, col - lx0 - int(thick_max)):col - lx0 + int(thick_max) + 1]
                    if band.sum() > thick_max * run * 1.6:
                        continue
                    tipx, tipy = float(col), float(rows[run - 1])
                    if any(hypot(tipx - s["xy"][0], tipy - s["xy"][1]) <= 0.6 * ch for s in stems):
                        continue
                    if wire_group_at(tipx, tipy) is not None:
                        continue
                    pin_box, cands, rot = _stem_pin_boxes(front, core, side, tipx, tipy, scale)
                    stems.append({"side": side, "xy": [tipx, tipy], "stem_len": run,
                                  "pin_box": pin_box, "pin_box_candidates": cands, "rotated": rot,
                                  "wire_group": None, "pin_idx": -1})
        body_records.append({"box": core, "center": list(box_center(core)), "stems": stems})

    # Pair split 2-plate discretes: two 1-contact fragments facing across a small gap.
    def frag_axis(e: dict[str, Any]) -> tuple[int, int]:
        t = e["contacts"][0]
        dx, dy = e["center"][0] - t["x"], e["center"][1] - t["y"]
        return (1 if dx >= 0 else -1, 0) if abs(dx) >= abs(dy) else (0, 1 if dy >= 0 else -1)

    pair_cands = []
    for i in range(len(single_frags)):
        ei = single_frags[i]
        ui = frag_axis(ei)
        bi = ei["bbox"]
        for j in range(i + 1, len(single_frags)):
            ej = single_frags[j]
            uj = frag_axis(ej)
            if ui != (-uj[0], -uj[1]):
                continue
            bj = ej["bbox"]
            ti, tj = ei["contacts"][0], ej["contacts"][0]
            if ui[0] != 0:  # horizontal pair
                left, right = (ei, ej) if ei["center"][0] < ej["center"][0] else (ej, ei)
                lb, rb = left["bbox"], right["bbox"]
                gap = rb[0] - lb[2]
                across = abs(ti["y"] - tj["y"])
                plate_len = min(lb[3] - lb[1], rb[3] - rb[1])
                corridor = [lb[2], min(lb[1], rb[1]) - r_touch, rb[0], max(lb[3], rb[3]) + r_touch]
            else:
                left, right = (ei, ej) if ei["center"][1] < ej["center"][1] else (ej, ei)
                lb, rb = left["bbox"], right["bbox"]
                gap = rb[1] - lb[3]
                across = abs(ti["x"] - tj["x"])
                plate_len = min(lb[2] - lb[0], rb[2] - rb[0])
                corridor = [min(lb[0], rb[0]) - r_touch, lb[3], max(lb[2], rb[2]) + r_touch, rb[1]]
            if gap < -2 or gap > min(2.2 * ch, max(0.85 * ch, 1.2 * plate_len)):
                tight = False
            else:
                tight = True
            if across > 0.35 * ch:
                tight = False
            cx0, cy0 = max(0, int(corridor[0])), max(0, int(corridor[1]))
            cx1, cy1 = min(w, int(corridor[2])), min(h, int(corridor[3]))
            wcor = wmask[cy0:cy1, cx0:cx1].astype(bool) if cx1 > cx0 and cy1 > cy0 else None
            if tight:
                if wcor is not None and wcor.any():
                    continue
                pair_cands.append((gap + 2.0 * across, i, j))
                continue
            # Broader facing-fragment path (bent stems, e.g. push switches): bbox gap
            # bounded by fragment size, transverse bbox overlap, distinct nets, and no
            # wire in the gap touching BOTH fragments (that would be two parts in series).
            maxdim_i = max(bi[2] - bi[0], bi[3] - bi[1])
            maxdim_j = max(bj[2] - bj[0], bj[3] - bj[1])
            if gap < -2 or gap > min(2.6 * ch, 1.2 * min(maxdim_i, maxdim_j)):
                continue
            if ui[0] != 0:
                ov_t = min(bi[3], bj[3]) - max(bi[1], bj[1])
                off_t = abs((bi[1] + bi[3]) / 2.0 - (bj[1] + bj[3]) / 2.0)
            else:
                ov_t = min(bi[2], bj[2]) - max(bi[0], bj[0])
                off_t = abs((bi[0] + bi[2]) / 2.0 - (bj[0] + bj[2]) / 2.0)
            if ov_t <= 0 and off_t > 0.5 * ch:
                continue
            if ti["group"] == tj["group"]:
                continue
            if wcor is not None and wcor.any():
                ri = cv2.dilate(_entity_crop(ei, cx0, cy0, cx1, cy1).astype(np.uint8), np.ones((kt, kt), np.uint8)) > 0
                rj = cv2.dilate(_entity_crop(ej, cx0, cy0, cx1, cy1).astype(np.uint8), np.ones((kt, kt), np.uint8)) > 0
                if (wcor & ri).any() and (wcor & rj).any():
                    continue
            pair_cands.append((gap + 2.0 * off_t + 0.5 * ch, i, j))
    pair_cands.sort()
    used_frag: set[int] = set()
    best_for: dict[int, tuple[float, int]] = {}
    for cost, i, j in pair_cands:
        if i not in best_for or cost < best_for[i][0]:
            best_for[i] = (cost, j)
        if j not in best_for or cost < best_for[j][0]:
            best_for[j] = (cost, i)
    for cost, i, j in pair_cands:
        if i in used_frag or j in used_frag:
            continue
        if best_for.get(i, (1e9, -1))[1] != j or best_for.get(j, (1e9, -1))[1] != i:
            continue
        used_frag.add(i)
        used_frag.add(j)
        ei, ej = single_frags[i], single_frags[j]
        ti, tj = ei["contacts"][0], ej["contacts"][0]
        bbox = [min(ei["bbox"][0], ej["bbox"][0]), min(ei["bbox"][1], ej["bbox"][1]),
                max(ei["bbox"][2], ej["bbox"][2]), max(ei["bbox"][3], ej["bbox"][3])]
        if abs(ti["x"] - tj["x"]) >= abs(ti["y"] - tj["y"]):
            first, second = sorted((ti, tj), key=lambda p: p["x"])
            names = ("left", "right")
        else:
            first, second = sorted((ti, tj), key=lambda p: p["y"])
            names = ("top", "bottom")
        terms = []
        for k2, m in enumerate((first, second)):
            pb, cands, rot = _discrete_pin_crops(front, bbox, m["cx"], m["cy"], scale)
            pb2, cands2, rot2 = _discrete_pin_crops(front, bbox, m["x"], m["y"], scale)
            terms.append({"pin": names[k2], "role": "physical_end", "xy": [m["x"], m["y"]],
                          "group": m["group"], "evidence": "split_pair",
                          "pin_box": pb, "pin_box_candidates": cands, "pin_rotated": rot,
                          "pin_box_alt": pb2, "pin_box_alt_candidates": cands2,
                          "pin_alt_rotated": rot2})
        discrete_parts.append({"box": bbox, "center": list(box_center(bbox)),
                               "category": "discrete_2pin",
                               "dnp": _is_crossed_dnp(soft_ink, bbox, scale), "terminals": terms})

    # Unpaired 1-contact fragments -> power/ground symbols (Class 2) or 1-pin entities.
    for i, e in enumerate(single_frags):
        if i in used_frag:
            continue
        t = e["contacts"][0]
        ex0, ey0, ex1, ey1 = e["bbox"]
        gnet = _ground_symbol_net(e["sub"], [0, 0, ex1 - ex0, ey1 - ey0], (t["x"] - ex0, t["y"] - ey0), ch)
        sbox = e["bbox"]
        if gnet is None:
            gnet, consumed = _ground_stack_net(e, (t["x"], t["y"]), entities, ch)
            if gnet is not None:
                for ce in consumed:
                    ground_consumed.add(id(ce))
                xs = [ce["bbox"][0] for ce in consumed]
                ys = [ce["bbox"][1] for ce in consumed]
                xe = [ce["bbox"][2] for ce in consumed]
                ye = [ce["bbox"][3] for ce in consumed]
                sbox = [min(xs), min(ys), max(xe), max(ye)]
        supply_tips.append({"x": t["x"], "y": t["y"], "dir": t["dir"],
                            "group": t["group"], "symbol_box": sbox,
                            "symbol_net": gnet})

    # Symbol-only ground drawn as disconnected bars with no detected wire contact:
    # recognize the bar stack among ornaments and attach it to the nearest wire group.
    for e in list(ornaments):
        if id(e) in ground_consumed:
            continue
        bb = e["bbox"]
        W, H = bb[2] - bb[0], bb[3] - bb[1]
        if not (0.4 * ch <= W <= 2.4 * ch and H <= 0.9 * ch and W >= 1.1 * H):
            continue
        pcx, pcy = (bb[0] + bb[2]) / 2.0, float(bb[1])
        gnet, consumed = _ground_stack_net(e, (pcx, pcy), entities, ch)
        if gnet is None:
            continue
        xs = [ce["bbox"][0] for ce in consumed]
        ys = [ce["bbox"][1] for ce in consumed]
        xe = [ce["bbox"][2] for ce in consumed]
        ye = [ce["bbox"][3] for ce in consumed]
        ubb = [min(xs), min(ys), max(xe), max(ye)]
        grp = wire_group_at(pcx, pcy)
        if grp is None and tree is not None:
            d, idx = tree.query([pcx, pcy])
            if d <= 1.5 * ch:
                grp = int(pgroups[idx])
        if grp is None:
            continue
        # Never let an ornament-only ground symbol bind inside a dense connector pin row.
        dense_row = False
        for brec in body_records:
            if len(brec.get("stems", [])) < 4:
                continue
            bx, by, bu, bv = brec["box"]
            if not (bx - ch <= pcx <= bu + ch and by - ch <= pcy <= bv + ch):
                continue
            near = sum(1 for st in brec["stems"]
                       if hypot(pcx - st["xy"][0], pcy - st["xy"][1]) <= 2.0 * ch)
            if near >= 3:
                dense_row = True
                break
        if dense_row:
            continue
        for ce in consumed:
            ground_consumed.add(id(ce))
        supply_tips.append({"x": pcx, "y": pcy, "dir": (0.0, 1.0), "group": grp,
                            "symbol_box": ubb, "symbol_net": gnet})

    # Absorb floating 0-contact ornaments (diode arrows, circles, polarity marks).
    all_parts_boxes = [b["box"] for b in body_records] + [d["box"] for d in discrete_parts]
    for e in ornaments:
        if id(e) in ground_consumed:
            continue
        bb = e["bbox"]
        if any(tb["box"][0] - 2 <= bb[0] and tb["box"][2] + 2 >= bb[2]
               and tb["box"][1] - 2 <= bb[1] and tb["box"][3] + 2 >= bb[3]
               for tb in front["text_boxes"]):
            continue
        best = None
        best_d = 0.40 * ch
        for pi, pb in enumerate(all_parts_boxes):
            dx = max(0.0, pb[0] - bb[2], bb[0] - pb[2])
            dy = max(0.0, pb[1] - bb[3], bb[1] - pb[3])
            d = hypot(dx, dy)
            if d <= best_d:
                best_d, best = d, pi
        if best is not None:
            pb = all_parts_boxes[best]
            pb[0] = min(pb[0], bb[0])
            pb[1] = min(pb[1], bb[1])
            pb[2] = max(pb[2], bb[2])
            pb[3] = max(pb[3], bb[3])

    return body_records, discrete_parts, supply_tips, extras
