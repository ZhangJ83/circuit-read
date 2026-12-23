"""Unsupervised chromaticity layer segmentation (cross-EDA, EXACT hue-invariant).

EDA color schematics (KiCad / Altium / OrCAD / EasyEDA / Eagle) use 2-4 distinct ink
colors. Hardcoding "green=wire / red=pin / cyan=text" is overfitting and forbidden.
Instead:

  1. The outer sheet border / title block (inner_bounds) is masked out BEFORE any
     color clustering so frame ink never pollutes the palette.
  2. Achromatic dark ink (low HSV saturation, or very dark pixels) is separated into
     an explicit achromatic layer BEFORE chromatic clustering.
  3. Chromatic foreground pixels are clustered on the HSV hue UNIT CIRCLE
     (x=cos(2*pi*H/180), y=sin(2*pi*H/180)). Euclidean distance on the unit circle is
     an exact rigid isometry under arbitrary HSV hue rotation H'=(H+dH) mod 180, so
     the partition is provably hue-invariant (unlike CIELAB a*b*, which is nonlinear
     under HSV rotation).
  4. k is chosen by circular-histogram peak finding (deterministic init sorted by
     cluster WEIGHT, never hue angle), refined by k-means on the circle; centroids
     closer than 22 degrees are merged and tiny clusters (<0.3% of chromatic ink)
     are dropped.
  5. Layer roles (wire / text / symbol) are assigned PURELY from color-blind geometry
     statistics. The achromatic layer participates in the same scoring, so black
     wires / black text / black symbols are handled identically.

Monochrome / grayscale pages auto-degenerate to the grayscale + neural path (k=1).

Generality contract: zero hardcoded hue angles, zero fixed RGB thresholds, zero KiCad
library, zero model/drawing IDs.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image


def _inner_mask(shape: tuple[int, int], inner_bounds: tuple[int, int, int, int]) -> np.ndarray:
    h, w = shape
    ix0, iy0, ix1, iy1 = inner_bounds
    m = np.zeros((h, w), dtype=bool)
    m[iy0:iy1, ix0:ix1] = True
    return m


def _circular_peak_centers(hue_vals: np.ndarray, kmax: int = 5) -> np.ndarray:
    """Deterministic k-means init from circular hue-histogram peaks sorted by weight.

    hue_vals are OpenCV H units in [0,180). Peaks are found on a circularly smoothed
    90-bin histogram (2 H-units = 4 real degrees per bin). Sorting by weight (not hue
    angle) makes the initialization rotate rigidly with the palette.
    """
    bins = 90
    hist, _ = np.histogram(hue_vals, bins=bins, range=(0.0, 180.0))
    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    kern /= kern.sum()
    padded = np.concatenate([hist[-2:], hist, hist[:2]])
    sm = np.convolve(padded, kern, mode="same")[2:-2]
    thr = max(4.0, 0.03 * float(sm.max()))
    peaks: list[tuple[float, int]] = []
    for i in range(bins):
        if sm[i] > thr and sm[i] >= sm[(i - 1) % bins] and sm[i] >= sm[(i + 1) % bins]:
            peaks.append((float(sm[i]), i))
    peaks.sort(key=lambda t: (-t[0], t[1]))
    kept: list[int] = []
    for _, i in peaks:
        if all(min(abs(i - j), bins - abs(i - j)) >= 4 for j in kept):
            kept.append(i)
        if len(kept) >= kmax:
            break
    if not kept:
        kept = [int(np.argmax(sm))]
    theta = 2.0 * np.pi * (np.asarray(kept, dtype=np.float64) * 2.0 + 1.0) / 180.0
    return np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)


def _cluster_hue_circle(hue_vals: np.ndarray, kmax: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Cluster hue values on the unit circle. Returns (labels, final_centroids).

    Exact rigid isometry under hue rotation: rotating every hue by dH rotates every
    point and every histogram peak by the same angle, so weights, peak order, k-means
    iterations and the final partition are identical up to the rotation.
    """
    from sklearn.cluster import KMeans

    theta = 2.0 * np.pi * hue_vals.astype(np.float64) / 180.0
    pts = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    init = _circular_peak_centers(hue_vals, kmax=kmax)
    k = len(init)
    if k == 1 or len(pts) < 40:
        return np.zeros(len(pts), dtype=np.int32), init
    km = KMeans(n_clusters=k, init=init, n_init=1, random_state=0).fit(pts)
    centers = km.cluster_centers_.astype(np.float64)
    labels = km.labels_.astype(np.int32)
    weights = np.bincount(labels, minlength=k).astype(np.float64)
    ang = np.arctan2(centers[:, 1], centers[:, 0])  # radians, real hue circle
    merge_thr = np.deg2rad(22.0)
    order = np.argsort(-weights)  # deterministic by weight, never by hue angle
    kept: list[int] = []
    for c in order:
        if weights[c] < 0.003 * len(pts):
            continue
        if all(abs((ang[c] - ang[j] + np.pi) % (2 * np.pi) - np.pi) >= merge_thr for j in kept):
            kept.append(c)
    if not kept:
        kept = [int(order[0])]
    final = centers[kept]
    final /= np.maximum(np.linalg.norm(final, axis=1, keepdims=True), 1e-9)
    # Reassign every pixel to the nearest surviving centroid (rigid, deterministic).
    d = ((pts[:, None, :] - final[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1).astype(np.int32), final.astype(np.float32)


def _cc_stats(mask: np.ndarray, merge_r: int) -> tuple[int, np.ndarray, np.ndarray]:
    k = 2 * merge_r + 1
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    return n, lbl, stats


def _block_max(mask: np.ndarray, ds: int) -> np.ndarray:
    h, w = mask.shape
    hh, ww = (h // ds) * ds, (w // ds) * ds
    m = mask[:hh, :ww].astype(np.uint8)
    return m.reshape(hh // ds, ds, ww // ds, ds).max(axis=(1, 3)).astype(bool)


def _structural_metrics(wmask: np.ndarray, smask: np.ndarray, scale, shape, inner_bounds) -> dict[str, Any]:
    """Color-blind, hue-invariant well-formedness of a (W=c, S=rest) role assignment.

    True wire W bridges many compact symbol components S; an inverted assignment puts a
    spanning wire web into S (anti-flood) and yields ~0 clean contacting S entities.
    The sheet border frame (a thin rectangle hugging all four inner edges) is stripped
    before the anti-flood span test so a framed page is never mistaken for a flooded web.
    Computed on a block-downsampled mask (span/area ratios are scale-invariant) so the
    score is fast and light even on very high-DPI sheets.
    """
    h, w = shape
    ds = max(1, int(max(h, w) // 700))
    if ds > 1:
        wmask = _block_max(wmask, ds)
        smask = _block_max(smask, ds)
    h, w = smask.shape
    ix0, iy0, ix1, iy1 = (int(v // ds) for v in inner_bounds)
    iw, ih = max(1, ix1 - ix0), max(1, iy1 - iy0)
    ch = scale.char_h / ds
    sw = scale.stroke_w / ds
    merge_r = max(1, int(round(0.45 * sw)))
    min_area = max(2, int(round(sw * 3)))
    ns, slbl, sstats = _cc_stats(smask, merge_r)
    comps = []
    max_span = 0.0
    big_area = 0
    total_s = 0
    for i in range(1, ns):
        x, y, bw, bh, area = sstats[i].tolist()
        if area < min_area:
            continue
        raw = int((smask & (slbl == i)).sum())
        if raw < min_area:
            continue
        total_s += raw
        hugs = (x <= ix0 + 2 * ch and y <= iy0 + 2 * ch
                and x + bw >= ix1 - 2 * ch and y + bh >= iy1 - 2 * ch)
        if hugs and raw < 0.08 * bw * bh:
            continue
        if bw > 0.9 * iw or bh > 0.9 * ih:
            max_span = max(max_span, max(bw, bh) / max(w, h))
            big_area = max(big_area, raw)
            continue
        comps.append((i, x, y, bw, bh))
        max_span = max(max_span, max(bw, bh) / max(w, h))
        big_area = max(big_area, raw)
    if not comps:
        return {"n_contact": 0, "n_bridge": 0, "n_S": 0, "max_span": round(max_span, 3),
                "big_frac": round(big_area / max(1, total_s), 3)}
    r = max(1, int(round(sw)) + 1)
    k = 2 * r + 1
    wd = cv2.dilate(wmask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    kept = {c[0] for c in comps}
    n_contact = 0
    for (i, x, y, bw, bh) in comps:
        if (wd[y:y + bh, x:x + bw] & (slbl[y:y + bh, x:x + bw] == i)).any():
            n_contact += 1
    nw, wlbl, wstats = _cc_stats(wmask, 0)
    n_bridge = 0
    for i in range(1, nw):
        x, y, bw, bh, area = wstats[i].tolist()
        if area < min_area:
            continue
        sub = slbl[y:y + bh, x:x + bw][wd[y:y + bh, x:x + bw] & (wlbl[y:y + bh, x:x + bw] == i)]
        touched = {int(v) for v in np.unique(sub) if v > 0} & kept
        if len(touched) >= 2:
            n_bridge += 1
    return {"n_contact": n_contact, "n_bridge": n_bridge, "n_S": len(comps),
            "max_span": round(max_span, 3), "big_frac": round(big_area / max(1, total_s), 3)}


def _own_span(mask: np.ndarray, scale, shape) -> tuple[float, float]:
    h, w = shape
    ds = max(1, int(max(h, w) // 700))
    if ds > 1:
        mask = _block_max(mask, ds)
    h, w = mask.shape
    n, lbl, stats = _cc_stats(mask, max(1, int(round(0.45 * scale.stroke_w / ds))))
    if n <= 1:
        return 0.0, 0.0
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, bw, bh, area = stats[i].tolist()
    total = int(mask.sum()) or 1
    return max(bw, bh) / max(w, h), int((mask & (lbl == i)).sum()) / total


def _wire_glyph_carve(mask: np.ndarray, text_boxes: list[dict[str, Any]], scale) -> np.ndarray:
    """Two-stage glyph carving for a text-contaminated wire layer (hue-invariant).

    Stage 1: disconnected compact components majority-covered by padded DBNet boxes
    are glyphs, not wires. Stage 2: glyphs fused with a wire into one large component
    are carved INSIDE each padded DBNet box, except pixels belonging to straight H/V
    runs that extend well outside the box (true wire continuations). Outside DBNet
    boxes not a single wire pixel is touched, so short stubs / 45-degree wires survive.
    """
    ch = scale.char_h
    h, w = mask.shape
    pad = max(2, int(round(0.12 * ch)))
    tb_pad = np.zeros((h, w), dtype=bool)
    boxes: list[tuple[int, int, int, int]] = []
    for tb in text_boxes:
        x0, y0, x1, y1 = tb["box"]
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        tb_pad[y0:y1, x0:x1] = True
        boxes.append((x0, y0, x1, y1))
    carve = np.zeros_like(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 6:
            continue
        if max(bw, bh) > 2.4 * ch or min(bw, bh) > 1.8 * ch:
            continue
        comp = labels[y:y + bh, x:x + bw] == i
        vote = float(tb_pad[y:y + bh, x:x + bw][comp].sum()) / max(1, int(comp.sum()))
        if vote >= 0.45:
            carve[y:y + bh, x:x + bw] |= comp
    # Stage 2: directional opening finds long straight strokes; a stroke is a wire
    # continuation only if it reaches >= 0.6*char_h beyond the box it passes through.
    run_len = max(3, int(round(1.2 * ch)))
    mu8 = mask.astype(np.uint8)
    straight = (cv2.morphologyEx(mu8, cv2.MORPH_OPEN, np.ones((1, run_len), np.uint8))
                | cv2.morphologyEx(mu8, cv2.MORPH_OPEN, np.ones((run_len, 1), np.uint8))).astype(bool)
    ns, slbl, sstats, _ = cv2.connectedComponentsWithStats(straight.astype(np.uint8), connectivity=8)
    ext = 0.6 * ch
    keep = np.zeros_like(mask)
    for (x0, y0, x1, y1) in boxes:
        sub = slbl[y0:y1, x0:x1]
        for cid in np.unique(sub):
            if cid == 0:
                continue
            sx, sy, sw, sh, _ = sstats[cid]
            if sx < x0 - ext or sx + sw > x1 + ext or sy < y0 - ext or sy + sh > y1 + ext:
                keep[y0:y1, x0:x1] |= sub == cid
    carve |= mask & tb_pad & ~keep
    return carve


def _glyph_carve(mask: np.ndarray, tb_dil: np.ndarray, scale,
                 wire_dil: np.ndarray | None = None) -> np.ndarray:
    """Component-level vote: carve glyph-sized components majority-covered by DBNet boxes.

    A whole connected component is either carved or kept, so box-edge flicker under
    hue rotation cannot split pixels between roles. Large shapes (bodies, stems) and
    any component physically touching a wire (switches, passives, terminals) are NEVER
    carved as text glyphs.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    ch = scale.char_h
    carve = np.zeros_like(mask)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 6:
            continue
        horiz = 0.3 * ch <= bh <= 1.45 * ch and bw <= 3.2 * ch
        vert = 0.3 * ch <= bw <= 1.45 * ch and bh <= 3.2 * ch
        if not (horiz or vert):
            continue
        comp = labels[y:y + bh, x:x + bw] == i
        if wire_dil is not None and (wire_dil[y:y + bh, x:x + bw] & comp).any():
            continue
        vote = float(tb_dil[y:y + bh, x:x + bw][comp].sum()) / max(1, int(comp.sum()))
        if vote >= 0.5:
            carve[y:y + bh, x:x + bw] |= comp
    return carve


def segment_layers(
    image: Image.Image,
    strong_ink: np.ndarray,
    scale,
    text_boxes: list[dict[str, Any]] | None = None,
    prob: np.ndarray | None = None,
    step: int = 4,
) -> dict[str, Any]:
    """Unsupervised hue-circle segmentation + geometric role assignment.

    Returns {is_multicolor, k, layers:[{mask, role, ...}], wire_mask, text_mask,
    symbol_mask, achromatic_mask}. For monochrome pages k=1 and the single layer
    carries all ink with role 'mixed' (pipeline uses the grayscale path).
    """
    try:
        from .monochrome_front import detect_sheet_inner_bounds
    except ImportError:
        from monochrome_front import detect_sheet_inner_bounds

    rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ink = strong_ink.astype(bool)
    h, w = ink.shape
    # Hue-invariant ink: HSV S/V are preserved exactly under hue rotation, unlike
    # luminance (whose response shifts when wire/symbol hues change). Achromatic dark
    # ink uses V (= gray for neutral pixels); chromatic ink is any saturated non-white
    # stroke. The sheet frame is masked out BEFORE clustering.
    bg_v = float(np.percentile(val[::4, ::4], 88))
    achro = ((sat <= 28) & (val < bg_v - 35.0)) | (val <= 35)
    chrom = (sat > 28) & (val > 35) & (val < bg_v - 5.0)
    ink_all = (achro | chrom).astype(np.uint8)
    inner_bounds = detect_sheet_inner_bounds(ink_all, scale)
    inner = _inner_mask(ink.shape, inner_bounds)
    ink_in = (achro | chrom) & inner
    n_in = int(ink_in.sum())
    result: dict[str, Any] = {"is_multicolor": False, "k": 1, "layers": [],
                              "wire_mask": ink, "text_mask": np.zeros_like(ink),
                              "symbol_mask": np.zeros_like(ink),
                              "achromatic_mask": np.zeros_like(ink),
                              "chromatic_fraction": 0.0}
    if n_in == 0:
        result["layers"] = [{"mask": ink, "role": "mixed"}]
        return result

    # Achromatic dark ink was separated above, BEFORE chromatic clustering.
    achro = achro & inner
    chrom = chrom & inner
    frac = float(chrom.sum()) / n_in
    result["chromatic_fraction"] = frac
    if frac < 0.18 or int(chrom.sum()) < 40:
        result["layers"] = [{"mask": ink, "role": "mixed"}]
        return result

    ys, xs = np.where(chrom)
    labels_flat, centroids = _cluster_hue_circle(hue[ys, xs].astype(np.float64))
    k = len(centroids)
    label_map = np.full((h, w), -1, dtype=np.int32)
    label_map[ys, xs] = labels_flat

    # Geometric statistics per layer (no hue / RGB used). Achromatic layer is a
    # first-class candidate so black wires/text/symbols get the same treatment.
    min_line = max(20, int(round(12.0 * scale.stroke_w)))
    text_mask_acc = np.zeros_like(ink)
    if text_boxes:
        for tb in text_boxes:
            x0, y0, x1, y1 = tb["box"]
            text_mask_acc[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True

    layers: list[dict[str, Any]] = []

    # Sheet furniture (full-span edge frame bands + edge-anchored title-block rectangles)
    # is neither wire nor symbol ink. Its long straight runs would otherwise inflate a
    # symbol/logo layer's line_frac above the true wire layer (18234). Score roles on the
    # furniture-stripped ink; the same furniture is stripped by layer_topology._entities.
    ch_h = scale.char_h
    band = int(round(2.5 * ch_h))
    my, mx = int(0.08 * h), int(0.08 * w)
    row_cov = ink.mean(axis=1)
    col_cov = ink.mean(axis=0)
    edge_furn = np.zeros_like(ink)
    for r in (list(np.flatnonzero(row_cov[:my] > 0.7))
              + list(np.flatnonzero(row_cov[h - my:] > 0.7) + h - my)):
        edge_furn[max(0, r - band):min(h, r + band + 1), :] = True
    for c in (list(np.flatnonzero(col_cov[:mx] > 0.7))
              + list(np.flatnonzero(col_cov[w - mx:] > 0.7) + w - mx)):
        edge_furn[:, max(0, c - band):min(w, c + band + 1)] = True
    ix0, iy0, ix1, iy1 = inner_bounds

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        furn = edge_furn.copy()
        # Strip full-span edge bands BEFORE the contour wipe (same order as
        # layer_topology._entities): the outer frame ring's bounding rect is the whole
        # page, so wiping it on the raw mask would erase every symbol sharing the
        # frame's hue and mislabel the layer score_n==0 -> decorative.
        stripped = (mask & ~edge_furn).astype(np.uint8)
        cnts, _ = cv2.findContours(stripped, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw * bh > (8 * ch_h) ** 2 and bw > 4 * ch_h and bh > 3 * ch_h and (
                    x + bw >= ix1 - 4 * ch_h or y + bh >= iy1 - 4 * ch_h
                    or x <= ix0 + 4 * ch_h or y <= iy0 + 4 * ch_h):
                furn[y:y + bh, x:x + bw] = True
        score = mask & ~furn
        ns = int(score.sum())
        mu8 = score.astype(np.uint8)
        h_open = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, np.ones((1, min_line), np.uint8))
        v_open = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, np.ones((min_line, 1), np.uint8))
        lines = (h_open | v_open).astype(bool)
        # A directional opening keeps 100% of every large SOLID filled blob (IC fills,
        # logos, borders), inflating their line_frac. Opening with a square kernel wider
        # than any stroke isolates that solid fill; true wires are thin-line only.
        thick_t = max(7, int(round(3.5 * scale.stroke_w)))
        thick = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, np.ones((thick_t, thick_t), np.uint8)) > 0
        line_frac = float((lines & ~thick)[score].mean()) if ns else 0.0
        fill_frac = float(thick[score].mean()) if ns else 0.0
        text_frac = float((mask & text_mask_acc).sum()) / n
        nonline = mask & ~lines & ~text_mask_acc
        symbol_frac = float(nonline.sum()) / n
        wire_prob = -1.0
        if prob is not None:
            yy, xx = np.where(mask)
            gy = np.clip((yy / step).astype(int), 0, prob.shape[1] - 1)
            gx = np.clip((xx / step).astype(int), 0, prob.shape[2] - 1)
            wire_prob = float(prob[4, gy, gx].mean())
        return {"mask": mask, "role": "pending", "n": n, "score_n": ns, "line_frac": line_frac,
                "fill_frac": fill_frac, "text_frac": text_frac, "symbol_frac": symbol_frac,
                "wire_prob": wire_prob}

    for c in range(k):
        mask = label_map == c
        if int(mask.sum()) < max(20, int(0.003 * n_in)):
            continue
        layers.append(_stats(mask))
    if int(achro.sum()) >= max(20, int(0.01 * n_in)):
        layers.append(_stats(achro))

    if len(layers) < 2:
        result["layers"] = [{"mask": ink, "role": "mixed"}]
        return result

    # Text roles first (pure DBNet-overlap geometry, hue-invariant).
    for L in layers:
        if L["text_frac"] > 0.6:
            L["role"] = "text"
    if not any(L["role"] == "text" for L in layers):
        tl = max(layers, key=lambda L: L["text_frac"])
        if tl["text_frac"] > 0.05:
            tl["role"] = "text"

    # Pure solid-fill layers (decorative backgrounds / bodies / logos) are neither wire
    # nor symbol outlines: exclude them BEFORE selection so they never become wire_layer
    # and never flood symbol_mask. A layer whose ink is entirely sheet furniture
    # (score_n == 0) is likewise decorative.
    for L in layers:
        if L["role"] == "pending" and (
                L["score_n"] == 0
                or (L["fill_frac"] > 0.70 and L["line_frac"] < 0.20)):
            L["role"] = "decorative"

    struct = [L for L in layers if L["role"] not in ("text", "decorative")]
    n_dbnet = len(text_boxes) if text_boxes else 0
    if not struct:
        result["layers"] = [{"mask": ink, "role": "mixed"}]
        return result

    for L in struct:
        sp, bf = _own_span(L["mask"], scale, ink.shape)
        L["_span"], L["_bigfrac"] = sp, bf

    def _union(ls):
        m = np.zeros_like(ink)
        for L in ls:
            m |= L["mask"]
        return m

    # PRIMARY (v8-compatible): wire = max line_frac. Healthy pages keep this choice exactly,
    # so component / pin / contact geometry is unchanged on pages that already worked.
    primary = max(struct, key=lambda L: L["line_frac"])
    primary_S = [L for L in struct if L is not primary]

    # Rescue is gated on the ACTUAL entity yield, not on structural-metric spans: those
    # metrics strip page-spanning furniture, so a flooded symbol set can still look healthy
    # (max_span small) while _entities() wipes to zero. The gate only runs when a spanning
    # layer sits in the symbol set (potential flood); pages whose symbols are all compact
    # skip it entirely and keep the v8 primary with zero cost and zero regression risk.
    def _ent_count(ls):
        try:
            from .layer_topology import _entities
        except ImportError:
            from layer_topology import _entities
        front = {"inner_bounds": inner_bounds, "strong_ink": strong_ink,
                 "bodies": [], "framed_labels": [], "text_boxes": text_boxes or []}
        return int(_entities(_union(ls), front, scale, count_only=True))

    deco: set[int] = set()
    best, wire_layers = primary, [primary]
    if any(L["_span"] > 0.55 for L in primary_S):
        p_ent = _ent_count(primary_S)
        if p_ent < 2:
            # Primary wire choice collapsed the symbol set. Exclude spanning solid-fill
            # decorative layers (title-block / border web that contacts few symbols) and
            # re-select the wire by topological self-consistency (contacting-symbol count).
            # Exclude page-spanning SOLID-FILL layers (title-block / border web). A real
            # wire web is thin-line (low solid-fill bigfrac); a decorative flood is solid
            # (bigfrac > 0.45). Contact count is unreliable here because a spanning web
            # overlaps everything, so the solid-fill ratio is the discriminator. This branch
            # only runs on collapsed pages (p_ent < 2); healthy pages keep the v8 primary.
            cand_deco: set[int] = set()
            for L in primary_S:
                if L["_span"] > 0.55 and L["_bigfrac"] > 0.45:
                    cand_deco.add(id(L))
            cands = [L for L in struct if id(L) not in cand_deco] or struct
            # Rescue candidate guard: only a genuine thin-line wire layer may be promoted
            # to wire. Thick-logo / text-heavy symbol layers must NEVER displace a clean
            # wire layer (that inversion collapsed sensor / 18234 in v9).
            wire_cands = [L for L in cands
                          if L["fill_frac"] <= 0.25 and L["text_frac"] <= 0.45
                          and L["line_frac"] >= 0.45]
            rbest = None
            rkey = (-1e9, -1e9)
            for L in wire_cands:
                m = _structural_metrics(L["mask"], _union([x for x in cands if x is not L]),
                                        scale, ink.shape, inner_bounds)
                L["_m"] = m
                flood = m["max_span"] > 0.55 or m["big_frac"] > 0.35
                key = (m["n_contact"] - (1000.0 if flood else 0.0), float(m["n_bridge"]))
                if key > rkey:
                    rkey, rbest = key, L
            if rbest is not None:
                r_ent = _ent_count([L for L in cands if L is not rbest])
                # Adopt the rescue only when it recovers MORE entities than the primary
                # AND yields a genuinely healthy symbol set (>= 2 entities). A rescue that
                # leaves the symbol set collapsed is an inversion, not a recovery.
                if r_ent > p_ent and r_ent >= 2:
                    deco = cand_deco
                    best = rbest
                    wire_layers = [rbest]
                    for L in cands:
                        if L is rbest:
                            continue
                        m = L.get("_m", {})
                        if L["_span"] > 0.55 and L["_bigfrac"] > 0.45 and m.get("n_contact", 0) >= 20 and m.get("n_bridge", 0) >= 5:
                            wire_layers.append(L)

    for L in layers:
        if L["role"] in ("text", "decorative"):
            continue
        if any(L is wl for wl in wire_layers):
            L["role"] = "wire"
        elif id(L) in deco:
            L["role"] = "decorative"
        else:
            L["role"] = "symbol"

    wire_mask = np.zeros_like(ink)
    text_mask = np.zeros_like(ink)
    symbol_mask = np.zeros_like(ink)
    for L in layers:
        if L["role"] == "wire":
            wire_mask |= L["mask"]
        elif L["role"] == "text":
            text_mask |= L["mask"]
        elif L["role"] == "decorative":
            continue
        else:
            symbol_mask |= L["mask"]

    # Mixed structural layer carrying both glyphs and shapes: carve glyph-like small
    # components by COMPONENT-LEVEL vote (stable under hue rotation, unlike per-pixel
    # DBNet-box masking which flickers at box edges). Never cuts unboxed stems.
    # A text-contaminated WIRE layer additionally gets two-stage carving (disconnected
    # compact glyphs + in-box glyph removal preserving straight wire continuations).
    if text_boxes:
        tb_dil = cv2.dilate(text_mask_acc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        rw = max(2, int(round(scale.stroke_w)))
        kw = 2 * rw + 1
        wire_dil = cv2.dilate(wire_mask.astype(np.uint8), np.ones((kw, kw), np.uint8)).astype(bool)
        for L in layers:
            if L["role"] == "symbol":
                if L["text_frac"] <= 0.25:
                    continue
                carve = _glyph_carve(L["mask"], tb_dil, scale, wire_dil=wire_dil)
                text_mask |= carve
                symbol_mask &= ~carve
            elif L["role"] == "wire":
                if L["text_frac"] <= 0.35:
                    continue
                carve = _wire_glyph_carve(L["mask"], text_boxes, scale)
                text_mask |= carve
                wire_mask &= ~carve

    # Hue-rotation can merge wire+symbol into one chroma cluster, leaving symbol_mask
    # empty. Split geometrically: seed wire from long orthogonal runs of the ALREADY-carved
    # wire_mask, then ADD BACK every short stub / 45-deg diagonal connected to that web
    # (preserve genuine wire pixels), dropping only isolated dust (area < max(6, stroke_w**2))
    # touching neither web nor S. Symbol CCs and decorative layers are never pulled back in.
    if int(symbol_mask.sum()) < max(16, int(0.004 * n_in)):
        wm8 = wire_mask.astype(np.uint8)
        h_open = cv2.morphologyEx(wm8, cv2.MORPH_OPEN, np.ones((1, min_line), np.uint8))
        v_open = cv2.morphologyEx(wm8, cv2.MORPH_OPEN, np.ones((min_line, 1), np.uint8))
        long_runs = (h_open | v_open).astype(bool) & wire_mask
        nw, wlbl, wstats = _cc_stats(wire_mask, 0)
        web_dil = cv2.dilate(long_runs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        dust_thr = max(6, int(round(scale.stroke_w ** 2)))
        split_wire = long_runs.copy()
        for i in range(1, nw):
            x, y, bw, bh, area = wstats[i].tolist()
            if area < dust_thr:
                continue
            comp = wlbl[y:y + bh, x:x + bw] == i
            if (web_dil[y:y + bh, x:x + bw] & comp).any():
                split_wire[y:y + bh, x:x + bw] |= comp & wire_mask[y:y + bh, x:x + bw]
        wire_mask = split_wire
        deco_mask = np.zeros_like(ink)
        for L in layers:
            if L["role"] == "decorative":
                deco_mask |= L["mask"]
        symbol_mask = ink_in & ~text_mask & ~wire_mask & ~deco_mask

    achro_mask = achro if any(L["mask"] is achro for L in layers) else np.zeros_like(ink)
    result.update({"is_multicolor": True, "k": len(layers), "layers": layers,
                   "wire_mask": wire_mask, "text_mask": text_mask, "symbol_mask": symbol_mask,
                   "achromatic_mask": achro_mask})
    return result


def has_chromatic_ink(image: Image.Image) -> bool:
    """Cheap hue-invariant check: any saturated (S>28) pixels at all."""
    hsv = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    return int((hsv[:, :, 1] > 28).sum()) >= 40


def hue_invariant_ink(image: Image.Image, bg_level: float) -> np.ndarray:
    """Foreground ink mask that is provably unchanged under hue rotation.

    A pixel is ink iff it is chromatic (Lab a*b* radius above an adaptive floor) OR it is
    achromatic AND dark. Hue rotation (HSV, S/V preserved) rotates a*b* without changing its
    radius and leaves achromatic pixels untouched, so this mask is hue-invariant — unlike a
    plain luminance threshold, whose response shifts when wire/symbol hues change.
    """
    rgb = np.asarray(image.convert("RGB"))
    gray = np.asarray(image.convert("L")).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(a * a + b * b)
    darkish = gray < bg_level - 24.0
    vals = chroma[darkish]
    thr = max(6.0, float(np.percentile(vals, 10)) + 3.0) if vals.size else 6.0
    chromatic = chroma > thr
    achromatic_dark = (~chromatic) & (gray < bg_level - 42.0)
    return chromatic | achromatic_dark


def hue_invariant_gray(image: Image.Image) -> Image.Image:
    """min(R,G,B) grayscale projection — designed for strong hue-rotation robustness.

    HSV hue rotation preserves S and V bit-for-bit, and min(R,G,B) = V*(1 - S/255)
    in exact HSV math, so this projection is identical for any rotated palette
    (unlike luma 0.299R+0.587G+0.114B, which shifts with hue). Colored wires/symbols
    render dark on white, like a clean monochrome scan.
    """
    rgb = np.asarray(image.convert("RGB"))
    g = rgb.min(axis=2)
    return Image.fromarray(np.stack([g, g, g], axis=2))


def hue_rotate(image: Image.Image, degrees: float) -> Image.Image:
    """Rotate hue in HSV (preserves S,V) — simulates a different EDA palette."""
    hsv = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    shift = int(round(degrees / 360.0 * 180)) % 180
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int32) + shift) % 180
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def _self_test() -> None:
    """Synthetic regression check: layer roles + segmentation masks unchanged under hue rotation."""
    rng = np.random.default_rng(1)
    canvas = np.full((600, 800, 3), 255, np.uint8)
    # Three arbitrary ink colors (NOT tied to any EDA): draw wires / text / symbols.
    col_wire = (40, 160, 70)
    col_text = (30, 60, 200)
    col_sym = (200, 50, 40)
    for y in range(100, 500, 60):
        cv2.line(canvas, (60, y), (740, y), col_wire, 3)
    for x in range(120, 700, 90):
        cv2.rectangle(canvas, (x, 520), (x + 40, 545), col_text, -1)
    for x in range(150, 700, 130):
        cv2.circle(canvas, (x, 300), 14, col_sym, 2)
    im = Image.fromarray(canvas)
    gray = np.asarray(im.convert("L"))
    strong = gray < 200

    class S:
        stroke_w = 3.0
        char_h = 22.0

    tb = [{"box": [x, 518, x + 42, 547]} for x in range(120, 700, 90)]
    base = segment_layers(im, strong, S(), text_boxes=tb)
    assert base["is_multicolor"], "synthetic 3-color page must be multicolor"
    roles_base = sorted(L["role"] for L in base["layers"])
    ok = True
    for deg in (120, 240, 60, 180):
        rot = hue_rotate(im, deg)
        gray_r = np.asarray(rot.convert("L"))
        strong_r = gray_r < 200
        r = segment_layers(rot, strong_r, S(), text_boxes=tb)
        roles_r = sorted(L["role"] for L in r["layers"])
        # masks must match up to label permutation: compare role masks IoU
        ious = []
        for role in ("wire", "text", "symbol"):
            mb = base[f"{role}_mask"]
            mr = r[f"{role}_mask"]
            inter = int((mb & mr).sum())
            union = int((mb | mr).sum())
            ious.append(inter / max(1, union))
        same_roles = roles_r == roles_base
        ok = ok and same_roles and min(ious) > 0.9
        print(f"hue+{deg:3d}: roles={roles_r} maskIoU(wire,text,sym)={[round(x,3) for x in ious]}")
    assert ok, "hue-invariance violated"
    print("chroma_layers hue-invariance self-test PASSED (roles + masks invariant under hue rotation)")


def canonical_bands(image: Image.Image) -> Image.Image:
    """Order input bands by observed page brightness, preserving within-page contrast.

    This applies one permutation to the full raster. No individual pixel
    decides a layer role. Equal means keep their original stable order.
    """
    if image.mode != "RGB":
        return image
    stride = max(1,min(image.size)//512)
    sample = np.asarray(image)[::stride,::stride]
    order = np.argsort(-sample.mean(axis=(0,1)), kind="stable")
    if np.all(order==np.arange(len(order))):
        return image
    bands = image.split()
    return Image.merge(image.mode,tuple(bands[i] for i in order))


if __name__ == "__main__":
    _self_test()
