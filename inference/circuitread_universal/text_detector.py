"""Universal document text-box detector (generic DBNet) + CircuitRead crop hand-off.

Breakthrough A: replaces the hand-written grayscale connected-component word finder
with a fully generic, color-agnostic document text detector (PP-OCRv4 DBNet via
rapidocr-onnxruntime). It finds horizontal AND 90-deg-rotated vertical text on ANY
schematic palette / scan / EDA export with zero schematic-specific overfitting.

Only the *box locations* come from the generic detector; every crop is then read by
the CircuitRead checkpoint (professional circuit OCR, preserving ~{NET} overbars).

Generality contract:
  - No KiCad symbol library, no hardcoded model/drawing IDs, no fixed RGB color values.
  - Detection is luminance/structure driven (DBNet); works on color, gray, hue-rotated.
  - Falls back to the pure-grayscale multi-scale word finder if the detector is absent.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

CACHE_DIR = None
_TILE = 1024
_OVERLAP = 160

_ENGINE = None
_ENGINE_FAILED = False


def _get_detector():
    global _ENGINE, _ENGINE_FAILED
    if _ENGINE is not None or _ENGINE_FAILED:
        return _ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR

        eng = RapidOCR()
        det = eng.text_det
        # Keep the original detector, tile grid and FP32 postprocessing.
        # A single synchronous inference session serves both orientations.
        if os.getenv("CIRCUITREAD_DET_CUDA") == "1":
            session = det.infer.session
            session.set_providers([("CUDAExecutionProvider", {
                "device_id": 0, "use_tf32": 0, "gpu_mem_limit": 512 << 20,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            }), "CPUExecutionProvider"])
            if session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("Requested CUDA text detector is unavailable")
        det.limit_side_len = _TILE
        det.limit_type = "min"
        det.postprocess_op.box_thresh = 0.35
        det.postprocess_op.unclip_ratio = 1.4
        det.postprocess_op.max_candidates = 2000
        _ENGINE = det
    except Exception:
        if os.getenv("CIRCUITREAD_DET_CUDA") == "1":
            raise
        _ENGINE_FAILED = True
        _ENGINE = None
    return _ENGINE


def _tile_origins(w: int, h: int) -> list[tuple[int, int]]:
    stride = _TILE - _OVERLAP
    xs = list(range(0, max(1, w - _OVERLAP), stride))
    ys = list(range(0, max(1, h - _OVERLAP), stride))
    if xs[-1] + _TILE < w:
        xs.append(max(0, w - _TILE))
    if ys[-1] + _TILE < h:
        ys.append(max(0, h - _TILE))
    return [(x, y) for y in ys for x in xs]


def _normalized_tile(det, tile):
    """Reproduce the detector's exact FP32 input for fixed-size byte tiles."""
    # Tabulate the installed preprocessor's scalar mapping, including its
    # intermediate rounding. Avoid a large float64 temporary per tile.
    op = det.get_preprocess(_TILE)
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, tile.shape[2]))
    table = op.normalize(ramp).astype(np.float32)
    planes = cv2.split(tile)
    out = np.empty((1, len(planes), _TILE, _TILE), np.float32)
    for i, plane in enumerate(planes):
        cv2.LUT(plane, np.ascontiguousarray(table[:, i]), dst=out[0, i])
    return out


def _fixed_boxes(det, tile):
    if not hasattr(det, "get_preprocess") or tile.dtype != np.uint8:
        return det(tile)[0]
    preds = det.infer(_normalized_tile(det, tile))[0]
    boxes, _ = det.postprocess_op(preds, tile.shape[:2])
    return det.filter_tag_det_res(boxes, tile.shape[:2])


def _detect_plane(det, arr: np.ndarray) -> list[list[float]]:
    h, w = arr.shape[:2]
    out: list[list[float]] = []
    for x, y in _tile_origins(w, h):
        tile = arr[y : y + _TILE, x : x + _TILE]
        if tile.shape[0] < 48 or tile.shape[1] < 48:
            continue
        if tile.shape[0] < _TILE or tile.shape[1] < _TILE:
            pad = np.full((_TILE, _TILE, 3), 255, np.uint8)
            pad[: tile.shape[0], : tile.shape[1]] = tile
            tile = pad
        try:
            boxes = _fixed_boxes(det, tile) if os.getenv("CIRCUITREAD_DET_CUDA") == "1" else det(tile)[0]
        except Exception:
            if os.getenv("CIRCUITREAD_DET_CUDA") == "1":
                raise
            boxes = None
        if boxes is None:
            continue
        for quad in boxes:
            q = np.asarray(quad, dtype=float)
            out.append([float(q[:, 0].min() + x), float(q[:, 1].min() + y),
                        float(q[:, 0].max() + x), float(q[:, 1].max() + y)])
    return out


def _nms(boxes: list[list[float]], thr: float = 0.55) -> list[list[float]]:
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[list[float]] = []
    for b in boxes:
        ba = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        dup = False
        for k in kept:
            ix = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            ka = max(1.0, (k[2] - k[0]) * (k[3] - k[1]))
            if ix * iy > thr * min(ba, ka):
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def _overbar_above(overbar_ink: np.ndarray, box: list[int], rotated: bool, scale) -> bool:
    """Detect a continuous active-low overbar immediately above the text (reading frame)."""
    h, w = overbar_ink.shape
    x0, y0, x1, y1 = box
    if rotated:
        plane = np.rot90(overbar_ink, -1)
        # native box -> rotated plane coords: (px,py)->(h-1-py, px)
        tx0, ty0 = h - 1 - y1, x0
        tx1, ty1 = h - 1 - y0, x1
    else:
        plane = overbar_ink
        tx0, ty0, tx1, ty1 = x0, y0, x1, y1
    ph, pw = plane.shape
    tx0, tx1 = max(0, tx0), min(pw, tx1)
    ty0 = max(0, ty0)
    ob_top = max(0, ty0 - max(4, int(round(0.7 * scale.char_h))))
    ob_bot = max(ob_top, ty0 - 1)
    if ob_bot <= ob_top or (tx1 - tx0) < int(round(1.2 * scale.char_h)):
        return False
    strip = plane[ob_top:ob_bot, tx0:tx1]
    if not strip.size:
        return False
    row_cov = strip.mean(axis=1)
    if float(row_cov.max()) < 0.70:
        return False
    bar_rows = int((row_cov >= 0.65).sum())
    if not (1 <= bar_rows <= max(5, int(round(2.5 * scale.stroke_w)))):
        return False
    r = int(np.argmax(row_cov))
    row = plane[ob_top + r]
    xs = np.flatnonzero(row)
    if not xs.size:
        return True
    cxm = (tx0 + tx1) // 2
    bounds = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
    run = next((b for b in bounds if b[0] <= cxm <= b[-1]), None)
    if run is None:
        return True
    ext = max(tx0 - int(run[0]), int(run[-1]) - tx1)
    return ext <= max(3, int(round(0.6 * scale.char_h)))


def raw_boxes(image: Image.Image, use_cache: bool = True) -> list[dict[str, Any]]:
    """Cached generic DBNet boxes (horizontal + rotated, NMS-merged), unfiltered."""
    det = _get_detector()
    if det is None:
        return []
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    key = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    use_cache = use_cache and CACHE_DIR is not None
    cache_path = CACHE_DIR / f"{key}.json" if use_cache else None
    if use_cache and cache_path.is_file():
        import json

        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    hb = _detect_plane(det, arr)
    rot = np.ascontiguousarray(np.rot90(arr, k=-1))
    rb_rot = _detect_plane(det, rot)
    rb = [[y0, h - 1 - x1, y1, h - 1 - x0] for (x0, y0, x1, y1) in rb_rot]
    merged = _nms([b + [0] for b in hb] + [b + [1] for b in rb])
    raw = [{"box": [int(b[0]), int(b[1]), int(b[2]), int(b[3])], "rotated": bool(b[4])} for b in merged]
    if use_cache:
        import json

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw), encoding="utf-8")
    return raw


def detect_text_boxes(
    image: Image.Image,
    gray: np.ndarray,
    soft_ink: np.ndarray,
    wires: dict[str, Any],
    bodies: list[dict[str, Any]],
    framed_labels: list[dict[str, Any]],
    scale,
    inner_bounds: tuple[int, int, int, int],
    use_cache: bool = True,
    *, detections=None,
) -> list[dict[str, Any]]:
    """Return text boxes [{box, rotated, overbar, mean_gray, source}] for OCR hand-off.

    Generic DBNet detection (horizontal + rotated) is primary; the pure-grayscale
    word finder is the fallback when the detector is unavailable.
    """
    from monochrome_front import extract_text_candidates

    det = _get_detector()
    if det is None:
        return extract_text_candidates(gray, soft_ink, wires, bodies, framed_labels, scale, inner_bounds)

    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    raw = raw_boxes(image, use_cache=use_cache) if detections is None else detections
    if not raw:
        return extract_text_candidates(gray, soft_ink, wires, bodies, framed_labels, scale, inner_bounds)

    ix0, iy0, ix1, iy1 = inner_bounds
    body_boxes = [b["box"] for b in bodies]
    frame_boxes = [fl["frame"] for fl in framed_labels]

    def _inside_any(box: list[int], rects: list[list[int]], shrink: float = 0.5) -> bool:
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        for r in rects:
            rx0, ry0, rx1, ry1 = r
            mx, my = (rx1 - rx0) * (1 - shrink) / 2.0, (ry1 - ry0) * (1 - shrink) / 2.0
            if rx0 + mx <= cx <= rx1 - mx and ry0 + my <= cy <= ry1 - my:
                return True
        return False

    overbar_ink = soft_ink.astype(np.uint8).copy()
    wm = wires.get("wire_mask")
    if wm is not None:
        overbar_ink[wm.astype(bool)] = 0

    kept: list[dict[str, Any]] = []
    for item in raw:
        x0, y0, x1, y1 = item["box"]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        bw, bh = x1 - x0, y1 - y0
        if bw < 4 or bh < 4:
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if not (ix0 - 4 <= cx <= ix1 + 4 and iy0 - 4 <= cy <= iy1 + 4):
            continue
        box = [x0, y0, x1, y1]
        # Pin numbers inside closed bodies & framed-label interiors are read by their own paths.
        if _inside_any(box, body_boxes) or _inside_any(box, frame_boxes):
            continue
        # Reject pure wire-like slivers (extreme aspect, very thin) that DBNet may emit on long lines.
        long_side, short_side = max(bw, bh), min(bw, bh)
        if long_side > 14 * scale.char_h and short_side < 0.4 * scale.char_h:
            continue
        rotated = item["rotated"]
        # Reading-frame aspect sanity: a word is longer than tall in its reading orientation.
        read_w, read_h = (bh, bw) if rotated else (bw, bh)
        if read_w < 0.4 * scale.char_h or read_h > 3.2 * scale.char_h:
            continue
        overbar = _overbar_above(overbar_ink, box, rotated, scale)
        mean_gray = float(gray[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 255.0
        kept.append({"box": box, "rotated": rotated, "overbar": overbar,
                     "mean_gray": mean_gray, "source": "dbnet"})

    # Recall supplement: clean grayscale words far from any DBNet box (catches the few % miss).
    gray_boxes = extract_text_candidates(gray, soft_ink, wires, bodies, framed_labels, scale, inner_bounds)
    for gb in gray_boxes:
        gx0, gy0, gx1, gy1 = gb["box"]
        ga = max(1, (gx1 - gx0) * (gy1 - gy0))
        overlap = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k["box"]
            ix = max(0, min(gx1, kx1) - max(gx0, kx0))
            iy = max(0, min(gy1, ky1) - max(gy0, ky0))
            if ix * iy > 0.3 * ga:
                overlap = True
                break
        if not overlap:
            kept.append(dict(gb, source="gray"))
    return kept