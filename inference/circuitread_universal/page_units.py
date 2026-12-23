"""Scale estimates for raster tolerances. All observations are page-local."""
from dataclasses import replace
import numpy as np


def wire_width(mask, fallback):
    """Median transverse width of long straight runs, excluding solid fills."""
    span = max(3, round(12 * fallback))
    widths = []
    for view in (mask, mask.T):
        # Use strips to bound temporary allocations on dense drawings.
        stride = max(1, view.shape[1] // 256)
        for col in range(span // 2, view.shape[1] - span // 2, stride):
            a = col - span // 2
            ink = np.all(view[:, a:a+span], axis=1)
            edges = np.flatnonzero(np.diff(ink, prepend=False, append=False))
            widths.extend((edges[1::2] - edges[::2]).tolist())
    thin = [n for n in widths if 0 < n <= 3 * fallback]
    return float(np.median(thin)) if len(thin) >= 12 else fallback


def pin_spacing(points, height, stroke):
    """Use adjacent collinear pins with repeated spacing, avoiding isolated parts."""
    from scipy.spatial import cKDTree
    if len(points) < 5:
        return None
    points = np.asarray(points, dtype=float)
    d, ids = cKDTree(points).query(points, k=min(9, len(points)))
    diff = np.abs(points[ids] - points[:, None])
    ok = ((diff.min(axis=2) <= max(stroke, .12 * height)) &
          (d >= .65 * height) & (d <= 5 * height))
    gaps = np.min(np.where(ok, d, np.inf), axis=1)
    gaps = gaps[np.isfinite(gaps)]
    if len(gaps) < 5:
        return None
    pitch = np.median(gaps)
    cluster = gaps[np.abs(gaps - pitch) <= max(stroke, .15 * pitch)]
    if len(cluster) >= max(5, .5 * len(gaps)):
        return float(np.median(cluster))


def with_pitch(scale, provider):
    import cv2
    maps = getattr(provider, "instances", None)
    if maps is None or maps.shape[1:] != (scale.height, scale.width):
        return scale
    # Local maxima of the tip channel. Only the small peak set reaches the tree.
    points = []
    step = max(1, round(scale.char_h / 4))
    for top in range(0, scale.height, 256):
        a = max(0, top - step)
        roi = maps[5, a:top+256+step].astype(np.float32, copy=False)
        kernel = np.ones((2*step+1, 2*step+1), np.uint8)
        hot = (roi > .55) & (roi == cv2.dilate(roi, kernel))
        yy, xx = np.nonzero(hot[top-a:top-a+256])
        if len(points) + len(xx) > 20000:
            return scale
        points.extend(zip(xx, yy+top))
    return replace(scale, p_pitch=pin_spacing(points, scale.h_char, scale.w_stroke))


def unit(stroke, height, pitch):
    # The raster calibration is a three-sample antialiased line and seven-stroke glyph.
    # One sample of uncertainty across both edges should not change a kernel.
    ratios = [stroke / 3, height / 21]
    if pitch is not None:
        ratios.append(pitch / 42)
    ratio = float(np.median(ratios)) if len(ratios)==3 else (ratios[0]*ratios[1])**.5
    # Blend out the one-sample quantization band continuously. Otherwise
    # the first fractional step outside the band changes every kernel at once.
    delta = ratio - 1.
    confidence = min(1., max(0., (3*abs(delta)-1.) / .5))
    return max(.125, 1. + delta*confidence**2)
