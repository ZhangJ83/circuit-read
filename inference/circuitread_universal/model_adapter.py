"""Unified model adapter for any CircuitRead checkpoint (local release bundle).

Provides a strictly uniform interface across all checkpoints:
  - batch single-field OCR (field_ocr)
  - batch local region component/value reading (component_value)
  - optional stitched neural geometry heatmaps (DFHP coarse or 4x FineGeometry)
  - optional local connectivity verification (fine_pair / PairHead)
"""
from __future__ import annotations

import gc
import functools
import json
import os
from contextlib import contextmanager
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
from PIL import Image
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
PILOT_DIR = WORKSPACE / "circuitread_pilot"
LOCAL_FREE = WORKSPACE / "runs/circuitread_full/free_v1"
WEIGHTS = Path(os.getenv("CIRCUITREAD_WEIGHTS", "weights"))
ARCHIVE = Path(os.getenv("CIRCUITREAD_ARCHIVE", Path.home() / ".cache" / "circuitread"))
ARCHIVE_JOINT = ARCHIVE / "circuitread_free_v1_20261217/joint/public"

if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

OCR_PROMPT = "Read this field as a JSON string."
REF_PATTERN = re.compile(r"[A-Za-z]{1,8}[0-9]{1,7}[A-Za-z]?")

KNOWN_CHECKPOINTS: dict[str, Path] = {
    "1.0-Base": LOCAL_FREE / "CircuitRead-1.0/Base",
    "1.0-S1": LOCAL_FREE / "CircuitRead-1.0/S1",
    "1.0-S2": LOCAL_FREE / "CircuitRead-1.0/S2",
    "1.0-Real": LOCAL_FREE / "CircuitRead-1.0/Real",
    "1.0-Focus": LOCAL_FREE / "CircuitRead-1.0/Focus",
    "1.0-Net": LOCAL_FREE / "CircuitRead-1.0/Net",
    "1.0-Mix": LOCAL_FREE / "CircuitRead-1.0/Mix",
    "1.0-Order": LOCAL_FREE / "CircuitRead-1.0/Order",
    "1.0-Guard": LOCAL_FREE / "CircuitRead-1.0/Guard",
    "1.0-Contact": LOCAL_FREE / "CircuitRead-1.0/Contact",
    "1.0-Trace": LOCAL_FREE / "CircuitRead-1.0/Trace",
    "1.0-Lens": LOCAL_FREE / "CircuitRead-1.0/Lens",
    "1.1-Base": LOCAL_FREE / "CircuitRead-1.1/Base",
    "1.1-S1": LOCAL_FREE / "CircuitRead-1.1/S1",
    "1.2-Base": LOCAL_FREE / "CircuitRead-1.2/Base",
    "1218-0250": ARCHIVE_JOINT / "CircuitRead-1218-0250",
    "jointg": ARCHIVE_JOINT / "CircuitRead-1218-0250",
    "1218-0333": ARCHIVE_JOINT / "CircuitRead-1218-0333",
    "jointh": ARCHIVE_JOINT / "CircuitRead-1218-0333",
}


def resolve_checkpoint(name_or_path: str | Path) -> tuple[str, Path]:
    key = str(name_or_path)
    if key in KNOWN_CHECKPOINTS:
        path = WEIGHTS / key
        if not path.is_dir():
            path = KNOWN_CHECKPOINTS[key]
        if not path.is_dir():
            raise FileNotFoundError(f"Checkpoint '{key}' not found at {path}")
        return key, path
    path = Path(key)
    if path.is_dir() and (path / "release.json").is_file():
        return path.name, path
    raise FileNotFoundError(f"Unknown checkpoint or missing release.json: {name_or_path}")


def list_available_checkpoints() -> dict[str, str]:
    out = {}
    seen = set()
    for name, path in KNOWN_CHECKPOINTS.items():
        if path.is_dir() and (path / "release.json").is_file():
            rp = str(path.resolve())
            if rp not in seen:
                out[name] = rp
                seen.add(rp)
    return out


def parse_ocr_response(resp: dict[str, Any]) -> tuple[str | None, bool]:
    """Parse OCR output; return (text, strict_json_valid)."""
    raw = (resp.get("raw") or "").strip()
    if resp.get("stopped") == "end":
        try:
            obj = json.loads(raw)
            if isinstance(obj, str) and obj.strip():
                return obj.strip(), True
        except (ValueError, RecursionError):
            pass
    # Safe fallback: strip single pair of surrounding quotes if model omitted closing quote/brace
    cleaned = raw
    if cleaned.startswith('"'):
        cleaned = cleaned[1:]
    if cleaned.endswith('"'):
        cleaned = cleaned[:-1]
    cleaned = cleaned.strip()
    if cleaned and "\n" not in cleaned and len(cleaned) <= 64 and not cleaned.startswith(("[", "{")):
        return cleaned, False
    return None, False


def parse_region_response(resp: dict[str, Any]) -> tuple[str, str] | None:
    if resp.get("stopped") != "end":
        return None
    try:
        obj = json.loads(resp.get("raw") or "")
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, dict) and set(obj) == {"ref", "value"}:
        ref, val = obj["ref"], obj["value"]
        if isinstance(ref, str) and isinstance(val, str) and ref.strip() and val.strip():
            if REF_PATTERN.fullmatch(ref.strip()):
                return ref.strip(), val.strip()
    return None


def _with_own_modules(fn):
    """Run an adapter method with its own checkpoint's sibling modules active.

    Two checkpoints share module names (full_model, fast_decode, ...); sys.modules
    caches them globally, so a second checkpoint would otherwise reuse the first's
    code. Activating per call keeps each model bound to its own checkpoint.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._own_modules():
            return fn(self, *args, **kwargs)
    return wrapper


class UniversalGeomProvider:
    """Optional calibrated geometry maps. No model allocation on the legacy path."""

    def __init__(self, path, device, routes=("mono", "fused")):
        self.path = Path(path) if path else None
        self.device = device
        self.routes = frozenset(routes)
        self.model = None
        self.thresholds = {}
        self.failure = None

    def __call__(self, image):
        if self.path is None or self.failure:
            return None
        try:
            from unet_geom import CHANNELS, UniversalGeomUNet, infer_geom_maps
            if self.model is None:
                if not self.path.is_file():
                    raise ValueError("missing production checkpoint")
                state = torch.load(self.path, map_location="cpu", weights_only=True)
                if tuple(state["channels"]) != CHANNELS:
                    raise ValueError("incompatible geometry channels")
                cuts = {k: float(state["thresholds"][k]) for k in CHANNELS}
                if not all(0 < v < 1 for v in cuts.values()):
                    raise ValueError("invalid calibration")
                model = UniversalGeomUNet()
                model.load_state_dict(state["model"], strict=True)
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise ValueError("nonfinite geometry weights")
                self.thresholds = cuts
                self.model = model.eval().to(self.device, memory_format=torch.channels_last)
            rgb = image.convert("RGB")
            maps = infer_geom_maps(rgb, self.model, tile=512, stride=384, device=self.device)
            if (maps.shape != (5, rgb.height, rgb.width) or maps.dtype != np.float32
                    or not (0 <= maps.min() and maps.max() <= 1)):
                raise ValueError("invalid geometry maps")
            return maps
        except Exception as exc:
            self.failure = str(exc) or type(exc).__name__
            self.model = None
            print("Geometry fallback:", self.failure, file=sys.stderr)
            return None


class UniversalModelAdapter:
    """Thin, checkpoint-agnostic wrapper around FullCircuitRead."""

    def __init__(self, checkpoint: str | Path, device: str = "auto", *, geom_checkpoint=None, geom_routes=None):
        self._decode_graphs = {}
        self.label, self.directory = resolve_checkpoint(checkpoint)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        path = geom_checkpoint
        if path is None:
            path = os.getenv("CIRCUITREAD_GEOM_CKPT", os.getenv("CIRCUITREAD_GEOM"))
        if path is None:
            filename = "v13_geom_unet_best.pt"
            roots = [WEIGHTS, self.directory.parent, Path(__file__).parent / "checkpoints",
                     ARCHIVE / "circuitread_universal_runs/v13_frontend/checkpoints"]
            path = next((r / filename for r in roots if (r / filename).is_file()), None)
        routes = geom_routes or os.getenv("CIRCUITREAD_ROUTES", "all")
        if isinstance(routes, str):
            routes = {r.strip() for r in routes.split(",")}
        if "all" in routes:
            routes = {"mono", "fused", "color"}
        if not set(routes) <= {"mono", "fused", "color"}:
            raise ValueError("Expected all or a subset of mono,fused,color")
        self.geom_provider = UniversalGeomProvider(path, device, routes) if path else None

        # Each checkpoint ships same-named sibling modules; import this one's own.
        self._local_names = {p.stem for p in self.directory.glob("*.py")}
        with self._own_modules():
            from read_trained import load as load_release
            self.model, self.meta = load_release(self.directory, self.device)
        self.weights_sha256: str = self.meta.get("checkpoint_sha256", "")
        self.has_fine: bool = hasattr(getattr(self.model, "topology", None), "fine")
        self.dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )

    @contextmanager
    def _own_modules(self):
        names = self._local_names
        d = str(self.directory)
        dn = d.replace("\\", "/")
        saved_path = list(sys.path)
        saved = {n: sys.modules[n] for n in names if n in sys.modules}
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
        for n in names:
            m = sys.modules.get(n)
            f = getattr(m, "__file__", None)
            if m is not None and (f is None or not str(f).replace("\\", "/").startswith(dn + "/")):
                sys.modules.pop(n, None)
        try:
            yield
        finally:
            sys.path[:] = saved_path
            for n in names:
                sys.modules.pop(n, None)
            sys.modules.update(saved)

    def _decode_batch(self, encoded, prompts, cap):
        """Reuse CUDA execution graphs across batches, never OCR results or context."""
        from fast_decode import SingleToken, fast_batch, pause_if_hot, prefill
        model = self.model
        if len(encoded) != 4 or cap > 96 or cap < 2:
            return fast_batch(model, encoded, prompts, cap, context_size=model.context)
        pause_if_hot()
        tokens, cache, pos, mask, lengths = prefill(model, encoded, prompts)
        n = mask.shape[1]
        if n + cap > model.context:
            raise ValueError("OCR prefix exceeds available context")
        capacity = min(model.context, ((n + cap + 127) // 128) * 128)
        decoder = self._decode_graphs.get(capacity)
        if decoder is None:
            if len(self._decode_graphs) >= 4:
                self._decode_graphs.pop(next(iter(self._decode_graphs)))
            decoder = SingleToken(model, cache, tokens, pos, mask, capacity - n)
            decoder.capture()
            self._decode_graphs[capacity] = decoder
        else:
            decoder.mask.zero_()
            decoder.mask[:, 0, 0, :n].copy_(mask)
            decoder.pointer.fill_(n)
            decoder.pos.copy_(pos[:, :, -1:]).add_(1)
            decoder.token.copy_(tokens)
            for (keys, values), layer in zip(decoder.kvs, cache.layers, strict=True):
                keys[:, :, :n].copy_(layer.keys)
                values[:, :, :n].copy_(layer.values)
                keys[:, :, n:].zero_()
                values[:, :, n:].zero_()
        seq = [[] for _ in lengths]
        done = [False] * len(seq)
        for step in range(cap):
            if step:
                if step % 64 == 0:
                    pause_if_hot()
                tokens = decoder.next()
            for i, token in enumerate(tokens[:, 0].tolist()):
                if not done[i]:
                    if token == 2:
                        done[i] = True
                    else:
                        seq[i].append(token)
            if all(done):
                break
        return [dict(raw=model.tok.decode(ids, skip_special_tokens=True).strip(),
                     stopped="end" if finished else "limit")
                for ids, finished in zip(seq, done, strict=True)]

    @torch.inference_mode()
    @_with_own_modules
    def ocr_crops(self, crops: list[Image.Image], batch_size: int = 16, max_tokens: int = 48) -> list[dict[str, Any]]:
        if not crops:
            return []

        # Several geometric proposals can reference identical crops. Read each
        # distinct image once per call and preserve the original output order.
        unique = {}
        order = []
        inputs = []
        for im in crops:
            key = im.mode, im.size, im.tobytes()
            if key not in unique:
                unique[key] = len(inputs)
                inputs.append(im)
            order.append(unique[key])
        del unique
        crops = inputs
        results: list[dict[str, Any]] = []
        use_cuda = self.device == "cuda"
        ctx_mgr = torch.autocast("cuda", dtype=self.dtype) if use_cuda else torch.no_grad()
        with ctx_mgr:
            for start in range(0, len(crops), batch_size):
                chunk = crops[start : start + batch_size]
                encoded = [self.model.view(im.convert("RGB"), budget=1280)[0] for im in chunk]
                prompts = [OCR_PROMPT] * len(chunk)
                if use_cuda:
                    raws = self._decode_batch(encoded, prompts, max_tokens)
                else:
                    raws = [self.model.decode(enc, p, max_tokens) for enc, p in zip(encoded, prompts, strict=True)]
                for r in raws:
                    text, valid = parse_ocr_response(r)
                    results.append({"text": text, "valid_json": valid, "raw": r.get("raw", ""), "stopped": r.get("stopped", "")})
        return [results[i].copy() for i in order]

    @torch.inference_mode()
    @_with_own_modules
    def read_component_regions(
        self,
        items: list[tuple[Image.Image, list[int], int]],
        batch_size: int = 14,
        max_tokens: int = 96,
    ) -> list[dict[str, Any]]:
        """Query component_value on (crop_image, query_box_in_grid, grid) tuples."""
        if not items:
            return []
        from pipeline import compact

        results: list[dict[str, Any]] = []
        use_cuda = self.device == "cuda"
        ctx_mgr = torch.autocast("cuda", dtype=self.dtype) if use_cuda else torch.no_grad()
        with ctx_mgr:
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                encoded = [self.model.view(im.convert("RGB"), budget=1280)[0] for im, _, _ in chunk]
                prompts = [
                    compact({"v": 1, "task": "component_value", "size": [list(im.size)], "grid": int(grid), "query": qbox})
                    for im, qbox, grid in chunk
                ]
                if use_cuda:
                    raws = self._decode_batch(encoded, prompts, max_tokens)
                else:
                    raws = [self.model.decode(enc, p, max_tokens) for enc, p in zip(encoded, prompts, strict=True)]
                for r in raws:
                    parsed = parse_region_response(r)
                    results.append({"pair": list(parsed) if parsed else None, "raw": r.get("raw", ""), "stopped": r.get("stopped", "")})
        return results

    @torch.inference_mode()
    @_with_own_modules
    def stitch_geometry_maps(self, image: Image.Image, step: int = 4) -> dict[str, np.ndarray]:
        """Run overlapping 1024x1024 sliding windows to obtain stitched DFHP / 4x FineGeometry maps.

        Channel order (6 channels): 0=pin, 1=endpoint, 2=junction, 3=crossing, 4=wire, 5=attachment.
        """
        def origins(length):
            return sorted(set(range(0, length - 1024 + 1, 768)) | {max(length - 1024, 0)})

        from model import sized
        from scipy import ndimage

        rgb = image.convert("RGB")
        w, h = rgb.size
        dims = (int(np.ceil(h / step)), int(np.ceil(w / step)))
        total = np.zeros((6, *dims), dtype=np.float32)
        denom = np.zeros(dims, dtype=np.float32)
        ramp = 128.0

        def _pos(length: int, actual: int, low: int, high: int, n: int):
            mid = np.minimum((np.arange(length, dtype=np.float32) + 0.5) * step, actual - 0.5)
            valid = np.flatnonzero((mid >= low) & (mid < high))
            vals = mid[valid]
            weights = np.clip(np.minimum(vals - low, high - vals) / ramp, 0.04, 1.0)
            return slice(int(valid[0]), int(valid[-1]) + 1), (vals - low) * n / (high - low) - 0.5, weights

        boxes = [[x, y, x + 1024, y + 1024] for y in origins(h) for x in origins(w)]
        use_cuda = self.device == "cuda"
        ctx_mgr = torch.autocast("cuda", dtype=self.dtype) if use_cuda else torch.no_grad()
        with ctx_mgr:
            for box in boxes:
                tile = rgb.crop(box)
                if box[2] > w or box[3] > h:
                    bg = rgb.getpixel((0, 0))
                    canvas = Image.new("RGB", (1024, 1024), bg)
                    canvas.paste(rgb, (-box[0], -box[1]))
                    tile = canvas
                _, graph = self.model.view(tile, budget=1280)
                if self.has_fine:
                    head = self.model.topology.fine
                    logits = head(sized(tile, 1280), graph["geometry_features"], graph["prob"])
                    prob = logits[:6].sigmoid().float().cpu().numpy()
                else:
                    prob = graph["prob"][[0, 1, 2, 3, 4, 5]].float().cpu().numpy()
                x, y, r, b = box
                ys, py, wy = _pos(dims[0], h, y, b, prob.shape[1])
                xs, px, wx = _pos(dims[1], w, x, r, prob.shape[2])
                coords = np.meshgrid(py, px, indexing="ij")
                weights = wy[:, None] * wx[None, :]
                for ch in range(6):
                    vals = ndimage.map_coordinates(prob[ch], coords, order=1, mode="nearest", prefilter=False)
                    total[ch, ys, xs] += vals * weights
                denom[ys, xs] += weights
        total /= np.maximum(denom[None], 1e-6)
        return {"prob": total, "step": np.int32(step), "fine": np.bool_(self.has_fine)}


class LazyNeuralGrayMaps:
    """Lazy neural-map provider for the hue-invariant grayscale collapse fallback.

    The geometry checkpoint is loaded only on the first cache miss and parked on CPU
    between uses. While stitching, every primary adapter is moved off CUDA, so two
    full VLMs never sit on the GPU simultaneously (8 GB VRAM discipline). Maps are
    cached keyed by the grayscale pixel hash: the min(R,G,B) projection is exactly
    hue-invariant, so hue-rotated variants of a page hit the same cache entry.
    """

    def __init__(self, primary_adapters: list[Any], cache_dir: str | Path | None, checkpoint: str = "1218-0333"):
        self.primaries = [a for a in primary_adapters if a is not None]
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = checkpoint
        self._fb: UniversalModelAdapter | None = None

    def __call__(self, gray_image: Image.Image) -> dict[str, Any] | None:
        import hashlib

        key = hashlib.sha256(gray_image.tobytes()).hexdigest()[:16]
        cache_path = self.cache_dir / f"{self.checkpoint}_{key}.npz" if self.cache_dir else None
        if cache_path and cache_path.is_file():
            with np.load(cache_path) as z:
                return {"prob": z["prob"].astype(np.float32), "step": int(z["step"]), "fine": bool(z["fine"])}
        def release():
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        parked = []
        try:
            for a in self.primaries:
                if a.device == "cuda":
                    a._decode_graphs.clear()
                    parked.append(a)
                    a.model.to("cpu")
                    a.device = "cpu"
            release()
            if self._fb is None:
                self._fb = UniversalModelAdapter(self.checkpoint, geom_checkpoint=False)
            elif torch.cuda.is_available() and self._fb.device != "cuda":
                self._fb.model.to("cuda")
                self._fb.device = "cuda"
            maps = self._fb.stitch_geometry_maps(gray_image)
            if cache_path:
                np.savez_compressed(cache_path, prob=maps["prob"].astype(np.float16),
                                    step=int(maps["step"]), fine=np.bool_(bool(maps.get("fine", False))))
            return maps
        except (RuntimeError, MemoryError):
            self._fb = None
            return None
        finally:
            try:
                if self._fb is not None and self._fb.device == "cuda":
                    self._fb.model.to("cpu")
                    self._fb.device = "cpu"
            except (RuntimeError, MemoryError):
                self._fb = None
            release()
            for a in parked:
                try:
                    a.model.to("cuda")
                    a.device = "cuda"
                except (RuntimeError, MemoryError):
                    self._fb = None
                    release()
                    a.device = "cpu"
                    try:
                        a.model.to("cpu")
                    except (RuntimeError, MemoryError):
                        print("Primary model offload failed", file=sys.stderr)
                    release()


if __name__ == "__main__":
    print(json.dumps(list_available_checkpoints(), indent=2))
