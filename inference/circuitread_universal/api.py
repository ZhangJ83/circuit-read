"""CircuitRead Universal — production Python API (VRAM-resident pipeline).

Wrap the frozen universal schematic-recognition engine for integration into services,
batch jobs, or notebooks. One model load stays resident on the GPU; call process() /
process_batch() repeatedly with zero re-initialisation cost.

    from api import CircuitReadUniversalPipeline
    pipe = CircuitReadUniversalPipeline(checkpoint="CircuitRead-1.4-Mix")
    out = pipe.process_file("board.png")
    print(out["markdown"])      # lossless CircuitRead-Markdown netlist
    out["doc"]                  # structured dict: components / terminals / nets / review_flags

Generality contract (enforced by eval_universal.py --lint): zero fixed RGB/hue hacks,
zero KiCad symbol library, zero chip-model / drawing-ID special-casing. The same code
path handles color / grayscale / hue-rotated / downsampled pages from any EDA.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
WORKSPACE = PKG_DIR.parents[0]
for _p in (str(PKG_DIR), str(WORKSPACE / "circuitread_pilot"), str(WORKSPACE / "data_engine"),
           str(WORKSPACE / "runs/circuitread_full/free_v1/reading-deps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from semantic_svg_codec import to_semantic_svg, to_netlist
from dual_discovery import discover_and_read
try:
    from circuitread_protocol.md_protocol import parse_markdown, render_markdown
except ModuleNotFoundError:
    from md_protocol import parse_markdown, render_markdown
from model_adapter import ARCHIVE, LazyNeuralGrayMaps, UniversalModelAdapter
from monochrome_front import analyze_monochrome
from topology_solver import assemble_circuit

DEFAULT_CACHE = ARCHIVE / "circuitread_universal_runs/maps"


def _as_image(obj: Any) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, (str, Path)):
        with Image.open(obj) as im:
            return im.convert("RGB")
    if isinstance(obj, np.ndarray):
        return Image.fromarray(obj).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(obj)}")


class CircuitReadUniversalPipeline:
    """VRAM-resident universal schematic reader.

    Parameters
    ----------
    checkpoint : str
        Geometry/OCR checkpoint label (see model_adapter.KNOWN_CHECKPOINTS), e.g.
        "CircuitRead-1.4-Mix", "1218-0333", "1.0-Real". Loaded once and kept on the GPU.
    use_neural_maps : bool
        Fuse the model's stitched DFHP/FineGeometry heatmaps into the front-end.
    ocr_checkpoint : str | None
        Optional second checkpoint dedicated to high-precision OCR / region cross-check.
        When set and different from `checkpoint`, the geometry model is offloaded to CPU
        so both fit in 8 GB VRAM (dual-model mode).
    batch_size : int
        OCR crop batch size.
    region_check : bool
        Enable component-region [Ref, Value] cross-check.
    cache_dir : Path | None
        Heatmap cache directory (defaults to the local archive).
    gray_fallback : bool
        Rescue genuinely collapsed multicolor pages through the hue-invariant
        grayscale neural-maps path (lazy geometry checkpoint, local cache, VRAM handoff).
    """

    def __init__(
        self,
        checkpoint: str = "CircuitRead-1.4-Mix",
        use_neural_maps: bool = False,
        ocr_checkpoint: str | None = None,
        batch_size: int = 4,
        region_check: bool = True,
        cache_dir: Path | None = None,
        gray_fallback: bool = True,
        geom_checkpoint: str | Path | bool | None = None,
        geom_routes: str | None = None,
    ) -> None:
        self.use_neural_maps = use_neural_maps
        self.batch_size = batch_size
        self.region_check = region_check
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.adapter = UniversalModelAdapter(checkpoint, geom_checkpoint=geom_checkpoint, geom_routes=geom_routes)
        self.ocr_adapter: UniversalModelAdapter | None = None
        if ocr_checkpoint and ocr_checkpoint != checkpoint:
            import torch

            self.adapter.model.to("cpu")
            self.adapter.device = "cpu"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.ocr_adapter = UniversalModelAdapter(ocr_checkpoint)
        self.gray_fallback = (
            LazyNeuralGrayMaps([self.adapter, self.ocr_adapter],
                               cache_dir=self.cache_dir.parent / "neural_cache_v10")
            if gray_fallback and (use_neural_maps or self.adapter.geom_provider is None) else None
        )
        self.mode = "universal-monochrome-neural-v1" if use_neural_maps else "universal-monochrome-v1"

    @property
    def checkpoint(self) -> str:
        return self.adapter.label

    def _stitch_cached(self, image: Image.Image, source_name: str) -> dict[str, Any] | None:
        if not self.use_neural_maps:
            return None
        stem = Path(source_name).stem
        key = hashlib.sha256(image.tobytes()).hexdigest()[:16]
        cache_path = self.cache_dir / f"{self.adapter.label}_{stem}_{key}.npz"
        if cache_path.is_file():
            with np.load(cache_path) as z:
                return {"prob": z["prob"].astype(np.float32), "step": int(z["step"]), "fine": bool(z["fine"])}
        maps = self.adapter.stitch_geometry_maps(image)
        np.savez_compressed(cache_path, prob=maps["prob"].astype(np.float16),
                            step=int(maps["step"]), fine=np.bool_(bool(maps.get("fine", False))))
        return maps

    def process(self, image: Any, source_name: str = "image.png") -> dict[str, Any]:
        """Read one schematic. Returns {markdown, doc, seconds, source, checkpoint, mode}."""
        im = _as_image(image)
        t0 = time.monotonic()
        neural_maps = self._stitch_cached(im, source_name)
        front = analyze_monochrome(im, neural_maps=neural_maps, geom_provider=self.adapter.geom_provider)
        discovered = discover_and_read(im, front, self.adapter, batch_size=self.batch_size,
                                       ocr_adapter=self.ocr_adapter, region_check=self.region_check,
                                       gray_fallback=self.gray_fallback, geom_provider=self.adapter.geom_provider)
        front = discovered.get("front", front)
        mode = "universal-gray-fallback-v1" if discovered.get("gray_fallback_used") else self.mode
        doc = assemble_circuit(
            source_name=source_name, image_size=im.size, checkpoint_label=self.adapter.label,
            weights_sha256=self.adapter.weights_sha256, front=front, discovered=discovered, mode=mode,
        )
        md = render_markdown(doc)
        parsed = parse_markdown(md)
        if render_markdown(parsed) != md:
            raise RuntimeError(f"Markdown round-trip failed on {source_name}")
        return {"svg": to_semantic_svg(parsed, front, discovered), "netlist": to_netlist(parsed),
                "markdown": md, "doc": parsed, "seconds": round(time.monotonic() - t0, 2),
                "source": source_name, "checkpoint": self.adapter.label, "mode": mode}

    def process_file(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        return self.process(p, source_name=p.name)

    def process_batch(self, items: list[Any], names: list[str] | None = None) -> list[dict[str, Any]]:
        """Read many schematics with the resident model. `items` may be paths / PIL / arrays."""
        out = []
        for i, it in enumerate(items):
            name = names[i] if names else (Path(it).name if isinstance(it, (str, Path)) else f"image_{i}.png")
            out.append(self.process(it, source_name=name))
        return out