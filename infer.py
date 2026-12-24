"""CircuitRead schematic inference entry point (4.0 MP sparse reader + 1536 px geometry U-Net)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_bundle(root: Path, meta: dict) -> None:
    for name, expected in meta.get("files", {}).items():
        if name.startswith("infer_"):
            continue
        p = root / name
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"SHA-256 verification failed for {name}")


def load_models(root: Path, meta: dict):
    sys.path.insert(0, str(root))
    import torch
    from safetensors.torch import load_file
    from b_fast import precast_projections
    from full_model import FullCircuitRead
    from geometry import Frontend

    torch.set_num_threads(3)
    torch.backends.cuda.enable_cudnn_sdp(False)

    reader = FullCircuitRead(root / "backbone", **meta["spec"])
    topo = load_file(root / "topology.safetensors")
    reader.load_state_dict(topo, strict=False)
    reader.configure("S2")
    reader.context = 32768
    reader.vision_mode = meta.get("vision", "sparse")
    reader.cache_layout = True
    reader.requires_grad_(False).eval().cuda()
    precast_projections(reader, torch.bfloat16)

    unet_name = "unet_best.pt" if (root / "unet_best.pt").is_file() else "unet_v3_best.pt"
    unet = Frontend()
    unet.load_state_dict(torch.load(root / unet_name, map_location="cpu", weights_only=True)["model"])
    unet.requires_grad_(False).eval().cuda()
    return reader, unet


def run_image(reader, unet, meta: dict, image_path: Path) -> tuple[dict, int, str]:
    import torch
    from PIL import Image
    from decode_v31 import generate
    from dsl_v31 import prompt
    from geometry import extract, snap
    from reconcile_v4 import reconcile_v4

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
    groups = extract(unet, rgb, meta["unet"])
    scale = math.sqrt(meta["max_pixels"] / (rgb.width * rgb.height))
    resized = rgb.resize(
        tuple(max(1, int(side * scale / 28)) * 28 for side in rgb.size),
        Image.Resampling.LANCZOS,
    )
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        ctx = reader.streams(resized)[0]
        decoded = generate(reader, [ctx], [prompt(groups)], cap=meta["cap"])[0]
    graph = reconcile_v4(decoded["raw"], groups, **meta["projection"])
    if meta.get("radius"):
        graph = snap(graph, [pt for g in groups for pt in g], meta["radius"])
    return graph, int(decoded["tokens"]), str(decoded["stop"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="Path to a single schematic image.")
    src.add_argument("--input-jsonl", type=Path, help="JSONL manifest with id and image fields.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Root directory for --input-jsonl images.")
    parser.add_argument("--model-dir", type=Path, default=Path("weights"), help="Model weights bundle directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification of model files.")
    args = parser.parse_args()

    root = args.model_dir.resolve(strict=True)
    meta = json.loads((root / "frozen.json").read_bytes())
    if not args.skip_verify:
        verify_bundle(root, meta)

    reader, unet = load_models(root, meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.image is not None:
        img = args.image.resolve(strict=True)
        graph, tokens, stop = run_image(reader, unet, meta, img)
        out_file = args.out_dir / f"{img.stem}.json"
        out_file.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
        print(img.stem, len(graph["components"]), tokens, stop, flush=True)
        return

    if args.images_dir is None:
        raise ValueError("--images-dir is required with --input-jsonl")
    base = args.images_dir.resolve(strict=True)
    used: set[str] = set()
    with args.input_jsonl.open(encoding="utf-8-sig") as f_in, (
        args.out_dir / "predictions.jsonl"
    ).open("w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["id"])
            if not re.fullmatch(r"[\w.-]+", key) or key in used or key in (".", ".."):
                raise ValueError(f"Invalid or duplicate sample id: {key}")
            used.add(key)
            img = (base / row.get("image", f"{key}.png")).resolve(strict=True)
            if not img.is_relative_to(base):
                raise ValueError(f"Image escapes images directory: {img}")
            graph, tokens, stop = run_image(reader, unet, meta, img)
            (args.out_dir / f"{key}.json").write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
            f_out.write(json.dumps({"id": key, "graph": graph, "tokens": tokens, "stop": stop}, ensure_ascii=False) + "\n")
            f_out.flush()
            print(key, len(graph["components"]), tokens, stop, flush=True)


if __name__ == "__main__":
    main()
