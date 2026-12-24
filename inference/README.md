# Inference Guide

Install inference dependencies from the repository root with Python 3.10+:

```sh
python -m pip install ".[inference]"
```

## Weight Layout

Place the CircuitRead weight bundle under `weights/` (checksums listed in [MODEL_CARD.md](../MODEL_CARD.md)):

```text
weights/
  frozen.json
  backbone/
    model.safetensors
    config.json
    tokenizer.json
    ...
  topology.safetensors
  unet_best.pt
```

## Run Inference

**Single schematic:**

```sh
python infer.py --image board.png --model-dir weights --out-dir results
```

**Batch JSONL manifest:**

```sh
python infer.py --input-jsonl manifest.jsonl --images-dir images --model-dir weights --out-dir results
```

`infer.py` verifies all file SHA-256 digests in `frozen.json` before loading weights, runs the 1536 px geometry U-Net and 4.0 MP sparse vision–language reader, applies physical-cluster reconciliation and coordinate snapping, and writes structured circuit JSON files under `results/`.

## Exporting HTML, SVG, BOM, and SPICE

See [docs/EXPORTS.md](../docs/EXPORTS.md) for converting predicted circuit graphs into Markdown, interactive HTML, layered SVG, placement BOM (CSV), and draft SPICE netlists.
