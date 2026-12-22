# Evaluation

**v15 evaluation.** The aggregate table in [BENCHMARKS.md](../docs/BENCHMARKS.md) records the new results. The official local run used a serial RTX 4060 Laptop GPU, batch 12, the CUDA text detector and the same geometry and VLM checkpoints as v14. The historical procedure below describes v14.

From the checkout run `python evaluation/eval_universal.py --lint`. This static path requires only Python. It scans the staged inference modules without loading checkpoints or reading benchmark pages.

## Paired style probe

```sh
python evaluation/cross_style_probe.py board.png --out styles
circuitread styles --batch 8 --out results
```

Use an authorized public image and a new output directory. The probe writes an RGB baseline plus inversion, 15% saturation, grayscale, approximate +120° hue, JPEG quality 80 and 0.75× bicubic scale. Compare references, identities, false merges and split nets against the same manually checked graph. Divide scaled coordinates by the actual resize ratio. This Pillow probe is qualitative. Use the evaluator's own transformations for scored runs.

## Research benchmark

Full scoring requires the inference and evaluation extras, a reviewed model, and a trusted external research workspace. Set `CIRCUITREAD_WORKSPACE` to its root. It must supply `benchmark/CircuitRead-Bench/validation.json` and referenced images and gold, `circuitread_pilot/` scoring modules (audit_raster_errors, audit_wiring, full_data, validate_electrical), `data_engine/` (cr_codec and pinmap) and reading dependencies. External scoring also uses `runs/circuitread_full/free_v1/external-two/` and `rule-evaluation-1218/external_geometry.json` under the same parent. These resources are excluded from the code distribution.

```sh
python evaluation/eval_universal.py --suite dev20_color --checkpoint CircuitRead-1.4-Mix --geom-checkpoint weights/v14_instance_unet_best.pt --geom-routes all --batch 4 --uncached --output-dir results
python evaluation/eval_universal.py --suite dev20_hue120 --checkpoint CircuitRead-1.4-Mix --geom-checkpoint weights/v14_instance_unet_best.pt --geom-routes all --batch 4 --uncached --output-dir results
```

Repeat for `dev20_gray`, `dev20_jpeg80`, `dev20_scale075`, `dev20_3072`, `external2` and `external2_hue120`. Record hashes, revision, batch, fallback and map switches. Use full suites for comparisons. Report micro-F1 from aggregated hit, prediction and reference counts alongside exact pages. Only compare like configurations.

## Sealed protocol

The frozen evaluator requires explicit aggregate-only mode for the complete sealed split. Never select individual pages or retain predictions. A custodian must enforce the one-run policy and suppress process streams. No private benchmark data is distributed.

The qualitative script above uses different transforms from the scored runs. The published measurements and settings are in [benchmarks](../docs/BENCHMARKS.md).

The v14 cloud harness used the same scoring functions on prepared ground truth. It inverted RGB for dark mode, set Pillow color enhancement to 0.30 for low saturation and used the evaluator’s quality-80 transformation for JPEG. It checked one white 2,048 × 1,448 input for a warning and zero terminals. Each nonblank style suite used 20 pages.
