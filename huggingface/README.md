---
pipeline_tag: image-text-to-text
tags:
- schematic
- ocr
- circuitread
- safetensors
metrics:
- f1
---

# CircuitRead Universal v13.2

CircuitRead proposes structured schematic transcriptions for human review. The default runtime combines one 913,865,096-parameter OCR model with a compact geometry network. The optional 914,272,666-parameter legacy model provides stitched maps. It is excluded from the default evaluation path.

## Local assets

| Asset | Bytes | SHA-256 |
|---|---:|---|
| 1.0-Mix | 1,841,030,184 | `eb3292b253f036a3a0931b17981f5ec58cb94ff9e9905601a25da3774e7d8d92` |
| 1218-0333 | 1,841,929,407 | `bca90b4f331e2bbcef427445a19cdf16da28441c40f2a0e47b86d0ea78ca5b10` |
| v13_geom_unet_best.pt | 31,328,930 | `1d7fea18ae8ad237bf0b0b2f5e9484739656409aa340d2a6514666360e5f85a2` |

The VLM digests identify checkpoints in their release metadata. Bundle sizes sum all manifest files. Each file has its own digest. The U-Net row is the digest of the checkpoint file itself. Model bundles include executable Python, so verify their provenance before loading.

## Training and evaluation

The geometry U-Net was trained with domain randomization on 596 sheets. It predicts wires, symbols, pins, junctions and crossings. The OCR backbone is PaddleOCR-VL. Full training and licensing details of upstream assets must be reviewed before redistribution.

Each cell gives **reference / named-pair / coordinate-pair micro-F1**. A dash means no comparable official result was found. The empty-output check reports counts.

| Suite | v10 | v11 | v12 | v13.2 |
|---|---|---|---|---|
| dev20_color | 0.7464 / 0.1549 / 0.2814 | 0.7569 / 0.1616 / 0.2888 | 0.7768 / 0.2676 / 0.5111 | 0.8006 / 0.3059 / 0.5222 |
| dev20_gray | 0.4793 / 0.0159 / 0.0376 | 0.4861 / 0.0154 / 0.0373 | 0.5811 / 0.0329 / 0.0495 | 0.4068 / 0.0487 / 0.1220 |
| external2 | 0.8169 / 0.1324 / 0.6544 | 0.8169 / 0.1197 / 0.7113 | 0.8169 / 0.2017 / 0.8530 | 0.8169 / 0.2305 / 0.8530 |
| external2_hue120 | 0.8169 / 0.1064 / 0.7021 | 0.8169 / 0.1100 / 0.7423 | 0.8169 / 0.1780 / 0.7487 | 0.8169 / 0.1780 / 0.7487 |
| dark_mode | — | — | — | 0.7600 / 0.4662 / 0.6242 |
| low_sat_30 | — | — | — | 0.7692 / 0.4547 / 0.2282 |
| jpeg80 | — | — | — | 0.8759 / 0.4977 / 0.7549 |
| empty_guard | — | — | — | 2/2 empty outputs flagged |
| test27_blind | 0.7003 / 0.0945 / 0.3593 | 0.7054 / 0.1041 / 0.3959 | — | 0.7152 / 0.1248 / 0.4490 |

## Intended use and limitations

On the sealed set, coordinate-pair precision was **0.8907** and recall was **0.3002**. The reader recovered 1,874 of 6,243 physical pairs and 521 named pairs. No page was physically or electrically exact. A missing wire can disconnect an entire branch, and a single false junction can join unrelated nets.

Use CircuitRead for assisted transcription. Review each terminal, pin number, crossing and power connection against the drawing. A report with no critical flag can still contain incorrect connections. Do not use the output directly for fabrication or automatic electrical sign-off.

The code uses Apache 2.0. Preserve upstream notices and verify distribution rights for each model separately. There is no hosted weight release associated with this code push.

## Offline verification

Place both model directories and the U-Net file side by side. Run `python verify_weights.py .` in the complete local payload. [Configuration](config.json) records model identities and [the manifest](WEIGHT_MANIFEST.json) records expected sizes and SHA-256 digests. Load the verified bundle with the CircuitRead custom pipeline. The config is descriptive and does not implement an AutoModel loader.
