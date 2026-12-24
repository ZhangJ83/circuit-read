# CircuitRead Model Card

**CircuitRead** is a circuit schematic understanding system that converts schematic images into structured, coordinate-preserving circuit graphs. It combines a **913.87M-parameter** vision–language reader (built on `PaddleOCR-VL-1.8` with a native **circuit topology branch**) and a **30.8M-parameter** 10-channel geometry U-Net to extract components, values, pin coordinates, and electrical connectivity.

## Model Summary

| Property | Value |
| :--- | :--- |
| **Model** | CircuitRead |
| **Reader Parameters** | 913.87M (full-parameter fine-tuned `PaddleOCR-VL-1.8` + native circuit topology branch) |
| **Geometry Frontend** | 30.8M 10-channel instance-offset U-Net (`1536 px`) |
| **Visual Input** | Full schematic via `4.0 MP` sparse visual encoding |
| **Outputs** | Structured circuit graph (Markdown protocol, JSON, interactive HTML, SVG, CSV BOM, SPICE draft) |
| **Code License** | [Apache 2.0](LICENSE) |

## Architecture

<p align="center">
  <img src="figures/circuitread-architecture.png" width="100%" alt="CircuitRead Vision-Language Reader Architecture">
</p>

- **Vision Encoder & Projector**: A 27-layer vision encoder (`412.99M`, patch size 14, width 1,152) with `4.0 MP` sparse patch selection drops empty schematic background while preserving full 2D rotary positions, followed by `2 × 2` spatial merging and an MLP projector (`25.96M`).
- **Circuit Topology Branch**: Extracts 6 local geometry heatmaps (pins, wire ends, junctions, crossings, wires, labels) and 12 spatial offsets from pre-merge visual features, runs 3 layers of gated graph propagation over adaptive pin proposals, compresses graph states into 128 learned topology tokens (`4.93M` resampler), and fuses them into visual tokens via gated cross-attention (`2.10M`) before the 18-layer ERNIE-4.5 language decoder.
- **Geometry Frontend & Reconciliation**: At inference, the 30.8M-parameter 10-channel U-Net locates symbols, wires, junctions, crossings, and pin tips at `1536 px` with directional crossing pass-through. Physical-cluster reconciliation and coordinate snapping align predicted pins with extracted wire topology while preserving original image coordinates.

## Training Overview

- **Pre-training (~20 A10 GPU-hours)**: Three stages over 240,000 examples on NVIDIA A10 GPUs — 30,000 examples for local geometry and topology (~1 h on 1× A10), 50,000 for visual–textual alignment (~3.9 h on 1× A10), and 160,000 for full-parameter domain adaptation (121,834 real engineering-derived and 38,166 synthetic examples, ~7.4 h on 2× A10).
- **Post-training (~16 H100 GPU-hours)**: Multi-stage full-parameter BF16 post-training on NVIDIA H100 80GB GPUs across multi-repository real schematics and synthetic replay (color, grayscale, dark mode, hue-shifted, rotated, and JPEG-compressed). This combined 1536 px U-Net refinement with crossing pass-through supervision, compact component-first full-parameter SFT across all 914M reader parameters, verifiable-reward on-policy GRPO for electrical connectivity and net accuracy, and `4.0 MP` sparse high-resolution scaling.

## Benchmark Results

Evaluated on **CircuitRead-Bench Mini 50** (50 full real schematics across 8 engineering domains, 5,000 bootstrap resamples, seed 42):

| Model | Setting / Effort | Harness | Valid | Overall (95% CI) | Without Geom | Time | Cost |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 4.0 MP Sparse | Dedicated Pipeline | 50/50 | **84.80 [81.56, 88.30]** | 84.84 | **2m 30s\*** | — |
| Gemini Neon | — | Gemini App | 50/50 | 82.90 [79.93, 85.58] | **89.05** | 41m 46s | — |
| Qwen-4.0-Max | Extra High | Qoder CN | 50/50 | 77.90 [74.77, 80.80] | 86.17 | 1h 23m | ~¥35.31 |
| Gemini Helium | — | Gemini App | 50/50 | 77.03 [72.88, 80.66] | 84.89 | < 20m | — |
| DeepSeek-V4.1-Flash-1214 | Max | DeepSeek Harness | 48/50 | 70.35 [66.59, 73.85] | 78.11 | 51m 30s | ¥5.27 |
| GLM-5.4 | Highest | ZCode Desktop | 35/50 | 49.17 [38.79, 59.30] | 54.21 | 2h 29m | ~¥75.93 |
| Tencent Hunyuan Hy4 Flash | High | WorkBuddy | 46/50 | 38.71 [34.03, 43.71] | 42.92 | 26m 18s | 15.19 credits |

**Per-metric Micro-F1 (%)**:

| Model | Refs | Values | Pins | Networks | Pairs | Names | CoordEp | CoordPairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 98.81 | 94.62 | 97.07 | 68.40 | 71.35 | **83.23** | **94.94** | **74.10** |
| Gemini Neon | **100.00** | **99.29** | 99.53 | **83.66** | **84.05** | 59.74 | 38.89 | 16.20 |
| Qwen-4.0-Max | 99.88 | 96.56 | 99.64 | 78.04 | 78.91 | 56.73 | 6.35 | 0.72 |
| Gemini Helium | **100.00** | 97.87 | **99.80** | 72.40 | 76.23 | 57.43 | 9.41 | 3.14 |
| DeepSeek-V4.1-Flash-1214 | 97.64 | 89.40 | 95.26 | 64.63 | 65.16 | 52.38 | 0.97 | 0.03 |
| GLM-5.4 | 70.26 | 64.87 | 68.57 | 41.24 | 41.66 | 37.29 | 6.84 | 0.72 |
| Tencent Hunyuan Hy4 Flash | 78.77 | 47.59 | 74.22 | 15.27 | 20.87 | 22.18 | 1.53 | 0.06 |

\* CircuitRead ran in 2m 30s (58,769 output tokens, ~1,175/page); general-model times and costs are from their harness or billing logs. See the [official leaderboard](https://github.com/ZhangJ83/circuit-read-bench#circuitread-bench-mini-50-排行榜) for full details.

## Release Checksums (SHA-256)

This repository distributes code and checksums only (no weight binaries).

| Component | File | SHA-256 |
| :--- | :--- | :--- |
| Reader backbone | `backbone/model.safetensors` | `ff63fc4c4a5eb8e492887eff8e726a1974ead7d5b9b32bc4dafb65d8326bb6b7` |
| Circuit topology branch | `topology.safetensors` | `e9497632218a0ca2d0b2e386d1e6defeab624ce94d86326309100d6e510db343` |
| Geometry U-Net | `unet_best.pt` | `8cb446c5edc3c3da54077a4a767eba2042af919cc40ca69b5cbb85227545c323` |

## Intended Use & Limitations

- **Intended use**: Automated schematic reading, netlist inspection, bill-of-materials extraction, and draft SPICE export on digital or scanned CAD schematics. Treat outputs as engineering drafts and review connectivity before downstream simulation or fabrication.
- **Limitations**: Training data is predominantly CAD-rendered vector schematics with multi-style domain randomization. Hand-drawn sketches, severely distorted camera photos, and ultra-dense high-pin-count sheets (80–400+ pins per IC) can still exhibit missed terminals or connectivity errors.

## Citation & Contact

```bibtex
@software{circuitread2026,
  author  = {Zhang, Jianning},
  title   = {{CircuitRead}: Towards Efficient and Universal Circuit Schematic Understanding},
  year    = {2026},
  url     = {https://github.com/ZhangJ83/circuit-read}
}
```

For questions or bug reports, open a [GitHub issue](https://github.com/ZhangJ83/circuit-read/issues) or email [zhangjn83@mail2.sysu.edu.cn](mailto:zhangjn83@mail2.sysu.edu.cn).
