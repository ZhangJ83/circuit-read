<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-CircuitRead-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/yingchu83/CircuitRead)
[![ModelScope](https://img.shields.io/badge/ModelScope-CircuitRead-624AFF)](https://www.modelscope.cn/models/yingchu/CircuitRead)
[![Benchmark](https://img.shields.io/badge/CircuitRead--Bench-84.80%20%231-2563eb)](https://github.com/ZhangJ83/circuit-read-bench#circuitread-bench-mini-50-排行榜)
[![Model Card](https://img.shields.io/badge/Model-Card-7145b5)](MODEL_CARD.md)
[![Code license Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-238636)](LICENSE)

[简体中文](README.zh-CN.md) · [Architecture](#technical-details) · [Benchmarks](#mini-bench) · [Output Format](#output-format) · [Quickstart](#quickstart) · [Export formats](docs/EXPORTS.md) · [Model card](MODEL_CARD.md)

</div>

<p align="center">
  <img src="figures/circuitread-fivevolt.gif" width="100%" alt="FiveVolt schematic, CircuitRead reconstruction and full scrolling recognition report">
</p>

<p align="center">
  <img src="figures/circuitread-exports.gif" width="100%" alt="FiveVolt network tracing, SPICE connectivity draft and corresponding bill of materials">
</p>

## Introduction

**CircuitRead** is a circuit schematic recognition tool that converts schematic images into structured, machine-readable data. It identifies components, reads their values, and traces connections between pins so you can follow a net on the original schematic, review a bill of materials, or export a draft SPICE netlist.

## Technical Details

<p align="center">
  <img src="figures/circuitread-architecture.png" width="100%" alt="CircuitRead Architecture">
</p>

**Architecture & Pre-training.** We designed a **circuit topology branch** on top of the **PaddleOCR-VL-1.8** vision backbone to model pins, wires, junctions, and crossings as explicit graph features fused into the decoder, paired with a 30.8M 10-channel instance-offset U-Net and a universal neural–symbolic solver. Pre-training used 240,000 examples across three stages on NVIDIA A10 GPUs (~20 A10 GPU-hours total): 30,000 for local geometry and topology (~1 h on 1× A10), 50,000 for visual–textual alignment (~3.9 h on 1× A10), and 160,000 for full-parameter domain adaptation (121,834 real engineering-derived and 38,166 synthetic examples, ~7.4 h on 2× A10).

**Post-training.** Starting from the pre-trained reader, we ran multi-stage full-parameter BF16 post-training on NVIDIA H100 80GB GPUs (~16 H100 GPU-hours total) across multi-repository real schematics and synthetic replay (color, grayscale, dark mode, hue-shifted, rotated, and JPEG-compressed). We refined the 30.8M-parameter 10-channel U-Net at 1536 px with crossing pass-through supervision, trained all 914M reader parameters with a compact component-first circuit representation and verifiable-reward reinforcement learning (on-policy GRPO for electrical connectivity and net accuracy), and scaled the reader to 4.0 MP sparse visual encoding for fine-grained component values and dense pin labels.

**Inference.** The 30.8M-parameter U-Net locates symbols, wires, junctions, crossings, and pin tips at 1536 px. The 914M reader processes the full schematic with 4.0 MP sparse visual encoding, while physical-cluster reconciliation and coordinate snapping align predicted pins with extracted wire topology to output a coordinate-preserving circuit graph.

## Mini Bench

**CircuitRead-Bench Mini 50** (50 full real schematics across 8 engineering domains, 5,000 bootstrap resamples, seed 42):

| Model | Setting / Effort | Harness | Valid | Overall (95% CI) | Without Geom | Time | Cost |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 4.0 MP Sparse | Dedicated Pipeline | 50/50 | **84.80 [81.56, 88.30]** | 84.84 | **2m 30s\*** | — |
| Gemini Neon | — | Gemini App | 50/50 | 82.90 [79.93, 85.58] | **89.05** | 41m 46s | — |
| Qwen-4.0-Max | Extra High | Qoder CN | 50/50 | 77.90 [74.77, 80.80] | 86.17 | 1h 23m | ~¥35.31 |
| Gemini Helium | — | Gemini App | 50/50 | 77.03 [72.88, 80.66] | 84.89 | < 20m | — |
| DeepSeek-V4.1-Flash-1214 | Max | DeepSeek Harness | 48/50 | 70.35 [66.59, 73.85] | 78.11 | 51m 30s | ¥5.27 |
| GLM-5.4 | Highest | ZCode Desktop | 35/50 | 49.17 [38.79, 59.30] | 54.21 | 2h 29m | ~¥75.93 |
| Tencent Hunyuan Hy4 Flash | High | WorkBuddy | 46/50 | 38.71 [34.03, 43.71] | 42.92 | 26m 18s | 15.19 credits |

**Per-metric breakdown** (Micro-F1 %, bold marks the best score in each column):

| Model | Refs | Values | Pins | Networks | Pairs | Names | CoordEp | CoordPairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 98.81 | 94.62 | 97.07 | 68.40 | 71.35 | **83.23** | **94.94** | **74.10** |
| Gemini Neon | **100.00** | **99.29** | 99.53 | **83.66** | **84.05** | 59.74 | 38.89 | 16.20 |
| Qwen-4.0-Max | 99.88 | 96.56 | 99.64 | 78.04 | 78.91 | 56.73 | 6.35 | 0.72 |
| Gemini Helium | **100.00** | 97.87 | **99.80** | 72.40 | 76.23 | 57.43 | 9.41 | 3.14 |
| DeepSeek-V4.1-Flash-1214 | 97.64 | 89.40 | 95.26 | 64.63 | 65.16 | 52.38 | 0.97 | 0.03 |
| GLM-5.4 | 70.26 | 64.87 | 68.57 | 41.24 | 41.66 | 37.29 | 6.84 | 0.72 |
| Tencent Hunyuan Hy4 Flash | 78.77 | 47.59 | 74.22 | 15.27 | 20.87 | 22.18 | 1.53 | 0.06 |

\* CircuitRead ran in 2m 30s (58,769 output tokens, ~1,175/page); general-model times and costs are from their harness or billing logs. Full token breakdowns and additional suites are in the [official CircuitRead-Bench leaderboard](https://github.com/ZhangJ83/circuit-read-bench#circuitread-bench-mini-50-排行榜).

## Output Format

CircuitRead outputs structured circuit graphs (components, pin coordinates, and nets) following the [CircuitRead Markdown protocol](protocol/README.md), and exports interactive HTML, JSON, SVG, CSV BOM, and SPICE drafts (see [export formats](docs/EXPORTS.md)).

## Quickstart

Requires Python 3.10+. Place model weights under `weights/` as described in the [inference guide](inference/README.md), then run:

```sh
python -m pip install ".[inference]"
python infer.py --image board.png --model-dir weights --out-dir results
```

For batch inference over a JSONL manifest, pass `--input-jsonl manifest.jsonl --images-dir images/`. For Markdown, interactive HTML, SVG, BOM, and SPICE export, see the [inference guide](inference/README.md) and [export formats](docs/EXPORTS.md).

## Recognition

An earlier version of this project won **7th place in the Finals (Top 10 award-winning derivative model)** in Baidu's [10th PaddlePaddle Hackathon — PaddleOCR Global Derivative Model Challenge](https://github.com/PaddlePaddle/PaddleOCR/issues/17858).

## License

The code is licensed under [Apache 2.0](LICENSE). See the [model card](MODEL_CARD.md) and the applicable terms for weights and datasets.

## Citation

```bibtex
@software{circuitread2026,
  author  = {Zhang, Jianning},
  title   = {{CircuitRead}: Towards Efficient and Universal Circuit Schematic Understanding},
  year    = {2026},
  url     = {https://github.com/ZhangJ83/circuit-read}
}
```

## Contact

For questions or bug reports, open a [GitHub issue](https://github.com/ZhangJ83/circuit-read/issues) or email [zhangjn83@mail2.sysu.edu.cn](mailto:zhangjn83@mail2.sysu.edu.cn).
