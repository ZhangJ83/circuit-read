<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![CircuitRead](https://img.shields.io/badge/CircuitRead-Universal-2563eb)](#introduction)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.5.1+](https://img.shields.io/badge/PyTorch-2.5.1%2B-EE4C2C?logo=pytorch&logoColor=white)](inference/README.md)
[![Model Card](https://img.shields.io/badge/Model-Card-7145b5)](MODEL_CARD.md)
[![Local Gradio demo](https://img.shields.io/badge/Demo-Gradio-f97316?logo=gradio&logoColor=white)](#minimal-inference)
[![Code license Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-238636)](LICENSE)

[简体中文](README.zh-CN.md) · [Example](#output-format) · [Quickstart](#minimal-inference) · [Architecture](#technical-details) · [Benchmarks](#mini-bench) · [Export formats](docs/EXPORTS.md) · [Model card](MODEL_CARD.md)

</div>

<p align="center">
  <a href="demo/examples/color.webp"><img src="figures/circuitread-fivevolt.gif" width="100%" alt="FiveVolt schematic, CircuitRead reconstruction and full scrolling recognition report"></a>
</p>

<p align="center">
  <img src="figures/circuitread-exports.gif" width="100%" alt="FiveVolt network tracing, SPICE connectivity draft and corresponding bill of materials">
</p>

## Introduction

**CircuitRead** is a circuit schematic recognition tool that converts schematic images into structured, machine-readable data. It identifies components, reads their values, and traces connections between pins so you can follow a net on the original schematic, review a bill of materials, or export a draft SPICE netlist.

## Technical Details

**Pre-training.** We extended **PaddleOCR-VL-1.8** with DFHP, a dual-domain hypergraph module that links visual features to electrical connectivity. Across three stages on NVIDIA A10 GPUs (~20 A10 GPU-hours total), we trained on 240,000 examples: 30,000 for local geometry and topology (~1 h on 1× A10), 50,000 for visual–textual alignment (~3.9 h on 1× A10), and 160,000 for full-parameter domain adaptation (121,834 real engineering-derived and 38,166 synthetic examples, ~7.4 h on 2× A10).

**Post-training.** Starting from the pre-trained reader, we ran full-parameter BF16 fine-tuning on a single NVIDIA H100 80GB (~11.3 training hours across two iterations, including ~4.7 h for the final multi-repository pass) over 4,082 real schematics from 3,430 independent repositories (plus synthetic and clean replay) screened by an 8-layer zero-leakage firewall. We combined full-parameter SFT on 300,000 multi-style OCR crops (color, grayscale, dark mode, 90°/270° rotated, and JPEG-compressed), 45%/55% checkpoint interpolation with task replay to preserve general OCR, and training of a 30.8M-parameter 10-channel instance-offset U-Net (wires, symbols, text, junctions, crossings, pin tips, and body/pin offsets).

**Inference.** The 30.8M-parameter U-Net locates symbols, wires, junctions, crossings, and pin tips. The universal neural–symbolic solver fuses these predictions with the 914M reader to distinguish crossings from junctions, normalize canvas polarity and hue, and link wires sharing net labels. The resulting circuit graph retains the original image coordinates.

## Mini Bench

**CircuitRead-Bench validation results.** Evaluated on 20 real validation schematics (5,000 paired bootstrap resamples, seed 42; 0 failed pages).

| Model | Harness | Valid JSON | Overall (95% CI) |
| :--- | :--- | ---: | ---: |
| **CircuitRead** | Dedicated Pipeline | 100% | **86.29 [78.72, 91.53]** |
| DeepSeek-V4.1-Flash | DeepSeek Harness | 100% | 60.42 [47.19, 72.68] |
| Tencent Hunyuan Hy4 Flash | WorkBuddy AI | 100% | 36.69 [18.63, 50.85] |

We used this validation set to tune CircuitRead. The scores compare systems with different inference setups and should be read separately from the [held-out test results](docs/BENCHMARKS.md). See the [full breakdown](docs/LEADERBOARD.md) and [official leaderboard](https://github.com/ZhangJ83/circuit-read-bench/blob/fcc26dbce95b4f626c77f0cfc233736a84827557/README.md#验证集排行榜) for all eight metrics and evaluation settings.

On 27 [held-out test pages](docs/BENCHMARKS.md) (0 errors, 33.0 s/page on RTX 4060), CircuitRead scored **56.76 Overall** (**82.95%** component references, **37.74%** pin-to-pin electrical pairs, and **65.62%** coordinate pairs), alongside **61.26** on 50 unseen real repositories and **76.70 / 76.70** on external schematics before and after `+120°` hue rotation. No held-out page was fully correct.

## Output Format

The [CircuitRead Markdown protocol](protocol/README.md) records components, pin coordinates, nets, and review flags. Its Python parser converts a report into a circuit graph. In the [FiveVolt example](demo/examples/color.webp), the predicted net `#wire-15` connects `U1.3`, `C3.1`, `R1.1`, and `J2.1`.

## Minimal Inference

Run from the repository root with Python 3.10 or later.

**Try the demo without weights.** Explore saved predictions for color, grayscale, and inverted schematics.

```sh
python -m pip install -r demo/requirements.txt
python demo/app.py
```

**Read your own schematic.** The repository includes checksums only. Place trusted model files under `weights/` as shown in the [inference guide](inference/README.md). The reader bundle contains executable Python code.

```sh
python -m pip install ".[inference]"
python huggingface/verify_weights.py weights --only CircuitRead-1.6-Mix --only v16_instance_unet_best.pt
circuitread board.png --geom-routes all --batch 4 --svg --bom --spice --out results
```

Open `results/board.html` to inspect connections. The command also writes Markdown, JSON, a connectivity netlist, SVG, a CSV bill of materials, and a SPICE draft. [Check pin order and device models](docs/EXPORTS.md) before simulation.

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

For questions or bug reports, open a [GitHub issue](https://github.com/ZhangJ83/circuit-read/issues).
