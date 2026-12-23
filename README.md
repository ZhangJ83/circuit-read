<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![Release 1.0](https://img.shields.io/badge/Release-1.0-2563eb)](#introduction)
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

**CircuitRead 1.0** is a circuit schematic recognition tool that converts schematic images into structured, machine-readable data. It identifies components, reads their values, and traces connections between pins so you can follow a net on the original schematic, review a bill of materials, or export a draft SPICE netlist.

## Technical Details

**Pre-training.** We extended **PaddleOCR-VL-1.8** with DFHP, a dual-domain hypergraph module that links visual features to electrical connectivity. The three stages used 30,000 examples for local geometry and topology, 50,000 for visual and textual alignment, and 160,000 for full-parameter domain adaptation.

**Post-training.** We fine-tuned all 914M reader parameters on real and synthetic examples to read component labels, assign pins, and recover connections. We then blended checkpoints and replayed earlier tasks to preserve general OCR skills.

**Inference.** A 30.8M-parameter U-Net locates symbols, wires, junctions, and pin tips. The solver combines these predictions with the reader’s output to distinguish crossings from junctions and link wires with matching net labels. The resulting circuit graph retains the original image coordinates.

## Mini Bench

**CircuitRead-Bench validation results.** CircuitRead v16.0 pairs the `fusion12` universal solver with `v16_instance_unet_best.pt` and `CircuitRead-1.6-Mix` (trained on 4,082 real schematics across 3,430 independent repositories).

| Model | Harness | Valid JSON | Overall (95% CI) |
| :--- | :--- | ---: | ---: |
| **CircuitRead v16.0** | Dedicated Pipeline | 100% | **86.29** (v16-11b: `86.18 [78.55, 91.48]`) |
| CircuitRead v15.5 | Dedicated Pipeline | 100% | 85.62 [77.63, 90.97] |
| DeepSeek-V4.1-Flash | DeepSeek Harness | 100% | 60.42 [47.19, 72.68] |
| Tencent Hunyuan Hy4 Flash | WorkBuddy AI | 100% | 36.69 [18.63, 50.85] |

We used this validation set to tune CircuitRead. The scores compare systems with different inference setups and should be read separately from the [held-out test results](docs/BENCHMARKS.md). See the [full breakdown](docs/LEADERBOARD.md) and [official leaderboard](https://github.com/ZhangJ83/circuit-read-bench/blob/fcc26dbce95b4f626c77f0cfc233736a84827557/README.md#验证集排行榜) for all eight metrics and evaluation settings.

On 27 [held-out test pages](docs/BENCHMARKS.md) (`test27_blind`, 0 errors, 33.0 s/page on RTX 4060), CircuitRead v16.0 scored **56.76 Overall** (`82.95%` component refs, **`37.74%` pin-to-pin electrical pairs** [up from `22.89%` in v15.5], and **`65.62%` coordinate pairs** [up from `48.61%`]), alongside **61.26** on 50 unseen real repositories (`+18.45`) and **76.70 / 76.70** on `external2` / `+120°` hue rotation. No held-out page was fully correct.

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
  title   = {{CircuitRead} 1.0: Towards Efficient and Universal Circuit Schematic Understanding},
  version = {1.0},
  year    = {2026},
  url     = {https://github.com/ZhangJ83/circuit-read}
}
```

## Contact

For questions or bug reports, open a [GitHub issue](https://github.com/ZhangJ83/circuit-read/issues).
