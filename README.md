# CircuitRead

**Schematic image → editable circuit graph → offline review**  
v14 · Python package 0.14.0 · Apache-2.0 code

CircuitRead reads reference designators and values, traces candidate nets, and records evidence for every terminal. Open the [offline example](inference/examples/sample_outputs/vedderb_bldc_top.html) locally to highlight a net and inspect its pins. The example is a v11 prediction with 11 components and 37 review flags.

![Adaptive layer separation, learned geometry, local OCR, global matching and human review](figures/architecture.svg)

## Quickstart

The [Markdown protocol](protocol/README.md) uses only the standard library. Try it without model weights.

```sh
python -m pip install .
python -c "from pathlib import Path; from circuitread_protocol.md_protocol import parse_markdown; print(parse_markdown(Path('protocol/tests/golden_sample.md').read_text(encoding='utf8'))['metadata'])"
```

For inference, obtain trusted local weights and follow the [bundle layout](inference/README.md). This repository contains checksums and code. The checkpoints have not been published with this release.

```sh
python -m pip install ".[inference]"
python huggingface/verify_weights.py weights --only CircuitRead-1.4-Mix --only v14_instance_unet_best.pt
circuitread board.png --checkpoint CircuitRead-1.4-Mix --geom-checkpoint weights/v14_instance_unet_best.pt --geom-routes all --batch 4 --svg --out results
```

```python
from circuitread_universal.api import CircuitReadUniversalPipeline

reader = CircuitReadUniversalPipeline(
    checkpoint="CircuitRead-1.4-Mix", geom_checkpoint="weights/v14_instance_unet_best.pt",
    geom_routes="all", batch_size=4,
)
result = reader.process_file("board.png")
print(result["markdown"])
print(result["svg"][:120])
print(result["doc"]["review_flags"])
```

The CLI writes Markdown, structured JSON, a KiCad-style connectivity netlist, optional editable SVG and an HTML viewer that embeds the source image. Keep reports private when drawings are confidential.

## How it works

A [30.76M-parameter geometry network](docs/ARCHITECTURE.md) predicts six semantic channels and two displacement fields on overlapping tiles. A single CircuitRead model reads text and component regions. Minimum-cost matching assigns references, values and pin evidence. Inconsistent readings trigger local checks. SVG layers preserve wire geometry, component outlines, terminal locations and labels.

## Official benchmarks

Each cell reports **reference / named-pair / coordinate-pair micro-F1**. A dash marks an unavailable result. The v14 dark, low-saturation and JPEG runs use all 20 development pages. Earlier style probes used four pages, so their scores are not directly comparable. The blank-input check reports flagged cases.

| Suite | v10 | v11 | v12 | v13.2 | v14 |
|---|---|---|---|---|---|
| dev20_color | 0.7464 / 0.1549 / 0.2814 | 0.7569 / 0.1616 / 0.2888 | 0.7768 / 0.2676 / 0.5111 | 0.8006 / 0.3059 / 0.5222 | 0.8247 / 0.5916 / 0.7237 |
| dev20_gray | 0.4793 / 0.0159 / 0.0376 | 0.4861 / 0.0154 / 0.0373 | 0.5811 / 0.0329 / 0.0495 | 0.4068 / 0.0487 / 0.1220 | 0.7800 / 0.4212 / 0.5134 |
| external2 | 0.8169 / 0.1324 / 0.6544 | 0.8169 / 0.1197 / 0.7113 | 0.8169 / 0.2017 / 0.8530 | 0.8169 / 0.2305 / 0.8530 | 0.8169 / 0.2067 / 0.8883 |
| external2_hue120 | 0.8169 / 0.1064 / 0.7021 | 0.8169 / 0.1100 / 0.7423 | 0.8169 / 0.1780 / 0.7487 | 0.8169 / 0.1780 / 0.7487 | 0.8169 / 0.1583 / 0.7546 |
| dark_mode | — | — | — | 0.7600 / 0.4662 / 0.6242 | 0.5042 / 0.0316 / 0.0699 |
| low_sat_30 | — | — | — | 0.7692 / 0.4547 / 0.2282 | 0.7057 / 0.4090 / 0.4299 |
| jpeg80 | — | — | — | 0.8759 / 0.4977 / 0.7549 | 0.7731 / 0.5104 / 0.6895 |
| test27_blind | 0.7003 / 0.0945 / 0.3593 | 0.7054 / 0.1041 / 0.3959 | — | 0.7152 / 0.1248 / 0.4490 | 0.7613 / 0.1428 / 0.4756 |
| empty_guard | — | — | — | 2/2 flagged | 1/1 flagged |

![Electrical benchmark progression](figures/benchmark_progression.png)

[All eight metrics and SVG fidelity](docs/BENCHMARKS.md) · [Aggregate counts](docs/benchmark_aggregates.json) · [Evaluation instructions](evaluation/README.md)

## Generality and freeze

[Audit](docs/GENERALITY_AUDIT.md) · [Freeze hashes](FREEZE_HASHES_V14.txt) · [Local model manifests](huggingface/WEIGHT_MANIFEST.json)

## Production limits

The reader produces drafts for human review. Named-pair F1 reached 59.16% on color development pages, 42.12% on grayscale and 3.16% on inverted pages. On the sealed test, named-pair F1 rose from 12.48% to 14.28%. On the two external pages it fell from 23.05% to 20.67%. No nonblank H100 or sealed page was strictly exact. A single missed junction can change many connections. Inspect every pin, net, supply label and crossing before using a recovered schematic. SVG paths are editable approximations. Missing outlines may appear as boxes. A valid graph round-trip does not establish electrical correctness.

## Citation and license

Cite *CircuitRead Universal, v14* (2026), [source repository](https://github.com/ZhangJ83/circuit-ocr-paddle), commit, model digests and suite. Code is available under [Apache 2.0](LICENSE). Checkpoint and sample rights require separate review. See the [model card](MODEL_CARD.md).
