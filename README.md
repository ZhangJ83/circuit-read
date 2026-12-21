# CircuitRead

**Schematic image → editable circuit graph → offline review**  
v13.2 · Python package 0.13.2 · Apache-2.0 code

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
python huggingface/verify_weights.py weights --only 1.0-Mix --only v13_geom_unet_best.pt
circuitread board.png --checkpoint 1.0-Mix --geom-checkpoint weights/v13_geom_unet_best.pt --geom-routes all --batch 4 --out results
```

```python
from circuitread_universal.api import CircuitReadUniversalPipeline

reader = CircuitReadUniversalPipeline(
    checkpoint="1.0-Mix", geom_checkpoint="weights/v13_geom_unet_best.pt",
    geom_routes="all", batch_size=4,
)
result = reader.process_file("board.png")
print(result["markdown"])
print(result["doc"]["review_flags"])
```

The CLI writes Markdown, structured JSON and an HTML viewer that embeds the source image. Keep reports private when drawings are confidential.

## How it works

The [dual-path frontend](docs/ARCHITECTURE.md) combines page-adaptive layers with a 7.8M-parameter geometry U-Net. It uses learned evidence at ambiguous intersections and compares candidate connectivity before OCR. One vision-language model reads crops. Global matching assigns references and records uncertain decisions for review.

## Official benchmarks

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

![Micro-F1 by release on color, gray, external and sealed suites](figures/benchmark_progression.png)

[All eight metrics](docs/BENCHMARKS.md) · [Aggregate counts](docs/benchmark_aggregates.json) · [Evaluation instructions](evaluation/README.md)

On color development pages, named-pair F1 rose from 0.2676 to 0.3059. On gray pages, coordinate-pair F1 rose from 0.0495 to 0.1220 while reference F1 fell from 0.5811 to 0.4068. Earlier gray configurations used a second model. The sealed v12 aggregate is unavailable.

## Generality and freeze

The [audit](docs/GENERALITY_AUDIT.md) covers static checks, memory regression tests and strong hue-rotation robustness of the tested layer masks. External coordinate-pair F1 fell from 0.8530 to 0.7487 under a 120° rotation. The pipeline remains sensitive to rendering changes.

[Freeze manifest](FREEZE_HASHES_V13_2.txt) SHA-256  
`b2309e3a256bf80b419e1343ad9a70c6f29014dbb4600531da8d6bb803199da3`

## Production limits

On the sealed set, coordinate-pair precision was **0.8907** and recall was **0.3002**. The reader recovered 1,874 of 6,243 physical pairs and 521 named pairs. No page was physically or electrically exact. A missing wire can disconnect an entire branch, and a single false junction can join unrelated nets.

Use CircuitRead for assisted transcription. Review each terminal, pin number, crossing and power connection against the drawing. A report with no critical flag can still contain incorrect connections. Do not use the output directly for fabrication or automatic electrical sign-off.

## Citation and license

Cite *CircuitRead Universal, v13.2* (2026), [source repository](https://github.com/ZhangJ83/circuit-ocr-paddle), commit, model digests and suite. Code is available under [Apache 2.0](LICENSE). Checkpoint and sample rights require separate review. See the [model card](MODEL_CARD.md).
