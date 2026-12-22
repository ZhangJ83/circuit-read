# CircuitRead

**Schematic image → editable circuit graph → offline review**  
v15.5 · Python package 0.15.0 · Apache-2.0 code

CircuitRead reads reference designators and values, traces candidate nets, and records evidence for every terminal. Open the [offline example](inference/examples/sample_outputs/vedderb_bldc_top.html) locally to highlight a net and inspect its pins. The example is a v11 prediction with 11 components and 37 review flags.

![Adaptive layer separation, learned geometry, local OCR, global matching and human review](figures/architecture.svg)

## Quickstart

The [Markdown protocol](protocol/README.md) uses only the standard library. Try it without model weights.

```sh
python -m pip install .
python -c "from pathlib import Path; from circuitread_protocol.md_protocol import parse_markdown; print(parse_markdown(Path('protocol/tests/golden_sample.md').read_text(encoding='utf8'))['metadata'])"
```

For inference, obtain trusted local weights and follow the [bundle layout](inference/README.md). This repository contains checksums and code. Model weights are distributed separately from this code.

```sh
python -m pip install ".[inference]"
python huggingface/verify_weights.py weights --only CircuitRead-1.4-Mix --only v14_instance_unet_best.pt
circuitread board.png --checkpoint CircuitRead-1.4-Mix --geom-checkpoint weights/v14_instance_unet_best.pt --geom-routes all --batch 4 --out results
```

```python
from circuitread_universal.api import CircuitReadUniversalPipeline

reader = CircuitReadUniversalPipeline(
    checkpoint="CircuitRead-1.4-Mix", geom_checkpoint="weights/v14_instance_unet_best.pt",
    geom_routes="all", batch_size=4,
)
result = reader.process_file("board.png")
print(result["markdown"])
print(result["doc"]["review_flags"])
```

The CLI writes Markdown, structured JSON and an HTML viewer that embeds the source image. Keep reports private when drawings are confidential. See [export options](docs/EXPORTS.md) for semantic SVG, SPICE and BOM output.

## Interactive Web Demo (Local & HuggingFace Spaces)

Install with `python -m pip install -r demo/requirements.txt` in a fresh environment. Launch from the repository root.

```sh
python demo/app.py
```

Explore three recorded FiveVolt examples without weights. Compare the input and editable SVG, inspect review flags, and download Markdown, SPICE, BOM, JSON and SVG together.

For live recognition, set `CIRCUITREAD_MODEL_PATH` to the trusted `CircuitRead-1.4-Mix` directory and `CIRCUITREAD_GEOM_CKPT` to `v14_instance_unet_best.pt`, or use the [default weights layout](inference/README.md). For opt-in Hub downloads and GPU setup, follow the [three-step Spaces guide](demo/README_SPACES.md).

## How it works

The [image pipeline](docs/ARCHITECTURE.md) normalizes the page polarity, traces wires, and reads component and pin captions. The solver checks proposed connections against visible strokes, junctions and component boundaries. Repeated symbols on the same page can help resolve ambiguous contacts. Review flags identify inferred pin numbers and uncertain assignments.

## Official benchmarks

The v15 column reports the frozen v15.5 solver with the v14 weights. On 20 inverted pages, all eight metrics matched the corresponding color scores. The original and hue-rotated external suites also had identical aggregate scores.

Each cell gives reference, electrical pair and coordinate pair micro-F1 in percent. A dash means no complete result is available. Earlier style probes used four pages. The v14 style suites used 20.

|Suite|v10|v11|v12|v13.2|v14|v15|
|---|---|---|---|---|---|---|
|dev20_color|74.64 / 15.49 / 28.14|75.69 / 16.16 / 28.88|77.68 / 26.76 / 51.11|80.06 / 30.59 / 52.22|82.47 / 59.16 / 72.37|94.84 / 87.73 / 87.59|
|dev20_gray|47.93 / 1.59 / 3.76|48.61 / 1.54 / 3.73|58.11 / 3.29 / 4.95|40.68 / 4.87 / 12.20|78.00 / 42.12 / 51.34|93.91 / 80.25 / 81.90|
|dark_mode|—|—|—|76.00 / 46.62 / 62.42|50.42 / 3.16 / 6.99|94.84 / 87.73 / 87.59|
|external2|81.69 / 13.24 / 65.44|81.69 / 11.97 / 71.13|81.69 / 20.17 / 85.30|81.69 / 23.05 / 85.30|81.69 / 20.67 / 88.83|82.86 / 53.89 / 100.00|
|external2_hue120|81.69 / 10.64 / 70.21|81.69 / 11.00 / 74.23|81.69 / 17.80 / 74.87|81.69 / 17.80 / 74.87|81.69 / 15.83 / 75.46|82.86 / 53.89 / 100.00|
|low_sat_30|—|—|—|76.92 / 45.47 / 22.82|70.57 / 40.90 / 42.99|—|
|jpeg80|—|—|—|87.59 / 49.77 / 75.49|77.31 / 51.04 / 68.95|—|
|test27_blind|70.03 / 9.45 / 35.93|70.54 / 10.41 / 39.59|—|71.52 / 12.48 / 44.90|76.13 / 14.28 / 47.56|78.44 / 22.89 / 48.61|

[Full metrics and exact matches](docs/BENCHMARKS.md) | [Aggregate counts](docs/benchmark_aggregates.json) | [Evaluation instructions](evaluation/README.md)

## Generality and freeze

The open development and external suites informed solver changes. The sealed suite was evaluated once after the freeze, with aggregate output only. The minimum mask IoU across 24 real hue rotations was 0.99468. These checks cover the tested renderings. Performance can change with other drawing conventions and scan quality.

[Audit](docs/GENERALITY_AUDIT.md) | [Freeze manifest](FREEZE_HASHES_V15.txt) | [Model metadata](FREEZE_METADATA_V15.json) | [Weight manifests](huggingface/WEIGHT_MANIFEST.json)

The manifest uses paths relative to the archived evaluation snapshot. Its top-level Python files correspond to `inference/circuitread_universal/` here. The archive also records the evaluation environment and scoring dependencies. The SHA-256 digest of the manifest is `61ca32a1cf01cf86c11fb1f925c8ffd98d06eb44facec171774fc7ec20893e39`.

## Production limits

The sealed evaluation recovered 986 of 6,243 named pairs and 2,094 of 6,243 physical pairs. Named-pair F1 was 22.89% and physical-pair F1 was 48.61%. No sealed page was electrically or physically exact. Hidden reference designators, ambiguous pin order, missed wires and incorrect junctions can all change a netlist.

Use CircuitRead for assisted transcription. Review each terminal, pin number, crossing and power connection against the drawing. A report with no critical flag can still contain incorrect connections. Do not use the output directly for fabrication or automatic electrical sign-off.

## Citation and license

Cite *CircuitRead Universal, v15.5* (2026), [source repository](https://github.com/ZhangJ83/circuit-ocr-paddle), commit, model digests and suite. Code is available under [Apache 2.0](LICENSE). Checkpoint and sample rights require separate review. See the [model card](MODEL_CARD.md).
