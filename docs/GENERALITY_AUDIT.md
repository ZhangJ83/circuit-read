# Generality audit

The [v14 freeze](../FREEZE_HASHES_V14.txt) covers the inference package, geometry weights and VLM release metadata. The evaluator and electrical verifier remain unchanged. Static lint checks fixed-color rules, identifiers and symbol-library dependencies. The pipeline relies on learned channels, image-specific clustering, geometry and OCR. No benchmark identifier selects a solver path.

The memory regression covers 744 synthetic entities. Real hue tests compare layer masks on eight development pages under three rotations. The geometry split includes train-only threshold calibration and held-out source validation. These checks do not guarantee generalization to every editor or scan.

The sealed evaluation uses an uncached, aggregate-only process. Only totals are included in [the published data](benchmark_aggregates.json). The Markdown codec runs without PyTorch. The SVG round-trip covers predicted component values and electrical terminal membership.
