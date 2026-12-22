# CircuitRead Universal v14

**v15 inference update.** This model card describes the unchanged v14 checkpoints. See the [v15 evaluation](docs/BENCHMARKS.md) for results with the new solver.

The frozen reader combines **CircuitRead-1.4-Mix** with a 30.76M-parameter ten-channel geometry network. Use the output as a draft for manual review. Verify connectivity and component identity before downstream use.

## Local assets

| Asset | Bytes | SHA-256 |
|---|---:|---|
| 1.0-Mix | 1,841,030,184 | `eb3292b253f036a3a0931b17981f5ec58cb94ff9e9905601a25da3774e7d8d92` |
| CircuitRead-1.4-Mix | 1,841,030,595 | `bd345c582b157ebf041dfb25889402dd46f33beeea7fbe7d501f34e83cdc3dee` |
| 1218-0333 | 1,841,929,407 | `bca90b4f331e2bbcef427445a19cdf16da28441c40f2a0e47b86d0ea78ca5b10` |
| v14_instance_unet_best.pt | 123,088,698 | `ea9fd65f6106270f74522e072dba6ac5d5b0fed239232ec92415712d6afc10c5` |

For VLM bundles the table lists the checkpoint identifier from release metadata. The per-file manifests contain SHA-256 digests of the actual files. The geometry digest covers the checkpoint file. Bundles include executable Python. Verify provenance before loading. This repository distributes code and checksums only.

## Training and selection

The geometry network used 396 vector sources, dense pin oversampling and random scale changes. The 913,865,096-parameter CircuitRead model was post-trained from 1.0-Mix on isolated fields and component contexts. Training, validation and sealed data were separated by the preparation firewall. Undisclosed upstream pretraining data could not be audited.

| Held-out crop task | n | 1.0-Mix | 1.4-Mix |
|---|---:|---:|---:|
| dark | 512 | 83.59% | 95.70% |
| gray | 512 | 85.35% | 96.09% |
| color | 512 | 87.30% | 96.68% |
| rotated | 512 | 54.10% | 95.31% |
| jpeg | 512 | 82.23% | 95.51% |
| context | 512 | 0.00% | 62.70% |

These are exact generated JSON matches. Context requires a complete reference, value and ordered list of pin numbers. The JPEG probe recompresses a subset, so rows are not independent. The protocol requires broad held-out improvements to replace the OCR reader. The selected candidate is a 2,400-step full-parameter rehearsal run initialized from a blend of 45% step 4,000 and 55% 1.0-Mix.

## Limitations

The native source pool is concentrated in a small number of design families. Small symbols, nearby text, rotations and ambiguous crossings can still cause merged components, missing terminals or false connections. A valid SVG encodes the predicted graph and can disagree with the drawing. Checkpoint distribution rights require separate review.
