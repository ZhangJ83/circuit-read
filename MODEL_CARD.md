# CircuitRead Universal v16.0

The frozen **CircuitRead v16.0** release pairs **CircuitRead-1.6-Mix** (913.9M full-parameter VLM) with **v16_instance_unet_best.pt** (30.76M-parameter ten-channel geometry & instance-offset U-Net) and the `fusion12` universal solver (`eval_universal.py --lint` PASS). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/LEADERBOARD.md](docs/LEADERBOARD.md) for complete evaluation results. Use outputs as drafts for engineering review and verify connectivity and component identity before downstream simulation or layout.

## Local assets (SHA-256 manifests)

| Asset | Bytes | SHA-256 |
|---|---:|---|
| **CircuitRead-1.6-Mix** | 1,841,135,809 | `e7587c0cb1ce5883431f57266f78a500071dfd30631e3bffa7120bb068857c7e` |
| **v16_instance_unet_best.pt** | 123,079,264 | `7bd02bb3a1c13be1c589823741646e4c719f7902c855add73086d356d6c3e6e7` |
| CircuitRead-1.4-Mix (legacy) | 1,841,030,595 | `bd345c582b157ebf041dfb25889402dd46f33beeea7fbe7d501f34e83cdc3dee` |
| v14_instance_unet_best.pt (legacy) | 123,088,698 | `ea9fd65f6106270f74522e072dba6ac5d5b0fed239232ec92415712d6afc10c5` |
| 1.0-Mix (legacy) | 1,841,030,184 | `eb3292b253f036a3a0931b17981f5ec58cb94ff9e9905601a25da3774e7d8d92` |

For VLM bundles the table lists the checkpoint digest from `release.json`, and `huggingface/<bundle>.manifest.json` stores per-file SHA-256 digests verified by `huggingface/verify_weights.py`. Bundles include executable Python; verify provenance before loading. This repository distributes code and checksums only (no weight binaries).

## v16.0 Training and zero-leakage firewall

- **Real multi-repository dataset**: Expanded from the single-cluster v14 source pool to **4,082 unique real schematics across 3,430 independent open-source repositories** (4,064 dense 10-channel targets at `1,024` px and 300,000 real multi-repository OCR crops).
- **8-layer zero-leakage firewall**: Verified **0 retained matches** against all 49 held-out reference pages (20 validation, 27 sealed test, 2 external) across `dHash <= 4`, filename, native SHA-256, origin, PNG, project aliases, SVG, and 4-round canonical topology.
- **Geometry frontend (`v16_instance_unet_best.pt`)**: 23,000 BF16 updates at `1,024` px with dense-pin oversampling and vector crossing repair, reaching **91.68%** wire Dice, **77.70%** crossing Dice, and **72.25%** pin-tip Dice on 50 independent unseen repositories (`val50_real_unseen`).
- **VLM reader (`CircuitRead-1.6-Mix`)**: 12,500 BF16 full-parameter updates across 200k augmented multi-repo fields, 50k clean replays, and 50k component contexts:

| Unseen 50-repo OCR mode | n | v14 (`1.4-Mix`) | **v16 (`1.6-Mix`)** |
|---|---:|---:|---:|
| Color | 300 | 91.00% | **97.67%** |
| Grayscale | 300 | 90.00% | **97.67%** |
| Dark mode | 300 | 91.67% | **97.00%** |
| Rotated pins (90°/270°) | 293 | 94.54% | **97.95%** |
| JPEG-80 | 300 | 92.00% | **97.67%** |

## Limitations

Real training data remains predominantly KiCad-rendered vector schematics with domain-randomized styling. Ultra-dense 80–400 pin unfamiliar boards, hand-drawn sketches, distorted camera photos, and non-KiCad native proprietary formats can still exhibit missing terminals or false merges. Checkpoint distribution rights require separate review.
