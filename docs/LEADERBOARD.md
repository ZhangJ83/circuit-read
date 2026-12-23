# CircuitRead-Bench v0.1

Validation · one prediction per page · zero repair · higher scores rank first.

Invalid pages have zero hits and retain the gold denominators. Both intervals use 5,000 paired page resamples with seed 42. Scores and validity rates are percentages.

## Overall

| Model | Micro (95% CI) | Macro (95% CI) | Without geometry | Failed pages |
|---|---:|---:|---:|---:|
| CircuitRead | 86.29 [78.72, 91.53] | 77.64 [71.29, 83.81] | 85.80 | 0 |
| DeepSeek-V4.1-Flash | 60.42 [47.19, 72.68] | 62.82 [57.30, 68.28] | 66.79 | 0 |
| Tencent-Hunyuan-Hy4-Flash | 36.69 [18.63, 50.85] | 31.81 [22.53, 40.95] | 40.25 | 4 |

## Micro F1

| Model | refs | values | pins | networks | pairs | names | coord_endpoints | coord_pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CircuitRead | 95.68 | 87.30 | 94.05 | 74.33 | 86.16 | 75.80 | 93.67 | 87.83 |
| DeepSeek-V4.1-Flash | 76.12 | 64.44 | 92.09 | 68.21 | 53.72 | 38.77 | 5.39 | 0.72 |
| Tencent-Hunyuan-Hy4-Flash | 59.18 | 34.81 | 58.80 | 43.48 | 24.77 | 13.66 | 6.41 | 2.86 |

## Dimensions

| Model | refs (15%) | values (15%) | pins (15%) | connectivity (35%) | names (10%) | geometry (10%) |
|---|---:|---:|---:|---:|---:|---:|
| CircuitRead | 95.68 | 87.30 | 94.05 | 80.25 | 75.80 | 90.75 |
| DeepSeek-V4.1-Flash | 76.12 | 64.44 | 92.09 | 60.96 | 38.77 | 3.06 |
| Tencent-Hunyuan-Hy4-Flash | 59.18 | 34.81 | 58.80 | 34.13 | 13.66 | 4.64 |

## Reliability

| Model | Valid JSON | Schema valid | Electrical valid | CEM |
|---|---:|---:|---:|---:|
| CircuitRead | 100.00 | 100.00 | 100.00 | 0/20 |
| DeepSeek-V4.1-Flash | 100.00 | 100.00 | 100.00 | 0/20 |
| Tencent-Hunyuan-Hy4-Flash | 100.00 | 80.00 | 80.00 | 0/20 |

## Efficiency and cost

| Model | Total s | s/page | Peak VRAM MiB | API cost |
|---|---:|---:|---:|---:|
| CircuitRead | 1028.02 | 51.40 | 3688.08 | ¥0.00 |
| DeepSeek-V4.1-Flash | 1179.37 | 58.97 | unreported | unreported |
| Tencent-Hunyuan-Hy4-Flash | 663.00 | 33.15 | unreported | unreported |

Without geometry renormalizes the six electrical metrics to 100%. Local runtime sums synchronized page inference times with resident weights. Local VRAM measures peak PyTorch allocations and excludes ONNX Runtime. Manual wall time comes from each run configuration and can include concurrency.
