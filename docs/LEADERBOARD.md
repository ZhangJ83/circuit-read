# CircuitRead-Bench v0.1

Validation · one prediction per page · zero repair · higher scores rank first.

Invalid pages have zero hits and retain the gold denominators. Both intervals use 5,000 paired page resamples with seed 42. Scores and validity rates are percentages.

## Overall

| Model | Micro (95% CI) | Macro (95% CI) | Without geometry | Failed pages |
|---|---:|---:|---:|---:|
| CircuitRead v16 | 86.18 [78.55, 91.48] | 77.71 [71.10, 84.42] | 85.67 | 0 |
| CircuitRead v15.5 | 85.62 [77.63, 90.97] | 76.76 [70.11, 83.51] | 85.09 | 0 |
| DeepSeek-V4.1-Flash | 60.42 [47.19, 72.68] | 62.82 [57.30, 68.28] | 66.79 | 0 |
| Tencent-Hunyuan-Hy4-Flash | 36.69 [18.63, 50.85] | 31.81 [22.53, 40.95] | 40.25 | 4 |

## Micro F1

| Model | refs | values | pins | networks | pairs | names | coord_endpoints | coord_pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CircuitRead v16 | 95.68 | 87.30 | 94.05 | 74.10 | 85.93 | 75.44 | 93.67 | 87.83 |
| CircuitRead v15.5 | 94.84 | 87.23 | 93.43 | 70.91 | 87.73 | 74.94 | 93.15 | 87.59 |
| DeepSeek-V4.1-Flash | 76.12 | 64.44 | 92.09 | 68.21 | 53.72 | 38.77 | 5.39 | 0.72 |
| Tencent-Hunyuan-Hy4-Flash | 59.18 | 34.81 | 58.80 | 43.48 | 24.77 | 13.66 | 6.41 | 2.86 |

## Dimensions

| Model | refs (15%) | values (15%) | pins (15%) | connectivity (35%) | names (10%) | geometry (10%) |
|---|---:|---:|---:|---:|---:|---:|
| CircuitRead v16 | 95.68 | 87.30 | 94.05 | 80.02 | 75.44 | 90.75 |
| CircuitRead v15.5 | 94.84 | 87.23 | 93.43 | 79.32 | 74.94 | 90.37 |
| DeepSeek-V4.1-Flash | 76.12 | 64.44 | 92.09 | 60.96 | 38.77 | 3.06 |
| Tencent-Hunyuan-Hy4-Flash | 59.18 | 34.81 | 58.80 | 34.13 | 13.66 | 4.64 |

## Reliability

| Model | Valid JSON | Schema valid | Electrical valid | CEM |
|---|---:|---:|---:|---:|
| CircuitRead v16 | 100.00 | 100.00 | 100.00 | 0/20 |
| CircuitRead v15.5 | 100.00 | 100.00 | 100.00 | 0/20 |
| DeepSeek-V4.1-Flash | 100.00 | 100.00 | 100.00 | 0/20 |
| Tencent-Hunyuan-Hy4-Flash | 100.00 | 80.00 | 80.00 | 0/20 |

## Efficiency and cost

| Model | Total s | s/page | Peak VRAM MiB | API cost |
|---|---:|---:|---:|---:|
| CircuitRead v16 | 1097.13 | 54.86 | 3269.57 | ¥0.00 |
| CircuitRead v15.5 | 1427.82 | 71.39 | 3353.10 | ¥0.00 |
| DeepSeek-V4.1-Flash | 1179.37 | 58.97 | unreported | unreported |
| Tencent-Hunyuan-Hy4-Flash | 663.00 | 33.15 | unreported | unreported |

Without geometry renormalizes the six electrical metrics to 100%. Local runtime sums synchronized page inference times with resident weights. Local VRAM measures peak PyTorch allocations and excludes ONNX Runtime. Manual wall time comes from each run configuration and can include concurrency.
