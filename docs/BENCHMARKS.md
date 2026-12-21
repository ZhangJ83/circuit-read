# Official evaluation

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

## SVG fidelity

| Suite | Pages | Mean SSIM | Mean PSNR (dB) | Stroke IoU | XML valid | Graph round-trip |
|---|---:|---:|---:|---:|---:|---:|
| dev20_color | 20 | 0.8746 | 19.67 | 0.1596 | 100.0% | 100.0% |
| dev20_gray | 20 | 0.8750 | 20.14 | 0.1898 | 100.0% | 100.0% |
| external2 | 2 | 0.8841 | 19.85 | 0.1532 | 100.0% | 100.0% |
| external2_hue120 | 2 | 0.8843 | 19.84 | 0.1559 | 100.0% | 100.0% |
| dark_mode | 20 | 0.0678 | 0.57 | 0.2469 | 100.0% | 100.0% |
| low_sat_30 | 20 | 0.8754 | 19.97 | 0.1931 | 100.0% | 100.0% |
| jpeg80 | 20 | 0.8749 | 19.73 | 0.1685 | 100.0% | 100.0% |

The comparison uses RGB renderings with a maximum long edge of 1,536 pixels. Stroke IoU compares pixels whose largest channel difference from the median background exceeds 32 intensity levels. The renderer uses a white canvas and monochrome paths, which affects dark and color scores. Blank areas can inflate SSIM. XML checks cover syntax. Graph round-trip checks compare the reference, value and terminal-to-net tuples from the SVG with the predicted document.

## Evaluation scope

An initial attempt hit CUDA errors during decoder graph reuse. After scoping each graph to its own batch, all suites ran again from scratch. The H100 runs used uncached inference on the prepared development and external assets. The sealed test used a single local aggregate-only invocation after freeze. Development results informed solver design, including repeated pin rows and rail labels. The external smoke check also exercised the pipeline before freeze. Only the sealed aggregate is independent of this development process. No training examples came from these suites.

## Electrical metrics

The first eight scores are micro-F1. Exact columns count pages. The historical v12 sealed aggregate is unavailable.


### dev20_color

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v10 | 20 | 0.7464 | 0.6773 | 0.4501 | 0.0684 | 0.1549 | 0.0945 | 0.5611 | 0.2814 | 0 | 0 |
| v11 | 20 | 0.7569 | 0.6931 | 0.4522 | 0.0705 | 0.1616 | 0.1360 | 0.5661 | 0.2888 | 0 | 0 |
| v12 | 20 | 0.7768 | 0.6959 | 0.5162 | 0.1020 | 0.2676 | 0.1563 | 0.6437 | 0.5111 | 0 | 0 |
| v13.2 | 20 | 0.8006 | 0.7195 | 0.5680 | 0.1439 | 0.3059 | 0.1633 | 0.6784 | 0.5222 | 0 | 0 |
| v14 | 20 | 0.8247 | 0.7541 | 0.7403 | 0.4561 | 0.5916 | 0.2845 | 0.8002 | 0.7237 | 0 | 0 |

### dev20_gray

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v10 | 20 | 0.4793 | 0.4095 | 0.2436 | 0.0331 | 0.0159 | 0.0659 | 0.3436 | 0.0376 | 0 | 0 |
| v11 | 20 | 0.4861 | 0.4026 | 0.2471 | 0.0370 | 0.0154 | 0.0557 | 0.3473 | 0.0373 | 0 | 0 |
| v12 | 20 | 0.5811 | 0.4891 | 0.3338 | 0.0300 | 0.0329 | 0.0600 | 0.4084 | 0.0495 | 0 | 0 |
| v13.2 | 20 | 0.4068 | 0.3441 | 0.1716 | 0.0289 | 0.0487 | 0.0580 | 0.2217 | 0.1220 | 0 | 0 |
| v14 | 20 | 0.7800 | 0.7000 | 0.6947 | 0.3802 | 0.4212 | 0.2332 | 0.7240 | 0.5134 | 0 | 0 |

### external2

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v10 | 2 | 0.8169 | 0.7324 | 0.6531 | 0.0750 | 0.1324 | 0.2444 | 0.9167 | 0.6544 | 0 | 0 |
| v11 | 2 | 0.8169 | 0.7324 | 0.6531 | 0.0769 | 0.1197 | 0.3061 | 0.9167 | 0.7113 | 0 | 0 |
| v12 | 2 | 0.8169 | 0.7606 | 0.7283 | 0.1429 | 0.2017 | 0.2917 | 0.9778 | 0.8530 | 0 | 0 |
| v13.2 | 2 | 0.8169 | 0.7606 | 0.7609 | 0.1429 | 0.2305 | 0.3542 | 0.9778 | 0.8530 | 0 | 0 |
| v14 | 2 | 0.8169 | 0.7324 | 0.7609 | 0.1481 | 0.2067 | 0.3208 | 0.9778 | 0.8883 | 0 | 0 |

### external2_hue120

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v10 | 2 | 0.8169 | 0.7324 | 0.6526 | 0.0822 | 0.1064 | 0.1915 | 0.9247 | 0.7021 | 0 | 0 |
| v11 | 2 | 0.8169 | 0.7324 | 0.6526 | 0.0845 | 0.1100 | 0.2745 | 0.9247 | 0.7423 | 0 | 0 |
| v12 | 2 | 0.8169 | 0.7606 | 0.7222 | 0.1538 | 0.1780 | 0.2342 | 0.9545 | 0.7487 | 0 | 0 |
| v13.2 | 2 | 0.8169 | 0.7606 | 0.7222 | 0.1538 | 0.1780 | 0.2342 | 0.9545 | 0.7487 | 0 | 0 |
| v14 | 2 | 0.8169 | 0.7324 | 0.7333 | 0.1509 | 0.1583 | 0.1802 | 0.9545 | 0.7546 | 0 | 0 |

### dark_mode

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v13.2 | 4 | 0.7600 | 0.7200 | 0.5592 | 0.1912 | 0.4662 | 0.3786 | 0.6196 | 0.6242 | — | — |
| v14 | 20 | 0.5042 | 0.4185 | 0.4076 | 0.1613 | 0.0316 | 0.0632 | 0.4096 | 0.0699 | 0 | 0 |

### low_sat_30

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v13.2 | 4 | 0.7692 | 0.7077 | 0.5731 | 0.1239 | 0.4547 | 0.2723 | 0.3668 | 0.2282 | — | — |
| v14 | 20 | 0.7057 | 0.6131 | 0.6698 | 0.4189 | 0.4090 | 0.2628 | 0.6515 | 0.4299 | 0 | 0 |

### jpeg80

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v13.2 | 4 | 0.8759 | 0.8759 | 0.6873 | 0.3214 | 0.4977 | 0.2245 | 0.7549 | 0.7549 | — | — |
| v14 | 20 | 0.7731 | 0.6975 | 0.6856 | 0.4039 | 0.5104 | 0.2496 | 0.7417 | 0.6895 | 0 | 0 |

### test27_blind

| Release | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. endpoints | Coord. pairs | Physical exact | Strict exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v10 | 27 | 0.7003 | 0.6098 | 0.4434 | 0.1392 | 0.0945 | 0.2346 | 0.6572 | 0.3593 | 0 | 0 |
| v11 | 27 | 0.7054 | 0.6124 | 0.4369 | 0.1481 | 0.1041 | 0.2392 | 0.6454 | 0.3959 | 0 | 0 |
| v13.2 | 27 | 0.7152 | 0.6154 | 0.4863 | 0.1204 | 0.1248 | 0.2701 | 0.6812 | 0.4490 | 0 | 0 |
| v14 | 27 | 0.7613 | 0.6903 | 0.5436 | 0.1178 | 0.1428 | 0.2892 | 0.6875 | 0.4756 | 0 | 0 |
