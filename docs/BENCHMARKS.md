# Official evaluation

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

## Metric definitions and run conditions

The frozen v13.2 run used 1.0-Mix, the geometry U-Net on all routes, region checks, batch size four, one RTX 4060 Laptop GPU and the CUDA text detector. The run disabled inference caches and legacy stitched maps. The public suites reused model weights and execution graphs. A separate process ran the entire sealed suite once in aggregate-only mode. It returned 27 pages and zero page errors.

The older rows come from archived official summaries. Earlier gray runs used 1218-0333 for geometry and 1.0-Mix for OCR. The gray comparison therefore measures the entire configuration change. The two external sheets share their contents with the hue-rotated set. Style probes use the same four development sheets under inversion, 30% saturation and JPEG quality 80. They are small sensitivity checks, not independent test samples. Historical 20-page JPEG runs have a different denominator and are excluded.

Micro-F1 equals twice the pooled hit count divided by the sum of pooled predictions and references. Values are shown at the evaluator's four-decimal precision. Named pairs require electrical terminal identities. The coordinate metric greedily matches terminals one-to-one within eight grid units before scoring connectivity. This allows geometrically correct links on anonymous components.

The empty-output probe used a synthetic blank and two external images that previously yielded empty results. The blank and one external image produced zero components and both triggered the critical `empty_or_degenerate_extraction` flag. The other image produced three components and 14 terminals without the flag. Its correctness is unverified. This check measures detection of empty output only.

## Complete micro-F1 results

| Suite | Revision | Pages | Refs | Values | Pins | Networks | Pairs | Names | Coord. ends | Coord. pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev20_color | v10 | 20 | 0.7464 | 0.6773 | 0.4501 | 0.0684 | 0.1549 | 0.0945 | 0.5611 | 0.2814 |
| dev20_color | v11 | 20 | 0.7569 | 0.6931 | 0.4522 | 0.0705 | 0.1616 | 0.1360 | 0.5661 | 0.2888 |
| dev20_color | v12 | 20 | 0.7768 | 0.6959 | 0.5162 | 0.1020 | 0.2676 | 0.1563 | 0.6437 | 0.5111 |
| dev20_color | v13.2 | 20 | 0.8006 | 0.7195 | 0.5680 | 0.1439 | 0.3059 | 0.1633 | 0.6784 | 0.5222 |
| dev20_gray | v10 | 20 | 0.4793 | 0.4095 | 0.2436 | 0.0331 | 0.0159 | 0.0659 | 0.3436 | 0.0376 |
| dev20_gray | v11 | 20 | 0.4861 | 0.4026 | 0.2471 | 0.0370 | 0.0154 | 0.0557 | 0.3473 | 0.0373 |
| dev20_gray | v12 | 20 | 0.5811 | 0.4891 | 0.3338 | 0.0300 | 0.0329 | 0.0600 | 0.4084 | 0.0495 |
| dev20_gray | v13.2 | 20 | 0.4068 | 0.3441 | 0.1716 | 0.0289 | 0.0487 | 0.0580 | 0.2217 | 0.1220 |
| external2 | v10 | 2 | 0.8169 | 0.7324 | 0.6531 | 0.0750 | 0.1324 | 0.2444 | 0.9167 | 0.6544 |
| external2 | v11 | 2 | 0.8169 | 0.7324 | 0.6531 | 0.0769 | 0.1197 | 0.3061 | 0.9167 | 0.7113 |
| external2 | v12 | 2 | 0.8169 | 0.7606 | 0.7283 | 0.1429 | 0.2017 | 0.2917 | 0.9778 | 0.8530 |
| external2 | v13.2 | 2 | 0.8169 | 0.7606 | 0.7609 | 0.1429 | 0.2305 | 0.3542 | 0.9778 | 0.8530 |
| external2_hue120 | v10 | 2 | 0.8169 | 0.7324 | 0.6526 | 0.0822 | 0.1064 | 0.1915 | 0.9247 | 0.7021 |
| external2_hue120 | v11 | 2 | 0.8169 | 0.7324 | 0.6526 | 0.0845 | 0.1100 | 0.2745 | 0.9247 | 0.7423 |
| external2_hue120 | v12 | 2 | 0.8169 | 0.7606 | 0.7222 | 0.1538 | 0.1780 | 0.2342 | 0.9545 | 0.7487 |
| external2_hue120 | v13.2 | 2 | 0.8169 | 0.7606 | 0.7222 | 0.1538 | 0.1780 | 0.2342 | 0.9545 | 0.7487 |
| dark_mode | v13.2 | 4 | 0.7600 | 0.7200 | 0.5592 | 0.1912 | 0.4662 | 0.3786 | 0.6196 | 0.6242 |
| low_sat_30 | v13.2 | 4 | 0.7692 | 0.7077 | 0.5731 | 0.1239 | 0.4547 | 0.2723 | 0.3668 | 0.2282 |
| jpeg80 | v13.2 | 4 | 0.8759 | 0.8759 | 0.6873 | 0.3214 | 0.4977 | 0.2245 | 0.7549 | 0.7549 |
| test27_blind | v10 | 27 | 0.7003 | 0.6098 | 0.4434 | 0.1392 | 0.0945 | 0.2346 | 0.6572 | 0.3593 |
| test27_blind | v11 | 27 | 0.7054 | 0.6124 | 0.4369 | 0.1481 | 0.1041 | 0.2392 | 0.6454 | 0.3959 |
| test27_blind | v13.2 | 27 | 0.7152 | 0.6154 | 0.4863 | 0.1204 | 0.1248 | 0.2701 | 0.6812 | 0.4490 |

[Machine-readable counts](benchmark_aggregates.json) include precision, recall and timings where recorded. Rounding follows the scorer. The historical v12 blind result is unavailable and no additional sealed evaluation was performed.

## Interpretation

On the sealed set, coordinate-pair precision was **0.8907** and recall was **0.3002**. The reader recovered 1,874 of 6,243 physical pairs and 521 named pairs. No page was physically or electrically exact. A missing wire can disconnect an entire branch, and a single false junction can join unrelated nets.

Use CircuitRead for assisted transcription. Review each terminal, pin number, crossing and power connection against the drawing. A report with no critical flag can still contain incorrect connections. Do not use the output directly for fabrication or automatic electrical sign-off.

The gray reader missed printed references and sometimes split large symbols. In the color stress case, memory handling succeeded but the reader could not support any wire-pair claims. Recovered coordinate links alone cannot establish correct pin identities.
