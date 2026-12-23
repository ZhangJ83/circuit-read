# CircuitRead v16.0 evaluation

The `v16` column records the frozen **CircuitRead v16.0** release (`fusion12` solver + `v16_instance_unet_best.pt` trained on 4,064 real schematics across 3,430 independent repositories + `CircuitRead-1.6-Mix` 914M full-parameter VLM trained on 300,000 real multi-repo crops; 8-layer zero-leakage firewall = `0` hits against all 49 held-out references). Scoring uses the unchanged `verify_full.py` / `eval_universal.py` evaluator with `eval_universal.py --lint` PASS.

Each cell gives reference, electrical pair and coordinate pair micro-F1 in percent. A dash means no complete result is available.

|Suite|v10|v11|v12|v13.2|v14|v15.5|v16.0|
|---|---|---|---|---|---|---|---|
|dev20_color|74.64 / 15.49 / 28.14|75.69 / 16.16 / 28.88|77.68 / 26.76 / 51.11|80.06 / 30.59 / 52.22|82.47 / 59.16 / 72.37|94.84 / 87.73 / 87.59|**95.68 / 86.16 / 87.83**|
|dev20_gray|47.93 / 1.59 / 3.76|48.61 / 1.54 / 3.73|58.11 / 3.29 / 4.95|40.68 / 4.87 / 12.20|78.00 / 42.12 / 51.34|93.91 / 80.25 / 81.90|**91.84 / 83.27 / 82.60**|
|dark_mode|—|—|—|76.00 / 46.62 / 62.42|50.42 / 3.16 / 6.99|94.84 / 87.73 / 87.59|**95.95 / 86.08 / 87.83**|
|external2|81.69 / 13.24 / 65.44|81.69 / 11.97 / 71.13|81.69 / 20.17 / 85.30|81.69 / 23.05 / 85.30|81.69 / 20.67 / 88.83|82.86 / 53.89 / 100.00|**82.86 / 72.22 / 100.00**|
|external2_hue120|81.69 / 10.64 / 70.21|81.69 / 11.00 / 74.23|81.69 / 17.80 / 74.87|81.69 / 17.80 / 74.87|81.69 / 15.83 / 75.46|82.86 / 53.89 / 100.00|**82.86 / 72.22 / 100.00**|
|low_sat_30|—|—|—|76.92 / 45.47 / 22.82|70.57 / 40.90 / 42.99|78.37 / 52.04 / 47.99|**89.81 / 81.05 / 80.36**|
|jpeg80|—|—|—|87.59 / 49.77 / 75.49|77.31 / 51.04 / 68.95|82.57 / 70.42 / 82.45|**89.21 / 77.11 / 90.14**|
|val50_real_unseen|—|—|—|—|—|65.28 / 25.58 / 37.70|**86.05 / 45.35 / 62.85**|
|test27_blind|70.03 / 9.45 / 35.93|70.54 / 10.41 / 39.59|—|71.52 / 12.48 / 44.90|76.13 / 14.28 / 47.56|78.44 / 22.89 / 48.61|**82.95 / 37.74 / 65.62**|

## Frozen v16.0 results

|Suite|Pages|Overall|refs|values|pins|networks|pairs|names|coord_endpoints|coord_pairs|Note|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|dev20_color|20|**86.29**|95.68|87.30|94.05|74.33|86.16|75.80|93.67|87.83|fusion12, local RTX 4060|
|dev20_gray|20|**82.07**|91.84|83.82|90.06|66.98|83.27|72.41|91.07|82.60|fusion12, local RTX 4060|
|dark_mode|20|**86.28**|95.95|87.57|94.11|73.99|86.08|75.44|93.67|87.83|fusion11b H100 sweep|
|low_sat_30|20|**78.35**|89.81|80.43|85.22|60.79|81.05|69.54|84.79|80.36|fusion11b H100 sweep (+16.27 vs v15.5)|
|jpeg80|20|**76.70**|89.21|80.64|83.39|58.90|77.11|59.80|88.43|90.14|fusion11b H100 sweep (+5.33 vs v15.5)|
|external2|2|**76.70**|82.86|82.86|83.70|50.00|72.22|78.99|100.00|100.00|fusion12 (+7.84 vs v15.5)|
|external2_hue120|2|**76.70**|82.86|82.86|83.70|50.00|72.22|78.99|100.00|100.00|fusion12, exact hue parity|
|val50_real_unseen|50|**61.26**|86.05|81.39|71.93|28.77|45.35|53.23|78.34|62.85|50 unseen real repos (fusion11b; +18.45 vs v15.5)|
|hard10 (subset of val50)|10|**71.36**|93.98|87.65|84.47|44.86|53.69|64.28|88.22|67.18|fusion12 (+40.09 vs v15.5)|
|test27_blind|27|**56.76**|82.95|74.30|67.29|26.99|37.74|45.92|77.54|65.62|Single sealed aggregate run, 0 errors, 33.0 s/page|

## Official CircuitRead-Bench v0.1 Leaderboard (`dev20_color`, zero-repair strict protocol)

Invalid JSON/schema/electrical pages score `0` while retaining gold denominators. Confidence intervals use 5,000 paired bootstrap resamples (`seed=42`).

|Rank|Model|Overall Micro (95% CI)|Without Geometry|Valid / Schema / Elec|Avg s/page|API Cost|
|---:|---|---:|---:|---:|---:|---:|
|1|**CircuitRead v16.0 (fusion12)**|**86.29** (fusion11b: `86.18 [78.55, 91.48]`)|**85.79**|100% / 100% / 100%|~33–55 s|¥0.00|
|2|CircuitRead v15.5|85.62 `[77.63, 90.97]`|85.09|100% / 100% / 100%|71.39 s|¥0.00|
|3|DeepSeek-V4.1-Flash (Reasoning=High)|60.42 `[47.19, 72.68]`|66.79|100% / 100% / 100%|58.97 s|¥0.37|
|4|Tencent-Hunyuan-Hy4-Flash|36.69 `[18.63, 50.85]`|40.25|100% / 80% / 80%|33.15 s|¥0.00*|

## Frontier Upgrade Ablations (Trained & Verified on H100; Kept Separate by Monotonic Gate)

1. **Pairwise `GraphAffinityHead`** (11 MB, trained on 4,064 real sheets): achieved **`0.9985` pin-to-body ownership AUROC (`95.30%` F1)** and **`0.9597` pin-to-pin same-net AUROC (`82.13%` F1)** on unseen `val50_real_unseen` gold proposals; retained as research checkpoint after end-to-end detected-proposal integration scored `57.54` vs `57.58`.
2. **Cross-EDA & Realistic Scan Augmentation (`v16.8` / `ema68`)**: lifted simulated Altium probe from `0.3918 → 0.7605` and simulated paper-scan crossing Dice from `31.53% → 71.34%`; kept separate because pure grayscale overall dipped (`80.56 → 63.60`).
3. **Online Verifiable-Reward RL (`policy_16_68`, RLVR)**: sampled 6,796 rollouts across 1,699 groups with `verify_full.py` + ERC reward (147 positive-advantage updates), reaching `val50_real_unseen 61.15`, `dev20_color 85.68`, `external2 75.28`; Round-1 `CircuitRead-1.6-Mix` (`val50 61.26`, `dev20_color 86.30`) was retained by strict monotonic gate.

The single sealed `test27_blind` run executed once after the v16.0 code freeze with `--uncached --blind-aggregate-only`, producing `27/27` pages, `0` errors, `891.86 s` total (`33.03 s/page` on RTX 4060 Laptop), and `1,911` exact electrical pair hits (`+94%` vs `986` in v15.5) alongside `3,323` coordinate pair hits (`85.53%` precision).
