# Generality audit

## Frozen inputs

The v13.2 [manifest](../FREEZE_HASHES_V13_2.txt) records 12 Python files and the U-Net checkpoint. SHA-256 of the manifest is `b2309e3a256bf80b419e1343ad9a70c6f29014dbb4600531da8d6bb803199da3`. The checkpoint is verified separately from the code distribution. The public evaluator entry point runs the identical frozen file in the inference package. The scorer functions were compared with their pre-sprint syntax trees.

## Checks and limits

- Static lint passed before freeze. It checks selected hardcoded identifiers, legacy imports and fixed-color patterns. It cannot prove generalization.
- Eight real development schematics at 60°, 120° and 240° gave a minimum role-mask IoU of 0.994683 across 24 comparisons. This isolated layer test used the grayscale projection and no detector boxes. It supports strong hue-rotation robustness for the tested masks. OCR and end-to-end connectivity still change with hue.
- Standalone Markdown round-trip and all three protocol tests passed, including an interpreter without site packages.
- The cropped-mask regression stored 133,920 bytes for 744 entities. Page-sized equivalents would occupy 1,170,210,816 bytes, a factor of 8,738 for those buffers. This ratio does not describe total process memory.
- Simulated load, inference, offload and CUDA restoration failures exercised the optional fallback. The large color stress drawing finished without a memory error but yielded no valid connections.
- The model uses geometry and learned evidence without part-specific symbol templates or routing by benchmark identity. The evaluator contains suite selection and forbidden-literal checks. The sealed run produced one aggregate file, 27 pages and zero page errors.

## Evidence boundary

Strong results on selected pages do not establish broad cross-EDA reliability. The gray reference regression, hue sensitivity and low sealed recall are documented in [benchmarks](BENCHMARKS.md). Preserve an independent project-disjoint set for future confirmation.
