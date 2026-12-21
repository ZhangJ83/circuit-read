# From pixels to candidate nets

![Architecture](../figures/architecture.svg)

## Two sources of geometry

Adaptive clustering separates likely wire, symbol and text layers. A grayscale projection supplies a second view of ink. The domain-randomized geometry U-Net has about 7.8 million parameters and was trained on 596 sheets. It blends overlapping tiles into full-resolution wire, symbol, pin, junction and crossing probabilities. The frontend shares this evidence within a page and releases it before reading crops.

At uncertain four-way intersections, strong crossing evidence with weak junction support preserves separate paths. Strong unopposed junction evidence can recover a faint dot. T-junctions remain conductive. Geometric evidence determines clear cases.

## Choosing a graph

The monochrome path grows connected wire and symbol masks from confident ink and removes unsupported lettering. On collapsed color pages the solver compares connected terminals, device counts, stem concentration and fragment density. Repeated parallel terminal rows provide independent evidence. A gated three-quarter-scale read can compete with a fragmented reconstruction. The solver suppresses speculative connections on unresolved fused bodies.

## Reading and matching

A generic DBNet detector proposes horizontal and rotated text crops. The default single VLM reads fields and checks component regions. Hungarian assignment considers distance, intervening bodies and the positions of pin captions. The solver groups candidate nets and flags duplicate references, ambiguous pins and empty extractions.

The default U-Net path suppresses the legacy neural-gray fallback. Explicit stitched-map mode may load another VLM. That mode parks the active model, clears cached CUDA graphs, collects unused objects and attempts a safe restore. Available host commit memory still limits large inputs.

## Review interface

JSON captures candidate components, terminals, nets and review flags. The Markdown codec validates a canonical round trip. The local viewer embeds the drawing and supports pin and net highlighting. The separate protocol package runs without PyTorch.
