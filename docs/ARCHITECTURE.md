# From pixels to candidate nets

**v15 changes.** The reader canonicalizes canvas polarity before detection, uses joint component reads for ambiguous evidence, checks aligned terminal and designator rows, and links repeated labels across wire segments. Low-yield layouts can invoke an offset-guided lead recovery pass. The [evaluation](BENCHMARKS.md) separates changes to the solver from the existing training results.

![Architecture](../figures/architecture.svg)

## Two sources of geometry

The 30,758,056-parameter ConvNeXt-style U-Net blends native-resolution tiles with a full-page view. It estimates wires, symbols, text, junctions, crossings and pin tips. Signed vectors associate pin tips and body pixels with component centers. A page-adaptive split uses learned evidence and physical runs to recover fine strokes. Center votes can separate fused components.

At uncertain four-way intersections, strong crossing evidence with weak junction support preserves separate paths. Strong unopposed junction evidence can recover a faint dot. T-junctions remain conductive. Geometric evidence determines clear cases.

## Choosing a graph

The monochrome path grows connected wire and symbol masks from confident ink and removes unsupported lettering. On collapsed color pages the solver compares connected terminals, device counts, stem concentration and fragment density. Repeated parallel terminal rows provide independent evidence. A gated three-quarter-scale read can compete with a fragmented reconstruction. The solver suppresses speculative connections on unresolved fused bodies.

## Reading and matching

A generic DBNet detector proposes text boxes. The CircuitRead reader processes isolated text and component crops. Repeated lead rows require consistent spacing and opposing strokes. The solver uses global assignments for references, values and remaining pin candidates. Ownership votes can reassign leads between neighboring bodies. Conflicting or missing text can trigger a second, higher-resolution read. A learned context response must agree with existing evidence before it fills missing pin numbers.

## Editable output

The graph determines terminal membership. Wire paths, symbol contours and fallback boxes use source-image coordinates. Each terminal stores reference, pin and net attributes. XML and electrical round-trip validation compare the drawing with the predicted document. The separate benchmark compares predictions with electrical ground truth.
