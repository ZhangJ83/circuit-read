# Image inference

**v15 inference.** The weight bundle is unchanged. See [export notes](../docs/EXPORTS.md) for the optional circuit netlist and bill of materials.

Install with `python -m pip install ".[inference]"` from the repository root. Use a PyTorch build appropriate for your machine. Cloud inference used Python 3.10, PyTorch 2.14.1, Transformers 5.13.1, OpenCV contrib and RapidOCR. The sealed evaluator used the local GPU. Hardware and library differences can affect recognition.

## Trusted local layout

```text
weights/
  CircuitRead-1.4-Mix/
    release.json
    backbone/
    topology.safetensors
    ... checkpoint Python modules and remaining manifest files
  v14_instance_unet_best.pt
  1218-0333/     optional legacy bundle
```

Set `CIRCUITREAD_WEIGHTS` to change the weights root. The U-Net loader accepts `--geom-checkpoint`, `CIRCUITREAD_GEOM_CKPT`, or a file in the weights root. With `CIRCUITREAD_ARCHIVE` set, it also checks the standard local training archive. The model bundles contain executable code. Verify them using the [local verifier](../huggingface/verify_weights.py) and independently trusted manifests.

## Run

```sh
circuitread board.png --batch 4 --svg --geom-routes all --out results
circuitread pages/ --batch 4 --no-html --out results
```

The reader accepts a file or directory. Open the HTML locally to inspect terminals. Keep reports private. Use one pipeline per process because checkpoint modules share names. Process GPU calls serially.

The default routes cover color evidence, monochrome geometry and fused-color rescue. Use `--geom-routes mono,fused` to omit routine color evidence, or `--no-geom` to disable the U-Net. Legacy `--neural-maps` requests stitched VLM outputs. Without an active geometry checkpoint the legacy gray fallback may load a second model unless `--no-gray-fallback` is supplied. Monitor startup and fallback warnings.

The [example outputs](examples/sample_outputs/) are archived v11 predictions. Verify every net against the original drawing.


## Editable outputs

Pass `--svg` for five layers named wires, junctions, components, pins and labels. The API returns `svg`, `netlist`, `markdown` and `doc`. The SVG groups carry electrical identity in `data-ref`, `data-val`, `data-pin` and `data-net`. The .net file uses legacy S-expressions for connectivity. Footprints, device models and simulation parameters require manual completion.
