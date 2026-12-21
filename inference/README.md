# Image inference

Install with `python -m pip install ".[inference]"` from the repository root. Use a PyTorch build appropriate for your machine. The official run used Python 3.10, PyTorch 2.5.1, Transformers 5.13.1 and RapidOCR 1.4.4. For CUDA text detection the run used ONNX Runtime GPU 1.22.0 with `CIRCUITREAD_DET_CUDA=1`. Leave the variable unset for CPU text detection. Small numerical differences can change OCR and topology.

## Trusted local layout

```text
weights/
  1.0-Mix/
    release.json
    backbone/
    topology.safetensors
    ... checkpoint Python modules and remaining manifest files
  v13_geom_unet_best.pt
  1218-0333/     optional legacy bundle
```

Set `CIRCUITREAD_WEIGHTS` to change the weights root. The U-Net loader accepts `--geom-checkpoint`, `CIRCUITREAD_GEOM_CKPT`, or a file in the weights root. With `CIRCUITREAD_ARCHIVE` set, it also checks the standard local training archive. The model bundles contain executable code. Verify them using the [local verifier](../huggingface/verify_weights.py) and independently trusted manifests.

## Run

```sh
circuitread board.png --batch 4 --geom-routes all --out results
circuitread pages/ --batch 4 --no-html --out results
```

The reader accepts a file or directory. Open the HTML locally to inspect terminals. Keep reports private. Use one pipeline per process because checkpoint modules share names. Process GPU calls serially.

The default routes cover color evidence, monochrome geometry and fused-color rescue. Use `--geom-routes mono,fused` to omit routine color evidence, or `--no-geom` to disable the U-Net. Legacy `--neural-maps` requests stitched VLM outputs. Without an active geometry checkpoint the legacy gray fallback may load a second model unless `--no-gray-fallback` is supplied. Monitor startup and fallback warnings.

The [example outputs](examples/sample_outputs/) are archived v11 predictions. Verify every net against the original drawing.
