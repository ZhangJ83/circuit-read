---
title: CircuitRead
emoji: 🔌
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
python_version: "3.10"
app_file: demo/app.py
suggested_hardware: l4x1
---

# CircuitRead schematic workbench

1. Create a Gradio Space. In the Space copy, put the YAML above at the very top of the root `README.md`. Keep the repository's `demo/` and `inference/` directories side by side. Copy `demo/requirements.txt` and `demo/packages.txt` to the Space root. See [Space configuration](https://huggingface.co/docs/hub/spaces-config-reference) and [dependencies](https://huggingface.co/docs/hub/spaces-dependencies).
2. For the CPU showcase, leave the model variables unset. For live recognition select an L4 or [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) in Settings. Set `CIRCUITREAD_HF_AUTO_DOWNLOAD=1`, `CIRCUITREAD_MODEL_ID=owner/reader` and `CIRCUITREAD_GEOM_ID=owner/geometry` using your trusted repository IDs. The reader repo must contain the complete executable bundle at its root or in `CircuitRead-1.4-Mix/`. The geometry repo must have `v14_instance_unet_best.pt` at its root and defaults to the reader repo. For gated models use a read-only `HF_TOKEN` Space secret. Only enable downloads from sources you trust to run code.
3. Save the Space files and settings. After the build, open the App tab and select **Grayscale**. Check the preview and ZIP. On live hardware upload a schematic and choose **Run recognition**. The first request includes model loading and any downloads. A hardware suggestion does not allocate a GPU.

The three FiveVolt examples are recorded predictions on color, grayscale and inverted versions of the public external schematic. Their timings are from the recording run. The CSV includes graph fields omitted from the table. Review all outputs before use. Uploaded files and results may remain in temporary storage during the session. Use a private deployment for confidential schematics.

## Local compatibility

The supplied requirements target Gradio 5.49.1. For a separate Gradio 4 environment use Gradio 4.44.1, its matching client, Pillow 10, Pydantic 2.10.6 and HTTPX 0.27.2 in place of the corresponding pins. Install a compatible PyTorch build for your device. CPU inference can be slow. A GPU serves one recognition request at a time.

Run `python demo/app.py` from the repository root. Local paths take priority over downloads. Set `CIRCUITREAD_MODEL_PATH` and `CIRCUITREAD_GEOM_CKPT` to use paths outside the standard weights directory. Uploads support PNG, JPEG and WebP up to 24 megapixels, or page one of an unlocked PDF. The file limit is 25 MB. The banner shows pipeline time, excluding model initialization and packaging. Counts and flags can vary across runtime environments.

