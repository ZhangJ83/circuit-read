"""CircuitRead workbench. Launch with python demo/app.py from the release root."""
import base64
import csv
import gzip
import io
import json
from importlib.metadata import version
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from functools import lru_cache
from html import escape
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# Gradio 4 imports the former token reader even for apps without OAuth.
if version("gradio").startswith("4."):
    import huggingface_hub as hub
    if not hasattr(hub, "HfFolder"):
        from types import SimpleNamespace
        hub.HfFolder = SimpleNamespace(get_token=hub.get_token)

import gradio as gr
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "inference"))
from circuitread_universal.exporters import to_bom, to_spice
from circuitread_universal.md_protocol import parse_markdown

try:
    import spaces
except ImportError:
    spaces = None

MODEL = "CircuitRead-1.4-Mix"
GEOM = "v14_instance_unet_best.pt"
ROOT = Path(os.getenv("CIRCUITREAD_WEIGHTS", "weights"))
MODEL_PATH = Path(os.getenv("CIRCUITREAD_MODEL_PATH", ROOT / MODEL)).expanduser()
GEOM_PATH = Path(os.getenv("CIRCUITREAD_GEOM_CKPT", ROOT / GEOM)).expanduser()
MODEL_ID = os.getenv("CIRCUITREAD_MODEL_ID")
GEOM_ID = os.getenv("CIRCUITREAD_GEOM_ID", MODEL_ID)
AUTO = os.getenv("CIRCUITREAD_HF_AUTO_DOWNLOAD") == "1"
READY = bool(((MODEL_PATH / "release.json").is_file() or (AUTO and MODEL_ID))
             and (GEOM_PATH.is_file() or (AUTO and GEOM_ID)))
STYLES = {"color": "Color", "mono": "Grayscale", "dark": "Dark"}
_storage = tempfile.TemporaryDirectory(prefix="circuitread-")
EXPORTS = Path(_storage.name)
MAX_PIXELS = 24_000_000


@lru_cache(maxsize=1)
def weight_paths():
    model, geom = MODEL_PATH, GEOM_PATH
    if AUTO:
        from huggingface_hub import snapshot_download, hf_hub_download
        if not (model / "release.json").is_file():
            # The frozen reader rejects snapshot symlinks pointing outside the bundle.
            from huggingface_hub.constants import HF_HOME
            dest = Path(HF_HOME) / "circuitread" / MODEL_ID.replace("/", "--")
            model = Path(snapshot_download(MODEL_ID, local_dir=dest))
            if (model / MODEL / "release.json").is_file():
                model /= MODEL
        if not geom.is_file():
            geom = Path(hf_hub_download(GEOM_ID, GEOM))
    return model.resolve(), geom.resolve()


@lru_cache(maxsize=1)
def pipeline():
    model, geom = weight_paths()
    from circuitread_universal.api import CircuitReadUniversalPipeline
    import torch
    options = dict(checkpoint=str(model), geom_checkpoint=geom, geom_routes="all")
    if not torch.cuda.is_available():
        return CircuitReadUniversalPipeline(**options)

    # Load the backbone straight onto CUDA to avoid a second full copy in host RAM.
    # Only the single, serialized model constructor needs this Transformers override.
    from functools import partial
    from unittest.mock import patch
    from transformers import AutoModelForImageTextToText as loader
    direct = partial(loader.from_pretrained, device_map={"": f"cuda:{torch.cuda.current_device()}"})
    with patch.object(loader, "from_pretrained", direct):
        return CircuitReadUniversalPipeline(**options)


def recognize(image):
    reader = pipeline()
    result = reader.process(image, source_name="schematic.png")
    if reader.adapter.geom_provider.failure:
        raise RuntimeError("Geometry checkpoint failed")
    return result, reader.adapter.device


if spaces is not None and os.getenv("SPACE_ID"):
    recognize = spaces.GPU(duration=120)(recognize)


def read_page(path):
    if Path(path).stat().st_size > 25 * 1024**2:
        raise ValueError("Upload exceeds 25 MiB")
    if Path(path).suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as pdf:
            page = pdf[0]
            w, h = page.rect.width, page.rect.height
            scale = min(3, 4800 / max(w, h))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                  colorspace=pymupdf.csRGB, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as im:
        if im.width * im.height > MAX_PIXELS or max(im.size) > 16000:
            raise ValueError("Image too large")
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb


def viewer(title, mime, data):
    url = "data:image/" + mime + ";base64," + base64.b64encode(data).decode("ascii")
    return (f'<div class="sheet"><label><input type="checkbox" />'
            f'<strong>{title}</strong><span>Zoom ×3</span></label>'
            f'<div><img alt="{title}" src="{url}"/></div></div>')


def present(out, preview, mode, *, recorded=False):
    svg, md = out["svg"], out["markdown"]
    if ET.fromstring(svg).tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Invalid SVG")
    doc = parse_markdown(md)
    flags = doc["review_flags"]
    counts = [len(doc[k]) for k in ("components", "terminals", "nets")]
    critical = not counts[0] or any(f["code"] == "empty_or_degenerate_extraction" for f in flags)
    tone, verdict = (("red", "CRITICAL EMPTY") if critical else
                     ("amber", "REVIEW NEEDED") if flags else ("green", "PASS"))
    stats = "".join(f"<span><b>{n}</b> {k}</span>" for n, k in
                    zip(counts, ("components", "terminals", "nets")))
    banner = (f'<div class="stats"><strong class="{tone}">ERC · {verdict}</strong>'
              f'{stats}<span>{out["seconds"]:.2f} s · {escape(mode)}</span>'
              '<strong class="green">XML valid</strong></div>')
    if flags:
        items = "".join("<li>" + escape(" · ".join(str(f[k]) for k in
                        ("severity", "code", "target", "detail") if f.get(k))) + "</li>" for f in flags)
        banner += f"<details><summary>{len(flags)} review flags</summary><ul>{items}</ul></details>"
    bom, cir = to_bom(doc), to_spice(doc)
    graph = json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)
    rows = list(csv.reader(io.StringIO(bom)))[1:1 + counts[0]]
    table = [[row[j] for j in (0, 1, 2, 6, 7, 8, 9)] for row in rows]
    files = {"circuit.svg": svg, "circuit.md": md, "circuit.cir": cir,
             "bom.csv": bom, "circuit.json": graph}
    # Gradio serves its own cached copies. Retire older working files too.
    for old in EXPORTS.glob("circuit-*"):
        try:
            if old.stat().st_mtime < time.time() - 3600:
                (old / "bom.csv").unlink(missing_ok=True)
                (old / "circuit.zip").unlink(missing_ok=True)
                old.rmdir()
        except OSError:
            continue
    prefix = "recorded-" if recorded else "circuit-"
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=EXPORTS))
    bundle = folder / "circuit.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value.encode())
    csv_path = folder / "bom.csv"
    csv_path.write_bytes(bom.encode())
    sheets = ('<div class="sheets">' + viewer("Input schematic", "webp", preview)
              + viewer("Semantic Circuit-SVG", "svg+xml", svg.encode()) + "</div>")
    return banner, sheets, md, cir, table, str(csv_path), svg, graph, str(bundle)


@lru_cache(maxsize=len(STYLES))
def showcase(style):
    if style not in STYLES:
        raise gr.Error("Select a FiveVolt example.")
    base = HERE / "examples" / style
    with gzip.open(base.with_suffix(".json.gz"), "rt", encoding="utf8") as stream:
        return present(json.load(stream), base.with_suffix(".webp").read_bytes(),
                       "Recorded · " + STYLES[style], recorded=True)


def live(path):
    if not READY:
        raise gr.Error("Live recognition needs both checkpoints. Try a recorded example.")
    if not path:
        raise gr.Error("Choose a schematic first.")
    try:
        image = read_page(path)
    except Exception:
        raise gr.Error("Use a readable PNG, JPEG or WebP up to 24 MP, or an unlocked PDF.") from None
    try:
        if AUTO:
            weight_paths()  # Complete Hub downloads before requesting ZeroGPU time.
        out, device = recognize(image)
        preview = io.BytesIO()
        image.save(preview, format="WEBP", lossless=True)
        return present(out, preview.getvalue(), "Live · " + str(device).upper())
    except Exception:
        logging.exception("Recognition failed")
        raise gr.Error("Recognition failed. Check the model configuration and server log.") from None

CSS = """
.gradio-container {width:100%!important;max-width:min(1440px,100vw)!important;margin:auto}
.gradio-container .tabs,.gradio-container .tabitem {min-width:0;max-width:100%}
.gradio-container .tab-nav {flex-wrap:wrap}
.gradio-container button.primary {background:#087568!important;color:white!important}
#source {min-height:112px!important}
.hero {padding:24px 28px;border-radius:16px;background:linear-gradient(115deg,#092034,#0c4047);
 color:#d0eef1;background-size:cover}
.hero h1 {color:white!important;font-size:2rem!important;letter-spacing:-1px;margin:6px 0!important}
.hero small {font:600 12px monospace;color:#78e5cf;letter-spacing:2px}
.stats,.sheet label {display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.stats {padding:12px 0;font-size:14px}
.stats strong {border-radius:6px;padding:5px 9px;font-size:12px}
.green {background:#ccfbef;color:#07594c}
.amber {background:#ffedc4;color:#804200}
.red {background:#ffe0df;color:#9b1b25}
details summary {cursor:pointer;color:var(--body-text-color)}
details li {overflow-wrap:anywhere;margin:6px 18px}
.sheets {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.sheet {border:1px solid var(--border-color-primary);border-radius:10px;overflow:hidden}
.sheet label {padding:10px 14px;cursor:zoom-in;font-size:14px}
.sheet label span {margin-left:auto;color:var(--body-text-color-subdued)}
.sheet input {accent-color:#0d9488}
.sheet>div {overflow:auto;height:clamp(290px,32vw,560px);background:#eef2f4}
.sheet img {display:block;width:100%;height:100%;object-fit:contain;max-width:none!important}
.sheet:has(input:checked) img {width:300%;height:auto;min-height:100%}
.sheet:has(input:checked) label {cursor:zoom-out}
@media(max-width:760px){.sheets{grid-template-columns:1fr}.hero{padding:16px}.stats{gap:8px}}
"""


def build():
    mode = "Live inference configured" if READY else "Showcase mode · Connect both checkpoints to recognize new schematics"
    for style in STYLES:
        showcase(style)
    initial = showcase("color")
    with gr.Blocks(title="CircuitRead · Schematic workbench", css=CSS,
                   theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                   delete_cache=(600, 3600)) as app:
        gr.HTML(f'<header class="hero"><small>CIRCUITREAD / V15.5</small>'
                f'<h1>Schematic workbench</h1>{mode}</header>')
        with gr.Row():
            with gr.Column(scale=5, min_width=260, visible=READY):
                gr.Markdown("### Upload a schematic")
                upload = gr.File(label="PNG, JPEG, WebP or PDF · page 1 · 25 MiB",
                                 file_types=[".png", ".jpg", ".jpeg", ".webp", ".pdf"],
                                 type="filepath", interactive=READY, height=135, elem_id="source")
                run = gr.Button("Run recognition", variant="primary", interactive=READY)
            with gr.Column(scale=6, min_width=260):
                gr.Markdown("### Explore FiveVolt\nThree recorded predictions on one public schematic. "
                            "Select a style to compare the reconstructed connections.")
                with gr.Row():
                    buttons = {key: gr.Button(label, min_width=95) for key, label in STYLES.items()}
            with gr.Column(scale=4, min_width=250):
                gr.Markdown("### Export the current result")
                download = gr.DownloadButton("Download all five files · ZIP", value=initial[8],
                                             variant="primary")
                gr.Markdown("Check pins and nets before fabrication. Add device models before simulation.")
        status = gr.HTML(initial[0])
        with gr.Tab("Visual comparison"):
            visual = gr.HTML(initial[1])
        with gr.Tab("CircuitRead Markdown"):
            md = gr.Code(initial[2], label="circuit.md · Lossless protocol", lines=24, interactive=False)
        with gr.Tab("SPICE"):
            spice = gr.Code(initial[3], label="circuit.cir · Connectivity", lines=24, interactive=False)
        with gr.Tab("Production BOM"):
            bom = gr.Dataframe(value=initial[4], headers=["Ref", "Qty", "Value", "Category",
                               "Status", "Pins", "Flags"], datatype="str", interactive=False)
            csv_file = gr.DownloadButton("Download BOM · CSV", value=initial[5])
        with gr.Tab("SVG source & JSON"):
            svg = gr.Code(initial[6], label="circuit.svg · Editable source", language="html",
                          lines=15, interactive=False)
            graph = gr.Code(initial[7], label="circuit.json · Circuit graph", language="json",
                            lines=18, interactive=False)
        outputs = [status, visual, md, spice, bom, csv_file, svg, graph, download]
        for key, button in buttons.items():
            button.click(lambda style=key: showcase(style), inputs=[], outputs=outputs,
                         queue=False, api_name="example_" + key, show_progress="hidden")
        run.click(live, inputs=upload, outputs=outputs, api_name="recognize", concurrency_limit=1)
    return app


if __name__ == "__main__":
    build().queue(max_size=8).launch(max_file_size="25mb", share=False)

