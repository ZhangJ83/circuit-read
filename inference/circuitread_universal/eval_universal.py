"""Strict Anti-Overfit Universal Evaluation Harness & Generality Linter.

Enforces:
  1. Static generality lint (--lint): forbids KiCad symbol libraries, RGB color
     hacks in geometry modules, and hardcoded dev-image / chip identifiers.
  2. Sealed-test protection: requires explicit aggregate-only mode for the sealed suite.
  3. Evaluation suites:
       - dev20_color  (20 dev schematics as-is)
       - dev20_gray   (20 dev schematics forced to 8-bit grayscale -> color parity test)
       - external2    (5V power + SparkFun current sensor external schematics)
       - dev20_3072   (20 dev schematics downsampled to 3072px long edge)
       - dev20_hue120 (20 dev schematics hue-rotated +120 deg)
       - dev20_scale075 (20 dev schematics resized 0.75x bicubic, gold+grid scaled 0.75x)
       - dev20_jpeg80 (20 dev schematics round-tripped through JPEG quality=80)
       - external2_hue120 (2 external schematics hue-rotated +120 deg)
       - test27_blind (27 sealed test pages, STRICT aggregate-only blind evaluation)
  4. Lossless Markdown round-trip validation on EVERY predicted schematic.

test27_blind blindness contract: zero per-page stdout (only a progress counter),
zero per-page files on disk; the ONLY artifact is summary_blind_only.json with
aggregate counts/metrics. Page IDs never enter logs, filenames or error messages.
"""
from __future__ import annotations

import os
import argparse
import ast
from collections import Counter, defaultdict
import gc
import json
from math import dist
from pathlib import Path
import re
import sys
import time
from typing import Any


PKG_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.getenv("CIRCUITREAD_WORKSPACE", PKG_DIR.parent))
RUNS = Path(os.getenv("CIRCUITREAD_ARCHIVE", Path.home() / ".cache/circuitread")) / "circuitread_universal_runs"
PILOT_DIR = WORKSPACE / "circuitread_pilot"
BENCH_DIR = WORKSPACE / "benchmark/CircuitRead-Bench"
EXT_DIR = WORKSPACE / "runs/circuitread_full/free_v1/external-two"
EXT_GEOM = WORKSPACE / "runs/circuitread_full/free_v1/rule-evaluation-1218/external_geometry.json"
EXT_GOLD_CACHE = RUNS / "external_gold"

for p in (str(PKG_DIR), str(PILOT_DIR), str(WORKSPACE / "data_engine"),
          str(WORKSPACE / "runs/circuitread_full/free_v1/reading-deps")):
    if p not in sys.path:
        sys.path.insert(0, p)

if __name__ != "__main__" or "--lint" not in sys.argv:
    from PIL import Image
    from dual_discovery import discover_and_read
    from md_protocol import doc_to_electrical_rows, doc_to_physical_draft, parse_markdown, render_markdown
    from model_adapter import UniversalModelAdapter
    from monochrome_front import analyze_monochrome
    from topology_solver import assemble_circuit

FORBIDDEN_LITERALS = (
    "EPC2065", "EPC2361", "EPC2088", "EPC2302", "Qwiic", "SparkFun", "LM1117",
    "AMS1117", "TXS0108", "MAX31855", "Adafruit", "Fujitsu_FTR", "kicad_sym",
    "kicad.zip", "A90000", "840000", "pixel_solver", "pixel_special", "pixel_parts",
)
GEOMETRY_MODULES = ("semantic_contacts.py", "lead_captions.py", "assignment.py", "page_units.py", "monochrome_front.py", "dual_discovery.py", "topology_solver.py", "layer_topology.py")
UNSUPERVISED_COLOR_MODULES = ("chroma_layers.py",)


def lint_generality() -> list[str]:
    """AST + text audit proving zero KiCad/RGB/dev-ID hardcoding in universal pipeline."""
    errors: list[str] = []
    for py_file in sorted(PKG_DIR.glob("*.py")):
        if py_file.name == "eval_universal.py":
            continue
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for lit in FORBIDDEN_LITERALS:
            if lit.lower() in src.lower():
                errors.append(f"{py_file.name}: forbidden hardcoded literal/module '{lit}'")
        if py_file.name in GEOMETRY_MODULES:
            # Verify no RGB channel splitting or 3-channel indexing
            if re.search(r"transpose\s*\(\s*2\s*,\s*0\s*,\s*1\s*\)", src):
                errors.append(f"{py_file.name}: RGB transpose(2,0,1) forbidden in monochrome geometry")
            if re.search(r"convert\s*\(\s*['\"]RGB['\"]\s*\)", src):
                errors.append(f"{py_file.name}: convert('RGB') forbidden in monochrome geometry")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pixel_"):
                    errors.append(f"{py_file.name}: forbidden legacy RGB34 import '{node.module}'")
        if py_file.name in UNSUPERVISED_COLOR_MODULES:
            # Unsupervised Lab chroma clustering is allowed, but fixed-color thresholding is not.
            if "inRange" in src:
                errors.append(f"{py_file.name}: cv2.inRange fixed-color thresholding forbidden (use unsupervised Lab clustering)")
            if re.search(r"COLOR_RGB2HSV", src) and "hue_rotate" not in src:
                errors.append(f"{py_file.name}: HSV hue thresholding forbidden outside the hue-rotation test transform")
            if not ("KMeans" in src or "silhouette" in src):
                errors.append(f"{py_file.name}: chroma module must use unsupervised clustering (KMeans/silhouette)")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pixel_"):
                    errors.append(f"{py_file.name}: forbidden legacy RGB34 import '{node.module}'")
    return errors


def _f1_counts(hit: int, pred: int, ref: int) -> dict[str, Any]:
    prec = hit / pred if pred else 0.0
    rec = hit / ref if ref else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"hit": hit, "pred": pred, "ref": ref, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def _pairs_from_groups(groups: dict[str, set[tuple[str, str]]]) -> set[tuple[tuple[str, str], tuple[str, str]]]:
    pairs = set()
    for members in groups.values():
        ordered = sorted(members)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                pairs.add((ordered[i], ordered[j]))
    return pairs


def score_page_against_gold(doc: dict[str, Any], gold_graph: dict[str, Any], grid: int,
                            physical_gold: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score a universal Markdown-parsed document against a CircuitRead gold graph.

    Electrical metrics use gold_graph (full netlist incl. hidden power pins, matching
    the legacy RGB34 external baseline). Physical/coordinate metrics use physical_gold
    when provided (visible-pin variant for external pages).
    """
    from audit_raster_errors import UNPOLARISED
    from audit_wiring import compare as compare_wiring, reference as wiring_ref
    from full_data import electrical
    from validate_electrical import signature

    phys_graph = physical_gold if physical_gold is not None else gold_graph

    # 1. Standard electrical metrics (using exact CircuitRead-Bench signature logic)
    visible_text = {row[0] for row in gold_graph["t"]}
    expected_sig = signature(electrical(gold_graph), visible_text)
    pred_rows = doc_to_electrical_rows(doc)
    try:
        pred_sig = signature(pred_rows, visible_text)
        valid_elec = True
    except Exception:
        pred_sig = {k: set() for k in expected_sig}
        valid_elec = False

    elec_counts = {}
    for key in ("values", "pins", "networks", "pairs", "names"):
        e_set, p_set = expected_sig[key], pred_sig[key]
        elec_counts[key] = {"hit": len(e_set & p_set), "pred": len(p_set), "ref": len(e_set)}

    # Ref-only recall
    gold_refs = {c[0] for c in gold_graph["c"]}
    pred_refs = {c["ref"] for c in doc["components"]}
    elec_counts["refs"] = {"hit": len(gold_refs & pred_refs), "pred": len(pred_refs), "ref": len(gold_refs)}

    # 2. Physical visible-topology metrics (unpolarized R/C by physical top/bottom or left/right)
    draft = doc_to_physical_draft(doc)
    exp_vals, exp_groups, exp_pos = wiring_ref(phys_graph)
    phys_strict = {"wiring_and_position": False, "wiring_only": False, "within_eight": 0, "expected_contacts": len(exp_pos), "predicted_contacts": 0}
    try:
        phys_strict = compare_wiring(draft, phys_graph, grid)
    except Exception:
        pass

    # Coordinate-matched physical pairs (allows anonymous components + unprinted pin order by pure geometry within 8 grid units!)
    w, h = draft["size"]
    pred_xy = []
    for t in doc["terminals"]:
        gx, gy = t["xy"][0] * grid / max(1, w), t["xy"][1] * grid / max(1, h)
        pred_xy.append((t["ref"], t["pin"], t["net"], gx, gy))

    # One-to-one greedy coordinate match within 8 grid units (for diagnostic physical-graph recall even on anonymous parts)
    gold_xy = []
    for ref, kind, val, _, _, pins in phys_graph["c"]:
        for pnum, net, gx, gy in pins:
            gold_xy.append((ref, pnum, net, float(gx), float(gy)))

    cand_matches = []
    for pi, (_, _, _, px, py) in enumerate(pred_xy):
        for gi, (_, _, _, gx, gy) in enumerate(gold_xy):
            d = dist((px, py), (gx, gy))
            if d <= 8.0:
                cand_matches.append((d, pi, gi))
    cand_matches.sort()
    used_p, used_g = set(), set()
    p_to_g: dict[int, int] = {}
    for _, pi, gi in cand_matches:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            p_to_g[pi] = gi

    gold_net_by_idx = defaultdict(set)
    for gi, (_, _, net, _, _) in enumerate(gold_xy):
        gold_net_by_idx[net].add(("G", str(gi)))
    pred_net_by_gidx = defaultdict(set)
    for pi, (_, _, net, _, _) in enumerate(pred_xy):
        if pi in p_to_g:
            pred_net_by_gidx[net].add(("G", str(p_to_g[pi])))
        else:
            pred_net_by_gidx[net].add(("U", str(pi)))
    g_pairs = _pairs_from_groups(gold_net_by_idx)
    p_pairs = _pairs_from_groups(pred_net_by_gidx)

    return {
        "valid_electrical": valid_elec,
        "strict_cem": int(valid_elec and expected_sig == pred_sig),
        "physical_page_exact": int(bool(phys_strict.get("wiring_and_position", False))),
        "physical_wiring_only": int(bool(phys_strict.get("wiring_only", False))),
        "elec_counts": elec_counts,
        "coord_endpoints": {"hit": len(p_to_g), "pred": len(pred_xy), "ref": len(gold_xy)},
        "coord_pairs": {"hit": len(g_pairs & p_pairs), "pred": len(p_pairs), "ref": len(g_pairs)},
        "within_eight": int(phys_strict.get("within_eight", 0)),
        "review_flags": len(doc.get("review_flags", [])),
    }


def build_external_gold(ext_id: str) -> dict[str, Any]:
    """Reconstruct verified pin-geometry gold graphs for an external page (eval-side only).

    Mirrors circuitread_pilot/score_external_geometry.geometry(): pin positions come
    from the frozen .kicad_sch pinmap cross-checked against rendered SVG path vertices,
    and the SVG raster must reproduce the frozen PNG pixel-for-pixel. The original
    Linux audit compared re-encoded PNG bytes; on Windows the encoder differs while
    pixels are identical, so we compare decoded pixels instead.
    """
    from hashlib import sha256
    from xml.etree import ElementTree

    from cr_codec import xyfunc
    from pinmap import pinmap

    def digest(path: Path) -> str:
        return sha256(path.read_bytes()).hexdigest()

    frozen = json.loads((EXT_DIR / "frozen.json").read_text(encoding="utf-8"))
    meta = next(e for e in frozen if e["id"] == ext_id)
    folder = EXT_DIR / ext_id
    cache_path = EXT_GOLD_CACHE / f"{ext_id}.json"
    source_key = digest(EXT_DIR / "frozen.json")
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("source_sha256") == source_key:
            return cached

    schematic, = folder.glob("*.kicad_sch")
    svg_path = schematic.with_suffix(".svg")
    labels = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    if (digest(schematic) != meta["origin"]["sha256"] or digest(folder / "net.xml") != meta["xml"]
            or digest(folder / "image.png") != meta["png"]
            or sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest() != meta["reference"]):
        raise ValueError(f"Changed original or benchmark reference for {ext_id}")

    sheet = pinmap(dict(key=digest(schematic), path=str(schematic.resolve())))
    if sheet["buses"] or sheet["sheet_files"]:
        raise ValueError("Expected a single sheet")
    source = ElementTree.parse(svg_path).getroot()
    x0, y0, width, height = map(float, source.get("viewBox").split())
    scale = 4096 / max(width, height)
    size = [round(scale * u) for u in (width, height)]
    if x0 or y0 or size != meta["size"]:
        raise ValueError("Unexpected external drawing size")
    vertices = {tuple(map(float, pt)) for path in source.findall(".//{*}path")
                for pt in re.findall(r"[ML]\s*([-\d.]+)\s+([-\d.]+)", path.get("d", ""))}
    pins: dict[tuple[str, str], tuple[int, int]] = {}
    hidden: set[tuple[str, str]] = set()
    centers: dict[str, tuple[int, int]] = {}
    for symbol in sheet["symbols"]:
        ref = symbol["ref"]
        if ref.startswith("#") or not symbol["pins"]:
            continue
        centers[ref] = tuple(round(val * scale) for val in symbol["at"][:2])
        for contact in symbol["pins"]:
            end = ref, contact["number"]
            point = tuple(contact["at"])
            if end in pins or (point in vertices) == bool(contact["hidden"]):
                raise ValueError(f"Missing or ambiguous terminal on rendered source {end}")
            if contact["hidden"]:
                hidden.add(end)
            pins[end] = tuple(round(v * scale) for v in point)
    all_keys = {(ref, p) for ref, _, _, _, _, group in labels["c"] for p, *_ in group}
    if all_keys != pins.keys():
        raise ValueError("Physical and XML endpoints disagree")

    # Pixel-level raster reproduction check (encoder-independent)
    import io
    import numpy as np
    import resvg_py
    w, h = size
    fixed = re.sub(r'width="[^"]+" height="[^"]+"', f'width="{w}" height="{h}"',
                   svg_path.read_text(encoding="utf-8"), count=1)
    blob = resvg_py.svg_to_bytes(svg_string=fixed, background="#ffffff", skip_system_fonts=True,
                                 **({"width": w} if w >= h else {"height": h}))
    with Image.open(io.BytesIO(blob)) as opened:
        rendered = opened.convert("RGB").resize((w, h))
    with Image.open(folder / "image.png") as opened:
        frozen_im = opened.convert("RGB")
    delta = np.abs(np.asarray(rendered, dtype=np.int16) - np.asarray(frozen_im, dtype=np.int16)).max(axis=2)
    if float((delta > 16).mean()) > 1e-6:
        raise ValueError(f"The original drawing does not reproduce the frozen image for {ext_id}")

    projected = xyfunc(size, 4096)
    variants: dict[str, Any] = {}
    for name, excluded in (("original", set()), ("visible", hidden)):
        components = []
        for ref, kind, value, _, _, group in labels["c"]:
            ps = [[p, net, *pins[ref, p]] for p, net, *_ in group if (ref, p) not in excluded]
            if not ps:
                raise ValueError("Unexpected component without any visible terminal")
            components.append([ref, kind, value, *projected(*centers[ref]),
                               [[p, n, *projected(x, y)] for p, n, x, y in ps]])
        variants[name] = dict(c=components, t=labels["t"])

    result = {
        "source_sha256": source_key,
        "grid": 4096,
        "size": size,
        "hidden": sorted(hidden),
        "original": variants["original"],
        "visible": variants["visible"],
    }
    EXT_GOLD_CACHE.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def _scale_gold_answer(gold_obj: dict[str, Any], factor: float) -> tuple[dict[str, Any], int]:
    """Scale every gold coordinate (and the grid) by `factor` for the scale suite.

    Predicted terminals are normalized by grid/size at scoring time, so scaling the
    image, the gold coordinates AND the grid by the same factor keeps the normalized
    geometry identical to the original suite (round-half-up, matching bench quantization).
    """
    import copy

    def q(v: float) -> int:
        return int(v * factor + 0.5)

    ans = copy.deepcopy(gold_obj["answer"])
    for comp in ans["c"]:
        comp[3], comp[4] = q(comp[3]), q(comp[4])
        for pin in comp[5]:
            pin[2], pin[3] = q(pin[2]), q(pin[3])
    for seg in ans.get("w", []):
        seg[1], seg[2], seg[3], seg[4] = q(seg[1]), q(seg[2]), q(seg[3]), q(seg[4])
    for jun in ans.get("j", []):
        jun[1], jun[2] = q(jun[1]), q(jun[2])
    for text in ans.get("t", []):
        text[1] = [q(v) for v in text[1]]
    grid = int(round(int(gold_obj["prompt"]["grid"]) * factor))
    return ans, grid


def load_suite_cases(suite_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    cases = []
    if suite_name in ("dev20_color", "dev20_gray", "dev20_3072", "dev20_hue120",
                      "dev20_scale075", "dev20_jpeg80", "jpeg80", "low_sat_30", "dark_mode"):
        manifest = json.loads((BENCH_DIR / "validation.json").read_text(encoding="utf-8"))
        for entry in manifest:
            if entry.get("split") != "validation":
                raise RuntimeError("Sealed test guard triggered: non-validation entry!")
            gold_path = BENCH_DIR / entry["gold"]
            gold_obj = json.loads(gold_path.read_text(encoding="utf-8"))
            gold_graph, grid = gold_obj["answer"], int(gold_obj["prompt"]["grid"])
            if suite_name == "dev20_scale075":
                gold_graph, grid = _scale_gold_answer(gold_obj, 0.75)
            cases.append({
                "id": entry["id"],
                "image_path": BENCH_DIR / entry["image"],
                "gold_graph": gold_graph,
                "grid": grid,
            })
    elif suite_name in ("external2", "external2_hue120"):
        for ext_id in ("fivevolt", "sensor"):
            gold = build_external_gold(ext_id)
            cases.append({
                "id": ext_id,
                "image_path": EXT_DIR / ext_id / "image.png",
                "gold_graph": gold["original"],
                "physical_gold": gold["visible"],
                "grid": int(gold["grid"]),
            })
    elif suite_name == "test27_blind":
        # STRICT BLIND: manifest is read for scoring only; no entry content is ever
        # printed, and no per-page artifact is written (enforced in main()).
        manifest = json.loads((BENCH_DIR / "test.json").read_text(encoding="utf-8"))
        for entry in manifest:
            if entry.get("split") != "test":
                raise RuntimeError("Blind suite guard triggered: non-test entry!")
            gold_obj = json.loads((BENCH_DIR / entry["gold"]).read_text(encoding="utf-8"))
            cases.append({
                "id": entry["id"],
                "image_path": BENCH_DIR / entry["image"],
                "gold_graph": gold_obj["answer"],
                "grid": int(gold_obj["prompt"]["grid"]),
            })
    else:
        raise ValueError(f"Unknown suite: {suite_name}")
    return cases[:limit] if limit else cases


def transform_image_for_suite(image: Image.Image, suite_name: str) -> Image.Image:
    if suite_name == "dev20_gray":
        return image.convert("L").convert("RGB")
    if suite_name in ("dev20_hue120", "external2_hue120"):
        from chroma_layers import hue_rotate
        return hue_rotate(image.convert("RGB"), 120.0)
    if suite_name == "dev20_3072":
        w, h = image.size
        scale = 3072.0 / max(w, h)
        return image.convert("RGB").resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    if suite_name == "dev20_scale075":
        w, h = image.size
        return image.convert("RGB").resize((int(round(w * 0.75)), int(round(h * 0.75))), Image.Resampling.BICUBIC)
    if suite_name == "dark_mode":
        from PIL import ImageOps
        return ImageOps.invert(image.convert("RGB"))
    if suite_name == "low_sat_30":
        from PIL import ImageEnhance
        return ImageEnhance.Color(image.convert("RGB")).enhance(.3)
    if suite_name in ("dev20_jpeg80", "jpeg80"):
        import io
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=80)
        buf.seek(0)
        with Image.open(buf) as compressed:
            compressed.load()
            return compressed.convert("RGB")
    return image.convert("RGB")


def _zero_score(gold_graph: dict[str, Any], grid: int,
                physical_gold: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate-only zero-hit score (ref counts preserved) for a failed blind page.

    Used ONLY by test27_blind so one crashed page cannot abort the sealed aggregate
    run; no page detail is ever emitted.
    """
    from full_data import electrical
    from validate_electrical import signature

    phys_graph = physical_gold if physical_gold is not None else gold_graph
    visible_text = {row[0] for row in gold_graph["t"]}
    expected_sig = signature(electrical(gold_graph), visible_text)
    elec_counts = {k: {"hit": 0, "pred": 0, "ref": len(expected_sig[k])}
                   for k in ("values", "pins", "networks", "pairs", "names")}
    elec_counts["refs"] = {"hit": 0, "pred": 0, "ref": len({c[0] for c in gold_graph["c"]})}
    gold_xy = [(ref, pnum, net, float(gx), float(gy))
               for ref, kind, val, _, _, pins in phys_graph["c"]
               for pnum, net, gx, gy in pins]
    gold_net_by_idx = defaultdict(set)
    for gi, (_, _, net, _, _) in enumerate(gold_xy):
        gold_net_by_idx[net].add(("G", str(gi)))
    g_pairs = _pairs_from_groups(gold_net_by_idx)
    return {
        "valid_electrical": False, "strict_cem": 0, "physical_page_exact": 0,
        "physical_wiring_only": 0, "elec_counts": elec_counts,
        "coord_endpoints": {"hit": 0, "pred": 0, "ref": len(gold_xy)},
        "coord_pairs": {"hit": 0, "pred": 0, "ref": len(g_pairs)},
        "within_eight": 0, "review_flags": 0,
    }


def _stitch_cached(image: Image.Image, source_name: str, adapter: UniversalModelAdapter) -> dict[str, Any]:
    import hashlib
    import numpy as np
    stem = Path(source_name).stem
    cache_dir = getattr(adapter, "map_cache", RUNS / "maps")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(image.tobytes()).hexdigest()[:16]
    cache_path = cache_dir / f"{adapter.label}_{stem}_{key}.npz"
    if cache_path.is_file():
        with np.load(cache_path) as z:
            return {"prob": z["prob"].astype(np.float32), "step": int(z["step"]), "fine": bool(z["fine"])}
    maps = adapter.stitch_geometry_maps(image)
    np.savez_compressed(cache_path, prob=maps["prob"].astype(np.float16),
                        step=int(maps["step"]), fine=np.bool_(bool(maps.get("fine", False))))
    return maps


def run_single_image(
    image: Image.Image,
    source_name: str,
    adapter: UniversalModelAdapter,
    use_neural_maps: bool = False,
    batch_size: int = 16,
    ocr_adapter: UniversalModelAdapter | None = None,
    region_check: bool = True,
    gray_fallback: Any = None,
) -> tuple[dict[str, Any], str]:
    neural_maps = _stitch_cached(image, source_name, adapter) if use_neural_maps else None
    front = analyze_monochrome(image, neural_maps=neural_maps, geom_provider=adapter.geom_provider)
    discovered = discover_and_read(image, front, adapter, batch_size=batch_size,
                                   ocr_adapter=ocr_adapter, region_check=region_check,
                                   gray_fallback=gray_fallback, geom_provider=adapter.geom_provider)
    front = discovered.get("front", front)
    if discovered.get("gray_fallback_used"):
        mode = "universal-gray-fallback-v1"
    else:
        mode = "universal-monochrome-neural-v1" if use_neural_maps else "universal-monochrome-v1"
    doc = assemble_circuit(
        source_name=source_name,
        image_size=image.size,
        checkpoint_label=adapter.label,
        weights_sha256=adapter.weights_sha256,
        front=front,
        discovered=discovered,
        mode=mode,
    )
    md = render_markdown(doc)
    # Mandatory lossless Markdown round-trip assertion
    parsed = parse_markdown(md)
    assert render_markdown(parsed) == md, f"Markdown round-trip failed on {source_name}"
    return parsed, md


def begin_page(device):
    """Measure inference with resident weights. CUDA allocations exclude external allocators."""
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.monotonic()


def finish_page(start, device, doc):
    import torch
    from invariants import validate
    peak = 0.
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**20
    seconds = time.monotonic() - start
    return dict(seconds=seconds, total_seconds=seconds, avg_seconds_per_page=seconds,
                peak_vram_mb=peak, **validate(doc))


def runtime_summary(pages, elapsed):
    n = len(pages)
    result = dict(total_seconds=elapsed, avg_seconds_per_page=elapsed/max(1,n),
                  peak_vram_mb=max((p["peak_vram_mb"] for p in pages), default=0.),
                  cem_count=sum(p["cem_count"] for p in pages), api_cost_cny=0.)
    for field in ("valid_json", "schema_valid", "electrical_valid"):
        result[field+"_rate"] = sum(p[field] for p in pages)/max(1,n)
    return result


def main(*, resident_adapter=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lint", action="store_true", help="Run static generality anti-overfit audit")
    parser.add_argument("--checkpoint", type=str, default="1.0-Mix")
    parser.add_argument("--suite", choices=["dev20_color", "dev20_gray", "dev20_3072", "dev20_hue120",
                                            "dev20_scale075", "dev20_jpeg80", "jpeg80", "low_sat_30", "dark_mode", "external2", "external2_hue120",
                                            "test27_blind"], default="dev20_color")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated page-ID subset (anchor iteration)")
    parser.add_argument("--out-name", type=str, default=None, help="Override output folder name (e.g. v10_dev20_jpeg80)")
    parser.add_argument("--neural-maps", action="store_true", help="Fuse model DFHP/FineGeometry stitched heatmaps")
    parser.add_argument("--ocr-checkpoint", type=str, default=None,
                        help="Second checkpoint for high-precision OCR / region cross-check (dual-model mode)")
    parser.add_argument("--no-region-check", action="store_true", help="Disable component-region [Ref,Value] cross-check")
    parser.add_argument("--output-dir", type=Path, default=RUNS)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--blind-aggregate-only", action="store_true")
    parser.add_argument("--uncached", action="store_true", help="Disable inference caches for single-VLM evaluation")
    parser.add_argument("--geom-checkpoint")
    parser.add_argument("--no-geom", action="store_true")
    parser.add_argument("--geom-routes")
    args = parser.parse_args()

    lint_errors = lint_generality()
    if lint_errors:
        print("GENERALITY LINT FAILED:", file=sys.stderr)
        for err in lint_errors:
            print("  -", err, file=sys.stderr)
        return 2
    print("GENERALITY LINT PASSED (zero RGB/KiCad/dev-ID hardcoding)")
    if args.lint:
        return 0

    blind = args.suite == "test27_blind"
    if blind != args.blind_aggregate_only:
        parser.error("sealed suite requires --blind-aggregate-only exclusively")
    if blind and (args.neural_maps or args.limit is not None):
        parser.error("sealed evaluation requires a complete run without map caching")
    if blind and args.ids:
        print("--ids is forbidden for test27_blind (page IDs must never be selected or logged)", file=sys.stderr)
        return 2

    if args.uncached and args.neural_maps:
        parser.error("--uncached requires the single-VLM path")
    import text_detector
    if os.getenv("CIRCUITREAD_DET_CUDA") == "1":
        text_detector._get_detector()
    text_detector.CACHE_DIR = None if blind or args.uncached else args.output_dir / "text_det"
    if resident_adapter is None:
        adapter = UniversalModelAdapter(args.checkpoint, geom_routes=args.geom_routes,
                                        geom_checkpoint=False if args.no_geom else args.geom_checkpoint)
    else:
        # Keep only model weights and execution graphs across public suites.
        adapter = resident_adapter
        if (blind or not args.uncached or args.neural_maps or args.ocr_checkpoint
                or args.checkpoint != adapter.label or args.no_geom
                or adapter.geom_provider is None or adapter.geom_provider.failure
                or Path(args.geom_checkpoint) != adapter.geom_provider.path
                or args.geom_routes != "all"
                or adapter.geom_provider.routes != {"mono", "fused", "color"}):
            parser.error("Resident adapter requires matching public single-VLM settings")
    adapter.map_cache = args.output_dir / "maps"
    cases = load_suite_cases(args.suite, limit=args.limit)
    id_tag = ""
    if args.ids:
        want = {s.strip() for s in args.ids.split(",") if s.strip()}
        cases = [c for c in cases if c["id"] in want]
        if len(cases) != len(want):
            print(f"--ids subset missing pages: {want - {c['id'] for c in cases}}", file=sys.stderr)
            return 2
        id_tag = "_ids-" + "_".join(sorted(want))
    ocr_adapter: UniversalModelAdapter | None = None
    if args.ocr_checkpoint and args.ocr_checkpoint != args.checkpoint:
        # Warm the local heatmap cache for every case while the geometry model still owns the GPU,
        # then offload it to CPU so the OCR checkpoint fits in 8GB VRAM alongside nothing else.
        if args.neural_maps:
            for case in cases:
                with Image.open(case["image_path"]) as raw_im:
                    im = transform_image_for_suite(raw_im, args.suite)
                _stitch_cached(im, f"{case['id']}.png", adapter)
        import torch
        adapter.model.to("cpu")
        adapter.device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ocr_adapter = UniversalModelAdapter(args.ocr_checkpoint)
        print(f"DUAL-MODEL: geometry={adapter.label} (cpu)  ocr={ocr_adapter.label} ({ocr_adapter.device})", flush=True)
    from model_adapter import LazyNeuralGrayMaps
    gray_fallback = None
    if adapter.geom_provider is None or args.neural_maps:
        gray_fallback = LazyNeuralGrayMaps(
            [adapter, ocr_adapter],
            cache_dir=None if blind or args.uncached else args.output_dir / "neural_cache")
    suffix = "_maps" if args.neural_maps else ""
    if ocr_adapter is not None:
        suffix += f"_ocr-{ocr_adapter.label}"
    out_dir = args.output_dir / (args.out_name or f"{adapter.label}_{args.suite}{suffix}{id_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    page_results = {}
    strict_pass = 0
    phys_pass = 0
    page_errors = 0
    t0 = time.monotonic()

    for idx, case in enumerate(cases, 1):
        sid = case["id"]
        with Image.open(case["image_path"]) as raw_im:
            im = transform_image_for_suite(raw_im, args.suite)
        pt0 = time.monotonic()
        if blind:
            # STRICT BLINDNESS: generic source name (no page ID in metadata, caches or
            # assertion messages), all page-level stdout/stderr swallowed, no per-page
            # files, only a progress counter. A crashed page scores zero-hit (ref counts
            # preserved) and is counted in the aggregate page_errors field.
            import contextlib
            import io as _io
            sink = _io.StringIO()
            failed = False
            try:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    doc, _md = run_single_image(im, "blind.png", adapter, use_neural_maps=args.neural_maps,
                                                batch_size=args.batch, ocr_adapter=ocr_adapter,
                                                region_check=not args.no_region_check, gray_fallback=gray_fallback)
                    sc = score_page_against_gold(doc, case["gold_graph"], case["grid"],
                                                 physical_gold=case.get("physical_gold"))
            except Exception:
                failed = True
                sc = _zero_score(case["gold_graph"], case["grid"], case.get("physical_gold"))
            elapsed = round(time.monotonic() - pt0, 2)
            strict_pass += sc["strict_cem"]
            phys_pass += sc["physical_page_exact"]
            for k, v in sc["elec_counts"].items():
                agg[k][0] += v["hit"]; agg[k][1] += v["pred"]; agg[k][2] += v["ref"]
            for k in ("coord_endpoints", "coord_pairs"):
                v = sc[k]
                agg[k][0] += v["hit"]; agg[k][1] += v["pred"]; agg[k][2] += v["ref"]
            page_errors += int(failed)
            print(f"[test27_blind] progress {idx}/{len(cases)} ({elapsed:.1f}s)"
                  + (" [page-error suppressed]" if failed else ""), flush=True)
            del im
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        pt0 = begin_page(adapter.device)
        doc, md = run_single_image(im, f"{sid}.png", adapter, use_neural_maps=args.neural_maps, batch_size=args.batch,
                                   ocr_adapter=ocr_adapter, region_check=not args.no_region_check,
                                   gray_fallback=gray_fallback)
        timing = finish_page(pt0, adapter.device, doc)
        elapsed = timing["seconds"]
        (out_dir / f"{sid}.md").write_text(md, encoding="utf-8")
        (out_dir / f"{sid}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

        res: dict[str, Any] = {**timing, "components": len(doc["components"]), "terminals": len(doc["terminals"]), "nets": len(doc["nets"]),
                               "gray_fallback": doc["metadata"].get("mode") == "universal-gray-fallback-v1"}
        if case["gold_graph"] is not None:
            sc = score_page_against_gold(doc, case["gold_graph"], case["grid"],
                                         physical_gold=case.get("physical_gold"))
            res["score"] = sc
            strict_pass += sc["strict_cem"]
            phys_pass += sc["physical_page_exact"]
            for k, v in sc["elec_counts"].items():
                agg[k][0] += v["hit"]; agg[k][1] += v["pred"]; agg[k][2] += v["ref"]
            for k in ("coord_endpoints", "coord_pairs"):
                v = sc[k]
                agg[k][0] += v["hit"]; agg[k][1] += v["pred"]; agg[k][2] += v["ref"]
            print(
                f"[{sid}]{' [GRAY-FB]' if res['gray_fallback'] else ''} {elapsed:5.1f}s | refs={sc['elec_counts']['refs']['hit']}/{sc['elec_counts']['refs']['ref']} "
                f"| coord_ep={sc['coord_endpoints']['hit']}/{sc['coord_endpoints']['ref']} "
                f"| coord_pairs={sc['coord_pairs']['hit']}/{sc['coord_pairs']['ref']} "
                f"| phys_exact={sc['physical_page_exact']} | strict={sc['strict_cem']}",
                flush=True,
            )
        else:
            print(f"[{sid}] {elapsed:5.1f}s | comps={res['components']} terms={res['terminals']} nets={res['nets']}", flush=True)
        if "score" in res:
            res["electrical_valid"] &= res["score"]["valid_electrical"]
        res["cem_count"] = int(res.get("score", {}).get("strict_cem", 0))
        for field in ("valid_json", "schema_valid", "electrical_valid"):
            res[field+"_rate"] = float(res[field])
        page_results[sid] = res
        # Per-page host/VRAM hygiene: release the page's large objects and cyclic
        # frontend/discovery graphs so 20-page serial runs never accumulate into OOM.
        del doc, md, im, res
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if blind:
        # ONLY aggregate artifact: no pages breakdown, no per-page dumps, no page IDs.
        metric_keys = ("refs", "values", "pins", "networks", "pairs", "names", "coord_endpoints", "coord_pairs")
        summary = {
            "checkpoint": adapter.label,
            "suite": args.suite,
            "pages": len(cases),
            "total_seconds": round(time.monotonic() - t0, 2),
            "strict_exact": strict_pass,
            "physical_exact": phys_pass,
            "page_errors": page_errors,
            "metrics": {k: _f1_counts(*agg[k]) for k in metric_keys},
        }
        (out_dir / "summary_blind_only.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== TEST27_BLIND AGGREGATE SUMMARY (strictly blind, no per-page data) ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    summary = {
        "checkpoint": adapter.label,
        "ocr_checkpoint": ocr_adapter.label if ocr_adapter is not None else adapter.label,
        "region_check": not args.no_region_check,
        "weights_sha256": adapter.weights_sha256,
        "suite": args.suite,
        "neural_maps": args.neural_maps,
        "pages": len(cases),
        "total_seconds": round(time.monotonic() - t0, 2),
        "strict_exact": strict_pass,
        "physical_exact": phys_pass,
        "metrics": {k: _f1_counts(*v) for k, v in agg.items()},
    }
    summary.update(runtime_summary(list(page_results.values()), time.monotonic() - t0))
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "pages": page_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
