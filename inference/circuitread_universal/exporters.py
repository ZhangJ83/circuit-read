"""Deterministic SPICE connectivity and per-placement BOM exports.

A versioned graph record preserves geometry, Unicode names and review
annotations that neither target format represents natively. The read-back
helpers recover the original prediction, not subsequent edits to the export.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import re
from collections import Counter, defaultdict
from math import ceil


def _record(doc):
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _cell(value):
    """Prevent OCR text from becoming spreadsheet formulas."""
    s = str(value if value is not None else "")
    if s.lstrip().startswith(("=", "+", "-", "@")) or s.startswith(("\t", "\r", "\n")):
        return "'" + s
    return s


def to_bom(doc: dict) -> str:
    """Write one row per placement. DNP rows have zero build quantity."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(
        [
            "Reference",
            "Quantity",
            "Value",
            "Footprint",
            "Manufacturer",
            "PartNumber",
            "Category",
            "Status",
            "Pins",
            "Flags",
            "GraphPart",
            "GraphJSON",
        ]
    )
    counts = Counter(t["ref"] for t in doc.get("terminals", []))
    parts = doc.get("components", [])
    # Split the JSON by character count. Each field is individually
    # escaped, so rows may be re-sorted without losing the source graph.
    source = _record(doc)
    n = max(1, len(parts), ceil(len(source) / 12000))
    width = ceil(len(source) / n)
    for i in range(n):
        if i < len(parts):
            c = parts[i]
            ref = c["ref"]
            flags = c.get("flags") or []
            status = c.get("status") or ""
            qty = 0 if _dnp(c) else 1
            fields = [
                ref,
                qty,
                c.get("value"),
                c.get("footprint"),
                c.get("manufacturer"),
                c.get("mpn") or c.get("part_number"),
                c.get("category"),
                status,
                counts[ref],
                " | ".join(map(str, flags)),
            ]
        else:
            fields = ["", 0, "", "", "", "", "", "metadata", 0, ""]
        writer.writerow(
            [*map(_cell, fields), f"CR1-{i + 1}-{n}", "json:" + source[i * width : (i + 1) * width]]
        )
    return out.getvalue()


def from_bom(text: str) -> dict:
    chunks = {}
    count = None
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"), newline="")):
        tag = re.fullmatch(r"CR1-(\d+)-(\d+)", row.get("GraphPart") or "")
        data = row.get("GraphJSON") or ""
        if not tag or not data.startswith("json:"):
            raise ValueError("Missing graph record")
        index, total = map(int, tag.groups())
        if count not in (None, total) or index in chunks or not 1 <= index <= total:
            raise ValueError("Invalid graph sequence")
        count = total
        chunks[index] = data[5:]
    if count != len(chunks):
        raise ValueError("Incomplete graph record")
    return json.loads("".join(chunks[i] for i in sorted(chunks)))


def _dnp(c):
    return (
        str(c.get("status", "")).lower().startswith("dnp")
        or "dnp_crossed" in (c.get("flags") or [])
        or c.get("dnp") is True
    )


def _natural(token):
    return tuple(
        (0, int(x)) if x.isdecimal() and len(x) < 20 else (1, x.casefold())
        for x in re.split(r"([0-9]+)", str(token))
    )


def _unique(raw, used, prefix):
    name = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw)).strip("_")[:40]
    base = prefix + name
    key, i = base, 1
    while key.upper() in used:
        i += 1
        key = f"{base}_{i}"
    used.add(key.upper())
    return key


def _passive_value(kind, raw):
    value = str(raw or "").strip().replace("µ", "u").replace("μ", "u")
    unit = {"R": r"(?:[Oo][Hh][Mm][Ss]?|Ω)", "C": "F", "L": "[Hh]"}[kind]
    value = re.sub(unit + "$", "", value).strip()
    if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
        return value
    match = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)\s*(meg|MEG|Meg|[RrTGMKkmuUnNpPf])(\d*)", value)
    if not match:
        return None
    number, scale, digits = match.groups()
    if digits:
        if "." in number:
            return None
        number += "." + digits
    if scale in ("r", "R"):
        if kind != "R":
            return None
        scale = ""
    elif scale == "M":
        scale = "MEG"
    return number + scale


def _wrap(words):
    line = ""
    for word in words:
        if line and len(line) + len(word) > 75:
            yield line
            line = "+"
        line = (line + " " + word).strip()
    yield line


def to_spice(doc: dict) -> str:
    """Produce a .cir connectivity deck. Unknown devices require real models."""
    output = [
        "CircuitRead connectivity draft",
        "* Verify pin order, values and models before simulation.",
    ]
    encoded = base64.b64encode(_record(doc).encode("utf8")).decode("ascii")
    output.extend("* CR1 " + encoded[i : i + 68] for i in range(0, len(encoded), 68))
    pins = defaultdict(list)
    for t in doc.get("terminals", []):
        pins[t["ref"]].append(t)
    components = list(doc.get("components", []))
    refs = {c["ref"] for c in components}
    components.extend({"ref": r, "status": "orphan"} for r in pins if r not in refs)
    labels = {str(t["net"]) for ts in pins.values() for t in ts if t.get("net") not in (None, "")}
    ground = next((g for g in ("0", "GND") if g in labels), None)
    used_nodes = {"0"}
    nodes = {
        name: ("0" if name == ground else _unique(name, used_nodes, "N_")) for name in sorted(labels)
    }
    for label, node in nodes.items():
        output.append(f"* {node} = {json.dumps(label, ensure_ascii=True)}")
    if ground is None:
        output.append("* No explicit reference node. Supply one before simulation.")
    used, models = set(), []
    for i, c in enumerate(sorted(components, key=lambda c: _natural(c["ref"])), 1):
        ref = c["ref"]
        terms = sorted(pins.get(ref, ()), key=lambda t: _natural(t["pin"]))
        ports = []
        for t in terms:
            name = t.get("net")
            ports.append(
                nodes[str(name)] if name not in (None, "") else _unique("open", used_nodes, "N_")
            )
        output.append(
            "* " + json.dumps([ref, c.get("value"), [t["pin"] for t in terms]], ensure_ascii=True)
        )
        if _dnp(c) or not ports:
            output.append("* Omitted from active circuit: DNP or no contacts")
            continue
        passive = re.fullmatch(r"([RCL])\d+[A-Za-z]?", str(ref), re.IGNORECASE)
        if passive and len(ports) == 2:
            kind = passive[1].upper()
            value = _passive_value(kind, c.get("value"))
            if value is not None:
                output.extend(_wrap([_unique(str(ref)[1:], used, kind), *ports, value]))
                continue
        model = f"CR_PART_{i}"
        output.extend(_wrap([_unique(ref, used, "X_"), *ports, model]))
        models.extend(_wrap([".SUBCKT", model, *[f"P{j + 1}" for j in range(len(ports))]]))
        models.extend(["* Connectivity stub only. Supply the device model.", ".ENDS " + model])
    return "\n".join(output + models + [".END", ""])


def from_spice(text: str) -> dict:
    chunks = [line[6:] for line in text.splitlines() if line.startswith("* CR1 ")]
    if not chunks:
        raise ValueError("Missing graph record")
    return json.loads(base64.b64decode("".join(chunks), validate=True))
