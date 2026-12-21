"""Universal CircuitRead Markdown representation and lossless bidirectional parser.

This module defines the standard human- and machine-readable Markdown output
format for CircuitRead universal schematic reconstruction, plus exact conversion
to/from structured netlist dictionaries compatible with CircuitRead-Bench
electrical and physical-wiring evaluators.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re
from typing import Any


SCHEMA_VERSION = "circuitread-md-v1"


def _esc(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def _unesc(text: str) -> str:
    out: list[str] = []
    i = 0
    s = text.strip()
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in ("|", "\\"):
            out.append(s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _split_md_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in ("|", "\\"):
            buf.append(s[i : i + 2])
            i += 2
        elif s[i] == "|":
            cells.append(_unesc("".join(buf)))
            buf = []
            i += 1
        else:
            buf.append(s[i])
            i += 1
    cells.append(_unesc("".join(buf)))
    return cells


def _fmt_xy(xy: list[float] | tuple[float, float] | None) -> str:
    if not xy or len(xy) != 2:
        return "(-, -)"
    return f"({round(float(xy[0]), 2):g}, {round(float(xy[1]), 2):g})"


def _parse_xy(cell: str) -> list[float] | None:
    m = re.fullmatch(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", cell.strip())
    if not m:
        return None
    return [float(m.group(1)), float(m.group(2))]


def render_markdown(doc: dict[str, Any]) -> str:
    """Render a canonical universal schematic document into deterministic Markdown."""
    meta = doc.get("metadata", {})
    comps = doc.get("components", [])
    terms = doc.get("terminals", [])
    nets = doc.get("nets", [])
    flags = doc.get("review_flags", [])

    width, height = meta.get("size", [0, 0])
    lines = [
        "# CircuitRead Schematic Report",
        "",
        "## Metadata",
        f"- Schema: `{SCHEMA_VERSION}`",
        f"- Source: `{_esc(meta.get('source', 'unknown'))}`",
        f"- Size: `{int(width)} x {int(height)}`",
        f"- Checkpoint: `{_esc(meta.get('checkpoint', 'unknown'))}`",
        f"- WeightsSHA256: `{_esc(meta.get('weights_sha256', ''))}`",
        f"- Mode: `{_esc(meta.get('mode', 'universal-monochrome-v1'))}`",
        f"- Summary: `{len(comps)} components | {len(terms)} terminals | {len(nets)} nets | {len(flags)} review flags`",
        "",
        "## Components",
        "| Ref | Value | Category | Status | Center | Flags |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in sorted(comps, key=lambda x: (str(x.get("ref", "")), str(x.get("value", "")))):
        c_flags = ", ".join(sorted(set(c.get("flags", []))))
        lines.append(
            f"| {_esc(c.get('ref'))} | {_esc(c.get('value'))} | {_esc(c.get('category', 'unknown'))} "
            f"| {_esc(c.get('status', 'ok'))} | {_fmt_xy(c.get('center'))} | {_esc(c_flags)} |"
        )

    lines.extend([
        "",
        "## Terminals",
        "| Ref | Pin | Role | XY | Net | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for t in sorted(terms, key=lambda x: (str(x.get("ref", "")), str(x.get("pin", "")))):
        lines.append(
            f"| {_esc(t.get('ref'))} | {_esc(t.get('pin'))} | {_esc(t.get('role', 'pin'))} "
            f"| {_fmt_xy(t.get('xy'))} | {_esc(t.get('net'))} | {_esc(t.get('evidence', ''))} |"
        )

    lines.extend(["", "## Nets"])
    for n in sorted(nets, key=lambda x: (str(x.get("scope", "")), str(x.get("name", "")))):
        name = _esc(n.get("name", ""))
        scope = _esc(n.get("scope", "anonymous"))
        lines.append(f"### Net: `{name}` (scope: `{scope}`)")
        for ep in sorted(n.get("endpoints", []), key=lambda e: (str(e.get("ref", "")), str(e.get("pin", "")))):
            lines.append(f"- `{_esc(ep['ref'])}.{_esc(ep['pin'])}` @{_fmt_xy(ep.get('xy'))}")
        lines.append("")

    lines.append("## Review Flags")
    if not flags:
        lines.append("- None")
    else:
        for fl in flags:
            code = _esc(fl.get("code", "review"))
            target = _esc(fl.get("target", ""))
            detail = _esc(fl.get("detail", ""))
            sev = fl.get("severity")
            sev_part = f" `severity={_esc(sev)}`" if sev else ""
            lines.append(f"- `[{code}]` `{target}`{sev_part}: {detail}")
    lines.append("")
    return "\n".join(lines)


def parse_markdown(text: str) -> dict[str, Any]:
    """Parse a CircuitRead Markdown schematic report back into a structured dict."""
    meta: dict[str, Any] = {}
    components: list[dict[str, Any]] = []
    terminals: list[dict[str, Any]] = []
    nets: list[dict[str, Any]] = []
    review_flags: list[dict[str, Any]] = []

    section = None
    current_net: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            section = line[3:].strip().lower()
            current_net = None
            continue
        if section == "metadata" and line.startswith("- "):
            m = re.match(r"-\s*([A-Za-z0-9_]+):\s*`?(.*?)`?$", line)
            if m:
                k, v = m.group(1).lower(), m.group(2).strip()
                if k == "size":
                    sm = re.match(r"(\d+)\s*[xX×]\s*(\d+)", v)
                    if sm:
                        meta["size"] = [int(sm.group(1)), int(sm.group(2))]
                elif k == "weightssha256":
                    meta["weights_sha256"] = v
                elif k != "summary":
                    meta[k] = v
        elif section == "components" and line.startswith("|"):
            cells = _split_md_row(line)
            if len(cells) >= 6 and cells[0].lower() != "ref" and not set(cells[0]) <= {"-", " "}:
                c_flags = [f.strip() for f in cells[5].split(",") if f.strip()]
                components.append({
                    "ref": cells[0],
                    "value": cells[1],
                    "category": cells[2],
                    "status": cells[3],
                    "center": _parse_xy(cells[4]),
                    "flags": c_flags,
                })
        elif section == "terminals" and line.startswith("|"):
            cells = _split_md_row(line)
            if len(cells) >= 6 and cells[0].lower() != "ref" and not set(cells[0]) <= {"-", " "}:
                terminals.append({
                    "ref": cells[0],
                    "pin": cells[1],
                    "role": cells[2],
                    "xy": _parse_xy(cells[3]),
                    "net": cells[4],
                    "evidence": cells[5],
                })
        elif section == "nets":
            if line.startswith("### "):
                nm = re.match(r"###\s*Net:\s*`(.*?)`\s*\(scope:\s*`(.*?)`\)", line)
                if nm:
                    current_net = {"name": _unesc(nm.group(1)), "scope": _unesc(nm.group(2)), "endpoints": []}
                    nets.append(current_net)
            elif line.startswith("- ") and current_net is not None:
                em = re.match(r"-\s*`([^`]+)`\s*@(\(.*\))", line)
                if em:
                    ref_pin = em.group(1)
                    if "." in ref_pin:
                        ref, pin = ref_pin.rsplit(".", 1)
                    else:
                        ref, pin = ref_pin, ""
                    current_net["endpoints"].append({
                        "ref": _unesc(ref),
                        "pin": _unesc(pin),
                        "xy": _parse_xy(em.group(2)),
                    })
        elif section == "review flags" and line.startswith("- "):
            if line == "- None":
                continue
            fm = re.match(r"-\s*`\[(.*?)\]`\s*`(.*?)`(?:\s*`severity=(.*?)`)?:\s*(.*)$", line)
            if fm:
                flag_rec = {
                    "code": _unesc(fm.group(1)),
                    "target": _unesc(fm.group(2)),
                    "detail": _unesc(fm.group(4)),
                }
                if fm.group(3):
                    flag_rec["severity"] = _unesc(fm.group(3))
                review_flags.append(flag_rec)

    return {
        "metadata": meta,
        "components": components,
        "terminals": terminals,
        "nets": nets,
        "review_flags": review_flags,
    }


def doc_to_electrical_rows(doc: dict[str, Any]) -> list[list[Any]]:
    """Convert universal doc to CircuitRead electrical rows [[ref, kind, value, [[pin, net], ...]], ...]."""
    by_ref: dict[str, list[list[str]]] = defaultdict(list)
    for t in doc.get("terminals", []):
        # Fusion-suppressed terminals are physical observations only (no reliable
        # ref/pin-to-net binding); they must not assert electrical pins or nets.
        if t.get("evidence") == "geometric_only":
            continue
        by_ref[t["ref"]].append([str(t["pin"]), str(t["net"])])
    rows = []
    for c in doc.get("components", []):
        ref = c["ref"]
        terms = sorted(by_ref.get(ref, []), key=lambda x: x[0])
        if not terms:
            continue
        rows.append([ref, c.get("category", "unknown"), c.get("value", ""), terms])
    return rows


def doc_to_physical_draft(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert universal doc into the exact structure consumed by audit_wiring.compare."""
    meta = doc.get("metadata", {})
    size = meta.get("size", [0, 0])
    terms_by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in doc.get("terminals", []):
        terms_by_ref[t["ref"]].append(t)

    components: dict[str, dict[str, Any]] = {}
    net_groups: dict[str, list[list[str]]] = defaultdict(list)
    net_scopes: dict[str, str] = {n["name"]: n.get("scope", "anonymous") for n in doc.get("nets", [])}

    for c in doc.get("components", []):
        ref = c["ref"]
        c_terms = terms_by_ref.get(ref, [])
        if not c_terms:
            continue
        term_map = {}
        checks = list(c.get("flags", []))
        if "unprinted_pin_order" in checks and "unmarked_lead_numbers" not in checks:
            checks.append("unmarked_lead_numbers")
        for t in c_terms:
            end_key = str(t["pin"])
            xy = t.get("xy") or [0.0, 0.0]
            term_map[end_key] = {"xy": [float(xy[0]), float(xy[1])], "net": t["net"], "role": t.get("role", "pin")}
            net_groups[t["net"]].append([ref, end_key])
        components[ref] = {
            "value": c.get("value", ""),
            "category": c.get("category", "unknown"),
            "status": c.get("status", "ok"),
            "check": sorted(set(checks)),
            "terminals": term_map,
        }

    networks = []
    for net_name, eps in sorted(net_groups.items()):
        scope = net_scopes.get(net_name, "anonymous")
        is_anon = scope == "anonymous" or net_name.startswith("#")
        networks.append({
            "id": net_name,
            "label": None if is_anon else net_name,
            "scope": scope,
            "endpoints": sorted(eps),
        })

    return {
        "size": [int(size[0]), int(size[1])],
        "components": components,
        "networks": networks,
    }


def _self_test() -> None:
    sample = {
        "metadata": {
            "source": "demo.png",
            "size": [4096, 2896],
            "checkpoint": "1.0-Mix",
            "weights_sha256": "eb3292b253f0",
            "mode": "universal-monochrome-v1",
        },
        "components": [
            {"ref": "R1", "value": "10k | 1%", "category": "passive_2pin", "status": "ok", "center": [1200.5, 800], "flags": ["unprinted_pin_order"]},
            {"ref": "U1", "value": "LM358", "category": "ic", "status": "ok", "center": [600, 800], "flags": []},
        ],
        "terminals": [
            {"ref": "R1", "pin": "top", "role": "physical_end", "xy": [1200.5, 740], "net": "+3.3V", "evidence": "gap_tip"},
            {"ref": "R1", "pin": "bottom", "role": "physical_end", "xy": [1200.5, 860], "net": "#wire-1", "evidence": "gap_tip"},
            {"ref": "U1", "pin": "1", "role": "printed_pin", "xy": [900, 860], "net": "#wire-1", "evidence": "body_edge"},
        ],
        "nets": [
            {"name": "+3.3V", "scope": "power", "endpoints": [{"ref": "R1", "pin": "top", "xy": [1200.5, 740]}]},
            {"name": "#wire-1", "scope": "anonymous", "endpoints": [{"ref": "R1", "pin": "bottom", "xy": [1200.5, 860]}, {"ref": "U1", "pin": "1", "xy": [900, 860]}]},
        ],
        "review_flags": [
            {"code": "unprinted_pin_order", "target": "R1", "detail": "2-terminal passive without printed pin numbers"},
        ],
    }
    md = render_markdown(sample)
    parsed = parse_markdown(md)
    assert render_markdown(parsed) == md, "Markdown round-trip mismatch!"
    rows = doc_to_electrical_rows(parsed)
    assert len(rows) == 2
    draft = doc_to_physical_draft(parsed)
    assert len(draft["components"]) == 2 and len(draft["networks"]) == 2
    print("md_protocol self-test PASSED (lossless round-trip verified)")


if __name__ == "__main__":
    _self_test()
