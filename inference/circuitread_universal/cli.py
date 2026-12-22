"""CircuitRead Universal — production command-line interface.

Single image or directory batch -> <name>.md + <name>.json + <name>.html per page.
The HTML is a fully self-contained OFFLINE review page (image embedded as data URI):
zoom / pan, click a component to highlight its pins & nets, click a net to highlight
every same-net terminal, and filter the component list by review-flag code.

    circuitread board.png --checkpoint CircuitRead-1.4-Mix --out ./out
    circuitread ./pages/ --checkpoint CircuitRead-1.4-Mix --out ./out
    circuitread ./pages/ --no-html --svg --bom --spice --out ./out

Generality contract enforced by eval_universal.py --lint (zero RGB/KiCad/dev-ID hacks).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

from html import escape
from urllib.parse import quote

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _preview_data_uri(image: Image.Image, max_edge: int = 2200, quality: int = 90) -> str:
    im = image.convert("RGB")
    w, h = im.size
    if max(w, h) > max_edge:
        s = max_edge / max(w, h)
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_review_html(doc: dict, image: Image.Image, source_name: str) -> str:
    """Self-contained offline review page. Overlay geometry uses original image coords."""
    w, h = doc["metadata"]["size"]
    data_uri = _preview_data_uri(image)
    payload = json.dumps({"doc": doc, "w": w, "h": h, "source": source_name}, ensure_ascii=False)
    payload = payload.replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__DATA_URI__", data_uri).replace("__PAYLOAD__", payload)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CircuitRead Review — __TITLE__</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--ink:#e6e8ee;--mut:#9aa3b2;--acc:#4da3ff;--net:#ffb454;--pin:#59d98c;--warn:#ff6b6b;--line:#2a2f3a}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:13px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
#app{display:flex;height:100vh}
#stage{flex:1;position:relative;overflow:hidden;background:#0a0c10}
#viewport{position:absolute;top:0;left:0;transform-origin:0 0;cursor:grab}
#viewport.drag{cursor:grabbing}
#viewport img{display:block;user-select:none;-webkit-user-drag:none}
#overlay{position:absolute;top:0;left:0;pointer-events:none}
#overlay .hit{pointer-events:all;cursor:pointer}
#side{width:360px;min-width:300px;background:var(--panel);border-left:1px solid var(--line);display:flex;flex-direction:column}
#side header{padding:10px 12px;border-bottom:1px solid var(--line)}
#side h1{font-size:14px;margin:0 0 4px}
.meta{color:var(--mut);font-size:11px;word-break:break-all}
#toolbar{display:flex;gap:6px;padding:8px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap}
button{background:#222735;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px 9px;cursor:pointer;font-size:12px}
button:hover{border-color:var(--acc)}
#tabs{display:flex;border-bottom:1px solid var(--line)}
.tab{flex:1;text-align:center;padding:8px;cursor:pointer;color:var(--mut);border-bottom:2px solid transparent}
.tab.on{color:var(--ink);border-bottom-color:var(--acc)}
#lists{flex:1;overflow:auto;padding:8px 12px}
.row{padding:6px 8px;border:1px solid var(--line);border-radius:6px;margin-bottom:6px;cursor:pointer;background:#12151c}
.row:hover{border-color:var(--acc)}
.row.sel{border-color:var(--acc);background:#1b2433}
.row .r{font-weight:600}.row .v{color:var(--mut)}
.row .cat{font-size:10px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
.flag{color:var(--warn);font-size:11px}
.badge{display:inline-block;background:#222735;border-radius:4px;padding:1px 6px;margin:2px 2px 0 0;font-size:11px;color:var(--mut)}
#filter{padding:8px 12px;border-bottom:1px solid var(--line)}
#filter select{width:100%;background:#12151c;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px}
.netline{stroke:var(--net);stroke-width:2;fill:none;opacity:.55}
.netline.hl{opacity:1;stroke-width:4}
.pin{fill:var(--pin);stroke:#04140b;stroke-width:1}
.pin.hl{fill:#fff;stroke:var(--pin);stroke-width:3}
.comp{fill:rgba(77,163,255,.12);stroke:var(--acc);stroke-width:1.5}
.comp.hl{fill:rgba(77,163,255,.30);stroke-width:3}
.lbl{fill:var(--ink);font:600 13px system-ui;paint-order:stroke;stroke:#0a0c10;stroke-width:3px}
#hint{position:absolute;left:10px;bottom:10px;color:var(--mut);background:rgba(10,12,16,.7);padding:5px 9px;border-radius:6px;font-size:11px}
.empty{color:var(--mut);padding:12px}
</style></head>
<body><div id="app">
<div id="stage">
  <div id="viewport"><img id="img" src="__DATA_URI__" alt="schematic"><svg id="overlay"></svg></div>
  <div id="hint">wheel = zoom · drag = pan · click component/net to highlight</div>
</div>
<div id="side">
  <header><h1 id="title">CircuitRead Review</h1><div class="meta" id="meta"></div></header>
  <div id="toolbar">
    <button id="zin">+</button><button id="zout">−</button><button id="fit">Fit</button>
    <button id="clear">Clear highlight</button>
  </div>
  <div id="filter"><select id="flagSel"><option value="">All components (no flag filter)</option></select></div>
  <div id="tabs"><div class="tab on" data-t="comp">Components</div><div class="tab" data-t="net">Nets</div><div class="tab" data-t="flag">Review flags</div></div>
  <div id="lists"></div>
</div>
</div>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const P=JSON.parse(document.getElementById('data').textContent);
const doc=P.doc,W=P.w,H=P.h;
document.getElementById('title').textContent='Review — '+P.source;
const m=doc.metadata;
document.getElementById('meta').textContent=`${m.checkpoint} · ${m.mode} · ${W}×${H} · ${doc.components.length} comp · ${doc.nets.length} nets · ${doc.terminals.length} pins`;
const img=document.getElementById('img'),vp=document.getElementById('viewport'),ov=document.getElementById('overlay'),stage=document.getElementById('stage');
ov.setAttribute('width',W);ov.setAttribute('height',H);ov.setAttribute('viewBox',`0 0 ${W} ${H}`);
ov.style.width=W+'px';ov.style.height=H+'px';
function imgNatural(){return {w:img.naturalWidth||W,h:img.naturalHeight||H};}
let scale=1,tx=0,ty=0;
function apply(){vp.style.transform=`translate(${tx}px,${ty}px) scale(${scale})`;}
function fit(){const n=imgNatural();const r=stage.getBoundingClientRect();scale=Math.min(r.width/n.w,r.height/n.h)*0.98;tx=(r.width-n.w*scale)/2;ty=(r.height-n.h*scale)/2;apply();}
img.onload=fit;window.addEventListener('resize',fit);
function zoomAt(cx,cy,f){const ns=Math.min(8,Math.max(0.05,scale*f));const k=ns/scale;tx=cx-(cx-tx)*k;ty=cy-(cy-ty)*k;scale=ns;apply();}
stage.addEventListener('wheel',e=>{e.preventDefault();const r=stage.getBoundingClientRect();zoomAt(e.clientX-r.left,e.clientY-r.top,e.deltaY<0?1.15:1/1.15);},{passive:false});
let drag=null;
stage.addEventListener('mousedown',e=>{drag={x:e.clientX,y:e.clientY,tx,ty};vp.classList.add('drag');});
window.addEventListener('mousemove',e=>{if(drag){tx=drag.tx+(e.clientX-drag.x);ty=drag.ty+(e.clientY-drag.y);apply();}});
window.addEventListener('mouseup',()=>{drag=null;vp.classList.remove('drag');});
document.getElementById('zin').onclick=()=>{const r=stage.getBoundingClientRect();zoomAt(r.width/2,r.height/2,1.25);};
document.getElementById('zout').onclick=()=>{const r=stage.getBoundingClientRect();zoomAt(r.width/2,r.height/2,0.8);};
document.getElementById('fit').onclick=fit;
// geometry indexes
const compByRef={};doc.components.forEach(c=>compByRef[c.ref]=c);
const termsByRef={};doc.terminals.forEach(t=>(termsByRef[t.ref]=termsByRef[t.ref]||[]).push(t));
const netByName={};doc.nets.forEach(n=>netByName[n.name]=n);
function compBox(ref){const ts=termsByRef[ref]||[];const c=compByRef[ref];if(!ts.length){const cx=c.center[0],cy=c.center[1];return[cx-20,cy-20,cx+20,cy+20];}
 let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;ts.forEach(t=>{x0=Math.min(x0,t.xy[0]);y0=Math.min(y0,t.xy[1]);x1=Math.max(x1,t.xy[0]);y1=Math.max(y1,t.xy[1]);});
 const pad=12;return[x0-pad,y0-pad,x1+pad,y1+pad];}
const NS='http://www.w3.org/2000/svg';
function el(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;}
const gNet=el('g',{}),gComp=el('g',{}),gPin=el('g',{}),gLbl=el('g',{});
ov.append(gNet,gComp,gPin,gLbl);
const netEls={},compEls={},pinEls=[];
doc.nets.forEach(n=>{const pts=(n.endpoints||[]).map(e=>e.xy);if(pts.length<2)return;
 const pl=el('polyline',{points:pts.map(p=>p.join(',')).join(' '),class:'netline hit'});
 pl.addEventListener('click',ev=>{ev.stopPropagation();selectNet(n.name);});gNet.append(pl);netEls[n.name]=pl;});
doc.components.forEach(c=>{const b=compBox(c.ref);const r=el('rect',{x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],rx:4,class:'comp hit'});
 r.addEventListener('click',ev=>{ev.stopPropagation();selectComp(c.ref);});gComp.append(r);compEls[c.ref]=r;
 const t=el('text',{x:b[0],y:b[1]-4,class:'lbl'});t.textContent=c.ref+(c.value?' '+c.value:'');gLbl.append(t);});
doc.terminals.forEach(t=>{const c=el('circle',{cx:t.xy[0],cy:t.xy[1],r:5,class:'pin hit'});
 c.addEventListener('click',ev=>{ev.stopPropagation();selectComp(t.ref);});gPin.append(c);pinEls.push({el:c,t});});
function clearHl(){Object.values(netEls).forEach(e=>e.classList.remove('hl'));Object.values(compEls).forEach(e=>e.classList.remove('hl'));pinEls.forEach(p=>p.el.classList.remove('hl'));document.querySelectorAll('.row.sel').forEach(r=>r.classList.remove('sel'));}
document.getElementById('clear').onclick=()=>{clearHl();};
function markRow(sel){const r=document.querySelector(sel);if(r){r.classList.add('sel');r.scrollIntoView({block:'nearest'});}}
function selectComp(ref){clearHl();const c=compByRef[ref];if(!c)return;compEls[ref]&&compEls[ref].classList.add('hl');
 const nets=new Set();(termsByRef[ref]||[]).forEach(t=>{nets.add(t.net);pinEls.forEach(p=>{if(p.t.ref===ref)p.el.classList.add('hl');});});
 nets.forEach(n=>{netEls[n]&&netEls[n].classList.add('hl');const nn=netByName[n];if(nn)(nn.endpoints||[]).forEach(e=>{if(e.ref!==ref){compEls[e.ref]&&compEls[e.ref].classList.add('hl');pinEls.forEach(p=>{if(p.t.ref===e.ref)p.el.classList.add('hl');});}});});
 setTab('comp');markRow(`[data-ref="${CSS.escape(ref)}"]`);}
function selectNet(name){clearHl();const n=netByName[name];if(!n)return;netEls[name]&&netEls[name].classList.add('hl');
 (n.endpoints||[]).forEach(e=>{compEls[e.ref]&&compEls[e.ref].classList.add('hl');pinEls.forEach(p=>{if(p.t.ref===e.ref)p.el.classList.add('hl');});});
 setTab('net');markRow(`[data-net="${CSS.escape(name)}"]`);}
// side lists
const lists=document.getElementById('lists');let tab='comp';
const flagCodes=[...new Set((doc.review_flags||[]).map(f=>f.code))];
const sel=document.getElementById('flagSel');flagCodes.forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=c;sel.append(o);});
function flagsFor(ref){return (doc.review_flags||[]).filter(f=>f.target===ref);}
function safeText(value){
 const span=document.createElement('span');
 span.textContent=String(value);
 return span.innerHTML;
}
function render(){lists.innerHTML='';
 if(tab==='comp'){const fc=sel.value;const cs=doc.components.filter(c=>!fc||flagsFor(c.ref).some(f=>f.code===fc));
  if(!cs.length){lists.innerHTML='<div class="empty">No components match.</div>';return;}
  cs.forEach(c=>{const d=document.createElement('div');d.className='row';d.dataset.ref=c.ref;
   const fl=flagsFor(c.ref).map(f=>f.code);
   d.innerHTML=`<div class="r">${safeText(c.ref)} <span class="v">${safeText(c.value||'')}</span></div><div class="cat">${safeText(c.category)} · ${safeText(c.status)}</div>`+(fl.length?`<div class="flag">⚑ ${safeText([...new Set(fl)].join(', '))}</div>`:'');
   d.onclick=()=>selectComp(c.ref);lists.append(d);});}
 else if(tab==='net'){if(!doc.nets.length){lists.innerHTML='<div class="empty">No nets.</div>';return;}
  doc.nets.forEach(n=>{const d=document.createElement('div');d.className='row';d.dataset.net=n.name;
   d.innerHTML=`<div class="r">${safeText(n.name)}</div><div class="cat">${safeText(n.scope)} · ${safeText((n.endpoints||[]).length)} endpoints</div><div class="v">${safeText((n.endpoints||[]).map(e=>e.ref+'.'+e.pin).join(', '))}</div>`;
   d.onclick=()=>selectNet(n.name);lists.append(d);});}
 else{const fs=doc.review_flags||[];if(!fs.length){lists.innerHTML='<div class="empty">No review flags — clean page.</div>';return;}
  const byCode={};fs.forEach(f=>(byCode[f.code]=byCode[f.code]||[]).push(f));
  for(const code in byCode){const h=document.createElement('div');h.className='cat';h.style.margin='8px 0 4px';h.textContent=`${code} (${byCode[code].length})`;lists.append(h);
   byCode[code].forEach(f=>{const d=document.createElement('div');d.className='row';d.innerHTML=`<div class="r">${safeText(f.target)}</div><div class="v">${safeText(f.detail||'')}</div>`;d.onclick=()=>{if(compByRef[f.target])selectComp(f.target);};lists.append(d);});}}
}
function setTab(t){tab=t;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x.dataset.t===t));render();}
document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>setTab(x.dataset.t));
sel.onchange=render;
stage.addEventListener('click',()=>clearHl());
render();
</script></body></html>
"""
_HTML_TEMPLATE = _HTML_TEMPLATE.replace("__TITLE__", "schematic")


def _collect_inputs(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXTS)
    return [path]


def main() -> int:
    ap = argparse.ArgumentParser(description="CircuitRead Universal production CLI")
    ap.add_argument("input", type=Path, help="Image file or directory of images")
    ap.add_argument("--out", type=Path, default=Path("./circuitread_out"), help="Output directory")
    ap.add_argument("--checkpoint", type=str, default="CircuitRead-1.4-Mix")
    ap.add_argument("--ocr-checkpoint", type=str, default=None)
    ap.add_argument("--geom-checkpoint", help="Local geometry U-Net checkpoint")
    ap.add_argument("--geom-routes", help="all or comma-separated mono,fused,color")
    ap.add_argument("--no-geom", action="store_true")
    ap.add_argument("--neural-maps", action=argparse.BooleanOptionalAction, default=False,
                    help="Opt into legacy stitched VLM heatmaps")
    ap.add_argument("--no-region-check", action="store_true")
    ap.add_argument("--no-gray-fallback", action="store_true",
                    help="Disable the lazy hue-invariant neural-gray rescue on collapsed color pages")
    ap.add_argument("--spice", action="store_true", help="Write a SPICE connectivity deck (.cir)")
    ap.add_argument("--bom", action="store_true", help="Write a placement BOM (.csv)")
    ap.add_argument("--svg", action="store_true", help="Write editable Semantic Circuit-SVG")
    ap.add_argument("--no-html", action="store_true", help="Skip HTML review pages")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    inputs = _collect_inputs(args.input)
    if not inputs:
        print(f"No images found at {args.input}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    if __package__:
        from .api import CircuitReadUniversalPipeline
        from .exporters import to_bom, to_spice
    else:
        from api import CircuitReadUniversalPipeline
        from exporters import to_bom, to_spice
    pipe = CircuitReadUniversalPipeline(
        checkpoint=args.checkpoint, use_neural_maps=args.neural_maps,
        geom_checkpoint=False if args.no_geom else args.geom_checkpoint,
        geom_routes=args.geom_routes,
        ocr_checkpoint=args.ocr_checkpoint, batch_size=args.batch, region_check=not args.no_region_check,
        gray_fallback=not args.no_gray_fallback,
    )
    summary = []
    t0 = time.monotonic()
    for p in inputs:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
        out = pipe.process(im, source_name=p.name)
        stem = p.stem
        doc = out["doc"]
        extra_files = []
        for enabled, suffix, export in ((args.spice, ".cir", to_spice), (args.bom, ".csv", to_bom)):
            if enabled:
                path = args.out / (stem + suffix)
                path.write_text(export(doc), encoding="utf-8", newline="")
                extra_files.append(path.name)
        if args.svg:
            (args.out / f"{stem}.svg").write_text(out["svg"], encoding="utf-8")
        (args.out / f"{stem}.net").write_text(out["netlist"], encoding="utf-8")
        (args.out / f"{stem}.md").write_text(out["markdown"], encoding="utf-8")
        (args.out / f"{stem}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.no_html:
            (args.out / f"{stem}.html").write_text(build_review_html(doc, im, p.name), encoding="utf-8")
        rec = {"source": p.name, "seconds": out["seconds"], "components": len(doc["components"]),
               "terminals": len(doc["terminals"]), "nets": len(doc["nets"]),
               "review_flags": len(doc.get("review_flags", [])),
               "outputs": [f"{stem}.md", f"{stem}.json", f"{stem}.net"] + extra_files + ([f"{stem}.svg"] if args.svg else []) + ([] if args.no_html else [f"{stem}.html"])}
        summary.append(rec)
        print(f"[{p.name}] {out['seconds']:5.1f}s | comp={rec['components']} pins={rec['terminals']} "
              f"nets={rec['nets']} flags={rec['review_flags']}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"checkpoint": pipe.checkpoint, "mode": pipe.mode, "total_seconds": round(time.monotonic() - t0, 2),
         "pages": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(summary) > 1 and not args.no_html:
        (args.out / "index.html").write_text(_build_index(summary, pipe.checkpoint), encoding="utf-8")
    print(f"DONE {len(summary)} page(s) -> {args.out}", flush=True)
    return 0


def _build_index(summary: list[dict], checkpoint: str) -> str:
    rows = []
    for r in summary:
        stem = quote(Path(r["source"]).stem, safe="")
        flag = r["review_flags"]
        rows.append(
            f'<tr><td><a href="{stem}.html">{escape(r["source"])}</a></td>'
            f'<td>{r["components"]}</td><td>{r["terminals"]}</td><td>{r["nets"]}</td>'
            f'<td class="{"warn" if flag else ""}">{flag}</td><td>{r["seconds"]}s</td>'
            f'<td><a href="{stem}.md">md</a> · <a href="{stem}.json">json</a></td></tr>')
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>CircuitRead batch review</title>"
            "<style>body{background:#0f1115;color:#e6e8ee;font:14px system-ui;margin:24px}"
            "h1{font-size:18px}table{border-collapse:collapse;width:100%;max-width:900px}"
            "td,th{border:1px solid #2a2f3a;padding:6px 10px;text-align:left}th{background:#171a21}"
            "a{color:#4da3ff}.warn{color:#ff6b6b;font-weight:600}</style></head><body>"
            f"<h1>CircuitRead Universal — batch review ({escape(checkpoint)})</h1>"
            f"<p>{len(summary)} pages · click a page for the interactive offline review.</p>"
            "<table><tr><th>page</th><th>comp</th><th>pins</th><th>nets</th><th>flags</th><th>time</th><th>files</th></tr>"
            + "".join(rows) + "</table></body></html>")


if __name__ == "__main__":
    raise SystemExit(main())
