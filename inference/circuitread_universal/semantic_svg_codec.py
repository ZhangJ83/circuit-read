"""Editable electrical primitives. Coordinates are in source image pixels."""
import json
from xml.etree import ElementTree as ET

def to_semantic_svg(doc, front=None, discovered=None):
    w,h=doc["metadata"]["size"]
    front=front or {}
    discovered=discovered or {}
    k=float(discovered.get("coord_scale",1))
    unit=max(1.,getattr(front.get("scale"),"char_h",min(w,h)/100)*k)
    root=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width=str(w),height=str(h),
                    viewBox=f"0 0 {w} {h}",fill="none",stroke="black",
                    **{"stroke-width":str(max(1,unit*.09)),"stroke-linecap":"round"})
    ET.SubElement(root,"rect",width="100%",height="100%",fill="white",stroke="none")
    layers={s:ET.SubElement(root,"g",id=s) for s in ("wires","junctions","components","pins","labels")}
    def attrs(**kw):
        return {"data-"+a:str(b) for a,b in kw.items()}
    def label(text,x,y,**data):
        if text:
            ET.SubElement(layers["labels"],"text",x=str(x),y=str(y),fill="black",stroke="none",
                          **{"font-family":"sans-serif","font-size":str(unit),**attrs(**data)}).text=str(text)
    wires=front.get("wires",{})
    names=front.get("_group_names",{})
    for seg,g in zip(wires.get("segments",()),wires.get("groups",()),strict=True):
        x,y,u,v=[round(float(p)*k,2) for p in seg]
        ET.SubElement(layers["wires"],"path",d=f"M{x} {y}L{u} {v}",**attrs(net=names.get(g,f"#wire-{g}")))
    for x,y in wires.get("junctions",()):
        ET.SubElement(layers["junctions"],"circle",cx=str(x*k),cy=str(y*k),r=str(unit*.16),fill="black")
    boxes={c["ref"]:c["box"] for c in discovered.get("components",()) if c.get("box")}
    symbols=(front.get("chroma") or {}).get("symbol_mask")
    bounds={}
    text_boxes={}
    for t in discovered.get("all_texts",()):
        if t.get("text"):text_boxes.setdefault(t["text"],[]).append(t["box"])
    def caption(txt,x,y,cx,cy,**data):
        options=text_boxes.get(txt,[])
        if options:
            box=min(options,key=lambda b:(k*b[0]-cx)**2+(k*b[1]-cy)**2)
            if abs(box[0]*k-cx)+abs(box[1]*k-cy)<max(14*unit,abs(cx-x)+abs(cy-y)+6*unit):
                options.remove(box)
                x,y=box[0]*k,box[3]*k
        label(txt,x,y,**data)
    for c in doc["components"]:
        ref,val=c["ref"],c["value"]
        cx,cy=c["center"]
        x,y,u,v=[p*k for p in boxes[ref]] if ref in boxes else [cx-unit,cy-unit,cx+unit,cy+unit]
        bounds[ref]=(x,y,u,v)
        data=attrs(ref=ref,val=val,category=c["category"])
        g=ET.SubElement(layers["components"],"g",data)
        paths=[]
        if symbols is not None and ref in boxes:
            import cv2
            l,t,r,b=[max(0,round(z)) for z in boxes[ref]]
            mask=symbols[t:b,l:r].astype("uint8")
            if mask.size:
                contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    pts=cv2.approxPolyDP(contour,max(.55,unit*.025/k),True).reshape(-1,2)
                    if len(pts)>2:
                        paths.append("M"+"L".join(f"{(l+i)*k:.2f} {(t+j)*k:.2f}" for i,j in pts)+"Z")
        if paths:
            ET.SubElement(g,"path",d="".join(paths),fill="black",stroke="none",**{"fill-rule":"evenodd"})
        else:
            ET.SubElement(g,"rect",x=str(x),y=str(y),width=str(max(1,u-x)),height=str(max(1,v-y)))
        caption(ref,x,y-unit*.25,cx,cy,ref=ref)
        caption(val,x,v+unit,cx,cy,ref=ref,val=val)
    for t in doc["terminals"]:
        x,y=t["xy"]
        data=dict(ref=t["ref"],pin=t["pin"],net=t["net"])
        g=ET.SubElement(layers["pins"],"g",attrs(**data))
        if t["ref"] in bounds:
            l,a,r,b=bounds[t["ref"]]
            ET.SubElement(g,"path",d=f"M{x} {y}L{min(r,max(l,x))} {min(b,max(a,y))}")
        ET.SubElement(g,"circle",cx=str(x),cy=str(y),r=str(unit*.12),fill="black")
        if t.get("role")=="printed_pin":
            label(t["pin"],x+unit*.15,y-unit*.15,**data)
    nets={n["name"] for n in doc["nets"]}
    for t in discovered.get("label_candidates",()):
        if t["text"] in nets:
            label(t["text"],t["box"][0]*k,t["box"][3]*k,net=t["text"])
    return ET.tostring(root,encoding="unicode")

def electrical_facts(svg):
    root=ET.fromstring(svg)
    def rows(layer,fields):
        return sorted(tuple(g.attrib["data-"+f] for f in fields) for g in root.find(f"{{*}}g[@id='{layer}']"))
    return rows("components",("ref","val")),rows("pins",("ref","pin","net"))

def to_netlist(doc):
    """KiCad legacy S-expression connectivity for downstream import."""
    q=lambda s:json.dumps(str(s),ensure_ascii=False)
    lines=["(export (version D)"," (components"]
    for c in doc["components"]:
        lines.append(f'  (comp (ref {q(c["ref"])}) (value {q(c["value"])}))')
    lines.extend([" )"," (nets"])
    for i,n in enumerate(doc["nets"],1):
        lines.append(f'  (net (code {i}) (name {q(n["name"])})')
        for ep in n["endpoints"]:
            lines.append(f'   (node (ref {q(ep["ref"])}) (pin {q(ep["pin"])}))')
        lines.append("  )")
    return "\n".join(lines+[" ))",""])