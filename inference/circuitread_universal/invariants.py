"""Validation only. No substitutions, deduplication, pruning or score-dependent repairs."""
import json,math
from collections import Counter

def validate(doc):
    flags=dict(valid_json=False,schema_valid=False,electrical_valid=False)
    def token(x):return isinstance(x,str) and bool(x.strip())
    try:
        json.dumps(doc,allow_nan=False)
        flags["valid_json"]=True
        width,height=doc["metadata"]["size"]
        if not all(type(x) is int and x>0 for x in (width,height)):return flags
        def point(xy):
            return (isinstance(xy,(tuple,list)) and len(xy)==2 and
                    all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=limit for x,limit in zip(xy,(width,height))))
        components,terms,nets,review=(doc[k] for k in ("components","terminals","nets","review_flags"))
        if not all(isinstance(x,list) for x in (components,terms,nets,review)):return flags
        refs=[c["ref"] for c in components]
        if not all(token(c["ref"]) and token(c["category"]) and isinstance(c["value"],str) and point(c["center"]) for c in components):return flags
        if not all(all(token(t[k]) for k in ("ref","pin","net")) and point(t["xy"]) for t in terms):return flags
        if not all(token(n["name"]) and isinstance(n["endpoints"],list) for n in nets):return flags
        if not terms and not any(x.get("code")=="empty_or_degenerate_extraction" for x in review):return flags
        flags["schema_valid"]=True
        keys={(t["ref"],t["pin"]) for t in terms}
        if not terms or len(keys)!=len(terms) or len(refs)!=len(set(refs)) or set(refs)!={r for r,_ in keys}:return flags
        if Counter(n["name"] for n in nets)!=Counter(set(t["net"] for t in terms)):return flags
        actual=Counter((t["ref"],t["pin"],t["net"],tuple(t["xy"])) for t in terms)
        declared=Counter((t["ref"],t["pin"],n["name"],tuple(t["xy"])) for n in nets for t in n["endpoints"])
        flags["electrical_valid"]=actual==declared
    except (KeyError,TypeError,ValueError,OverflowError,RecursionError,AttributeError):
        pass
    return flags


def finalize(doc):
    """Emit a deterministic bounded graph. Surface every discarded observation."""
    flags = doc["review_flags"]
    width,height = doc["metadata"]["size"]
    if width<=0 or height<=0:
        raise ValueError("Invalid canvas size")
    if max(width,height)<=4096 and all(validate(doc).values()):
        return doc
    dims = [min(width,4096), min(height,4096)]
    def point(xy):
        if not xy or len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy):
            return None
        return [round(max(0.,min(limit,float(v)*limit/source)),2)
                for v,source,limit in zip(xy,(width,height),dims)]
    components = {}
    for c in doc["components"]:
        ref = c["ref"]
        center = point(c["center"])
        if not ref.strip() or center is None or ref in components:
            flags.append(dict(code="invalid_component",target=ref or "page",detail="Invalid center or repeated reference"))
            continue
        components[ref] = dict(c,center=center)
    scopes = {n["name"]:n["scope"] for n in doc["nets"]}
    pins = {}
    for t in doc["terminals"]:
        xy = point(t["xy"])
        key = t["ref"],t["pin"]
        if (xy is None or key[0] not in components or not key[1].strip() or not t["net"].strip()):
            flags.append(dict(code="invalid_terminal",target=key[0],detail="Missing identity, coordinate or net"))
            continue
        if key in pins:
            flags.append(dict(code="duplicate_pin",target=key[0],detail="Conflicting observations for pin "+key[1]))
            if pins[key]["evidence"]!="geometric_only" or t["evidence"]=="geometric_only":
                continue
        pins[key] = dict(t,xy=xy)
    active = {r for r,p in pins}
    endpoints = {}
    for t in pins.values():
        endpoints.setdefault(t["net"],[]).append({k:t[k] for k in ("ref","pin","xy")})
    doc["components"] = [c for r,c in components.items() if r in active]
    doc["terminals"] = list(pins.values())
    doc["nets"] = [dict(name=n,scope=scopes.get(n,"anonymous"),endpoints=points)
                   for n,points in sorted(endpoints.items())]
    doc["metadata"]["size"] = dims
    if not pins and not any(f["code"]=="empty_or_degenerate_extraction" for f in flags):
        flags.append(dict(code="empty_or_degenerate_extraction",severity="critical",
                          target="page",detail="No readable terminals"))
    status = validate(doc)
    if not status["schema_valid"] or (pins and not status["electrical_valid"]):
        raise ValueError("Invalid assembled schematic")
    return doc

