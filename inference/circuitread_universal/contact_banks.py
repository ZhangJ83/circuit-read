"""Recover regular pin banks and direct in-line parts from aligned lead strokes."""
from collections import defaultdict
from math import hypot
import numpy as np


def recover_banks(front, bodies, discrete, p):
    framed_outline_banks(front,bodies,discrete)
    if p is None or front.get("terminal_rows") or front.get("direct_ports"):
        return
    from topology_solver import _attach_point_to_wire
    from semantic_contacts import peaks
    ch = front["scale"].char_h
    ink = front["strong_ink"]
    height,width = ink.shape
    points = peaks(p[5],.55,ch)
    if len(points)<6:
        return
    wires = front["wires"]
    def attach(x,y):
        return _attach_point_to_wire(x,y,wires,.52*ch)
    proposals = []
    outlines=list(front.get("outline_proposals",front["bodies"]))
    from outline_recovery import rectangles
    extra = [box for box in rectangles(ink.astype(np.uint8),ch)
             if box[3]-box[1]>7*ch and box[2]-box[0]>4*ch]
    for box in extra:
        a,b,c,d=box
        if any(max(abs(i-j) for i,j in zip(box,q["box"]))<.48*ch for q in outlines):
            continue
        similar = sum(abs(c-a-r+l)+abs(d-b-v+t)<.5*ch for l,t,r,v in extra)
        if similar>=3:
            outlines.append(dict(box=list(box),repeated=True))
    for rec in outlines:
        a,b,c,d = rec["box"]
        if min(c-a,d-b)<3*ch or d-b<4*ch:
            continue
        cx,cy = (a+c)/2,(b+d)/2
        owner = [q for q in bodies if a<=q["center"][0]<=c and b<=q["center"][1]<=d]
        if owner and any(len(q["stems"])>=5 for q in owner):
            continue
        rows = []
        for edge,sign in ((a,-1),(c,1)):
            lo,hi = sorted([edge+sign*round(.34*ch),edge+sign*round(1.35*ch)])
            if lo<0 or hi>=width:
                rows.append([])
                continue
            active = np.flatnonzero(ink[b:d,lo:hi].mean(1)>.86)
            ys = [b+round(np.mean(r)) for r in np.split(active,np.flatnonzero(np.diff(active)>1)+1)
                  if len(r) and len(r)<.4*ch and r[0]>.38*ch and r[-1]<d-b-.38*ch]
            rows.append(ys)
        if max(map(len,rows))<3:
            continue
        def stem(x,y,side):
            edge = a if side==0 else c
            l,r = sorted((x,edge))
            pad = max(1,round(.1*ch))
            return dict(side=("left","right")[side],xy=[x,y],stem_len=r-l,
                        pin_box=[l+pad,max(0,y-round(1.4*ch)),r-pad,y-pad],
                        pin_box_candidates=[],rotated=False,wire_group=attach(x,y),pin_idx=-1)
        def supported(ys):
            steps=np.diff(ys)
            return (len(ys)>=3 and min(steps)>.8*ch and
                    max(abs(steps-np.median(steps)))<.18*np.median(steps))
        if not min(map(len,rows)):
            side = int(bool(rows[1]))
            ys = rows[side]
            if len(ys)<5 or min(np.diff(ys))<.65*ch or ys[-1]-ys[0]<.48*(d-b):
                continue
            edge,sign = (c,1) if side else (a,-1)
            votes = [(int(x),int(y)) for x,y in points if 1.15*ch<(x-edge)*sign<5*ch
                     and b<y<d and sign*p[6,y,x]<-.5*ch and min(abs(y-j) for j in ys)<.27*ch]
            if len(votes)<.8*len(ys):
                continue
            x = round(np.median([v[0] for v in votes]))
            if sum(any(abs(u-x)<.25*ch and abs(v-y)<.25*ch for u,v in votes) for y in ys)<.8*len(ys):
                continue
            l,r=sorted((x,edge))
            if any(p[1,y-1:y+2,l:r].max(0).mean()<.4 for y in ys):
                continue
            if any(l<q["center"][0]<r and b<q["center"][1]<d for q in discrete):
                continue
            # Existing boxes may be displaced along the header. Resolve
            # ownership by tip overlap before introducing a second body.
            matches=[]
            for body in bodies:
                occupied={y for y in ys if any(hypot(u-x,v-y)<.3*ch
                          for u,v in (t["xy"] for t in body["stems"]))}
                if occupied:
                    matches.append((body,occupied))
            if len(matches)==1:
                body,occupied=matches[0]
                if len(occupied)>=3 and len(occupied)==len(body["stems"]) and all(
                        other is body for other in owner):
                    body["stems"].extend(stem(x,y,side) for y in ys if y not in occupied
                                         and any(hypot(u-x,v-y)<.3*ch for u,v in votes))
            elif not matches and not owner and supported(ys):
                bodies.append(dict(box=rec["box"],center=[cx,cy],stems=[stem(x,y,side) for y in ys]))
            continue
        if rec.get("repeated"):
            continue
        if len(rows[0])!=len(rows[1]) or not supported(rows[0]) or max(abs(x-y) for x,y in zip(*rows))>.2*ch:
            continue
        # A bus on one side establishes the nominal lead length. The
        # opposite side may touch a row of independent two-pin symbols.
        for side in (0,1):
            edge,sign = (a,-1) if not side else (c,1)
            far = c if not side else a
            ys = rows[side]
            spans = [(int((far-x)*sign),int(y)) for x,y in points if
                     5*ch<(far-x)*sign<12*ch and sign*p[6,y,x]>.8*ch and
                     b<y<d and min(abs(y-j) for j in ys)<.3*ch]
            if len(spans)<len(ys)-1:
                continue
            span=round(np.median([s for s,y in spans]))
            if sum(any(abs(s-span)<.25*ch and abs(v-y)<.3*ch for s,v in spans) for y in ys)<.66*len(ys):
                continue
            lengths=[]
            for y in ys:
                for delta in range(round(1.35*ch),round(4.5*ch)):
                    x = edge+sign*delta
                    if 0<=x<width and attach(x,y) is not None:
                        lengths.append(delta)
                        break
            if len(lengths)<2:
                continue
            length=round(np.median(lengths)+.5*ch)
            if not 1.8*ch<span-length<8*ch:
                continue
            x=edge+sign*length
            u=far-sign*length
            v=far-sign*span
            if len({attach(x,y) for y in ys})!=1 or attach(x,ys[0]) is None:
                continue
            parts=[]
            leads=[]
            for y in ys:
                l,r=sorted((u,v))
                if p[1,y-round(.3*ch):y+round(.3*ch),l:r].max(0).mean()<.42:
                    break
                leads.extend((stem(x,y,side),stem(u,y,1-side)))
                ts=[dict(xy=[z,y],pin=key,role="physical_end",group=attach(z,y),
                         evidence="instance_contact",pin_box=None,pin_rotated=False)
                    for z,key in ((l,"left"),(r,"right"))]
                parts.append(dict(box=[l,y-round(.7*ch),r,y+round(.7*ch)],center=[(l+r)/2,y],
                                  category="discrete_2pin",dnp=False,terminals=ts))
            if len(parts)==len(ys):
                proposals.append((rec["box"],[cx,cy],leads,parts))
    if len(proposals)<2:
        return
    for box,center,leads,parts in proposals:
        a,b,c,d=box
        l,r=min(t["xy"][0] for t in leads),max(t["xy"][0] for t in leads)
        discrete[:] = [q for q in discrete if not (l<=q["center"][0]<=r and b<=q["center"][1]<=d)]
        bodies[:] = [q for q in bodies if not (a<=q["center"][0]<=c and b<=q["center"][1]<=d)]
        bodies.append(dict(box=box,center=center,stems=leads))
        discrete.extend(parts)



def confirm_clipped_captions(gray, texts, ch):
    """Require a visual match to repeated, fully visible captions on the same sheet."""
    import cv2
    import re
    samples = defaultdict(list)
    for t in texts:
        x,y,u,v=t["box"]
        s=t.get("text") or ""
        if (t.get("valid_json") and u-x>1.5*(v-y) and .65*ch<v-y<2*ch
                and re.fullmatch(r"[+−-]?\d+[.,]\d+[a-zA-Z]+",s)):
            samples[s].append(gray[y:v,x:u])
    samples={s:imgs for s,imgs in samples.items() if len(imgs)>=3}
    if not samples:
        return
    for t in texts:
        x,y,u,v=t["box"]
        s=t.get("text") or ""
        if v-y<2.3*ch or v-y<1.5*(u-x) or not re.fullmatch(r"[+−-]?\d+[a-zA-Z]+",s):
            continue
        pad=round(1.6*ch)
        search=gray[max(0,y-pad):v+pad,max(0,x-pad):u+pad]
        matches=[]
        for caption,examples in samples.items():
            if re.sub(r"[.,]\d+","",caption)!=s:
                continue
            scores=[cv2.minMaxLoc(cv2.matchTemplate(search,tile,cv2.TM_CCOEFF_NORMED))[1]
                    for tile in examples if min(tile.shape)>0 and np.std(tile)>5
                    and all(m>=n for m,n in zip(search.shape,tile.shape))]
            if sum(q>.85 for q in scores)>=2:
                matches.append(caption)
        if len(matches)==1:
            t.update(text=matches[0],valid_json=True)


def framed_outline_banks(front,bodies,discrete):
    """Terminal rows can face inward when labels touch the outline itself."""
    if not front.get("direct_ports"):
        return
    ink = front["strong_ink"]
    ch = front["scale"].char_h
    frames = front["framed_labels"]
    for rec in front["bodies"]:
        a,b,c,d = rec["box"]
        if min(c-a,d-b)<6*ch:
            continue
        if any(a<=q["center"][0]<=c and b<=q["center"][1]<=d for q in bodies):
            continue
        near = [(x,y,t["group"]) for t in frames for x,y in [t["xy"]]
                if (min(abs(x-a),abs(x-c))<.3*ch and b<=y<=d)
                or (min(abs(y-b),abs(y-d))<.3*ch and a<=x<=c)]
        if len(near)<6:
            continue
        stems=[]
        for m,x,k,lo,hi,side,rot in ((ink,a,1,b,d,"left",False),(ink,c,-1,b,d,"right",False),
                                     (ink.T,b,1,a,c,"top",True),(ink.T,d,-1,a,c,"bottom",True)):
            sample = m[lo:hi,x+k*np.arange(round(.32*ch),round(1.47*ch))]
            idx = np.flatnonzero(sample.mean(1)>.9)
            coords = [lo+round(float(r.mean())) for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1)
                      if len(r) and len(r)<.38*ch and .55*ch<r[0]<hi-lo-.55*ch]
            if len(coords)<4 or np.ptp(np.diff(coords))>.26*ch or min(np.diff(coords))<.9*ch:
                continue
            for y in coords:
                tip = [y,x] if rot else [x,y]
                group = next((g for u,v,g in near if hypot(u-tip[0],v-tip[1])<.36*ch),None)
                l,r = sorted((x+k*round(.12*ch),x+k*round(1.77*ch)))
                top,bot = y-round(1.38*ch),y-round(.1*ch)
                box = [top,l,bot,r] if rot else [l,top,r,bot]
                stems.append(dict(side=side,xy=tip,stem_len=round(1.72*ch),pin_box=box,
                                  pin_box_candidates=[],rotated=rot,wire_group=group,pin_idx=-1))
        if len(stems)>=8 and sum(t["wire_group"] is not None for t in stems)>=.55*len(stems):
            bodies.append(dict(box=rec["box"],center=[(a+c)/2,(b+d)/2],stems=stems))


def bank_layout(image):
    """Screen full sheets for repeated outlines or inward-facing terminal arrays."""
    from monochrome_front import to_monochrome, estimate_scale, build_ink_masks
    from outline_recovery import rectangles
    gray, inverted = to_monochrome(image)
    scale = estimate_scale(gray,inverted)
    ch = scale.char_h
    ink = build_ink_masks(gray,scale)[1]
    rows=[]
    for a,b,c,d in rectangles(ink.astype(np.uint8),ch):
        if min(d-b,c-a)<4*ch or d-b<7*ch or max(c-a,d-b)>55*ch:
            continue
        counts=[]
        for x,sign in ((a,-1),(c,1),(a,1),(c,-1)):
            cols = x+sign*np.arange(round(.32*ch),round(1.45*ch))
            if min(cols)<0 or max(cols)>=ink.shape[1]:
                counts.append(0)
                continue
            idx = np.flatnonzero(ink[b:d,cols].mean(1)>.88)
            ys = [round(float(r.mean())) for r in np.split(idx,np.where(np.diff(idx)>1)[0]+1)
                  if len(r) and len(r)<.38*ch and .42*ch<r[0]<d-b-.42*ch]
            counts.append(len(ys) if ys and ys[-1]-ys[0]>.45*(d-b) else 0)
        if min(counts[2:])>=6 and sum(counts[:2])<min(counts[2:]):
            return True
        if max(counts[:2])>=5 and min(counts[:2])==0:
            rows.append((c-a,d-b,max(counts[:2])))
    return any(sum(abs(x-u)+abs(y-v)<.55*ch and abs(n-k)<=1 for u,v,k in rows)>=3
               for x,y,n in rows)


def rail_candidates(names):
    import re
    return {n:re.sub(r"[.,]\d+","",n) for n in names
            if re.fullmatch(r"[+−-]?\d+[.,]\d+[a-zA-Z]+",n)
            and re.sub(r"[.,]\d+","",n) in names}


def confirm_rail_nodes(graph,front,discovered):
    """Unify only a singleton with a visually verified caption at its contact."""
    nets={n["name"]:n for n in graph["nets"]}
    options=rail_candidates(nets)
    if not options:
        return graph
    ch=front["scale"].char_h
    texts=[dict(t) for t in discovered["all_texts"]]
    confirm_clipped_captions(front["gray"],texts,ch)
    for caption,short in options.items():
        if short not in nets or len(nets[short]["endpoints"])!=1:
            continue
        readings=[(t,q) for t,q in zip(discovered["all_texts"],texts) if t.get("text")==short]
        if len(readings)!=1 or readings[0][1].get("text")!=caption:
            continue
        tip=nets[short]["endpoints"][0]
        x,y=tip["xy"]
        a,b,c,d=readings[0][0]["box"]
        if hypot(max(a-x,x-c,0),max(b-y,y-d,0))>1.5*ch:
            continue
        if any(z["ref"]==tip["ref"] for z in nets[caption]["endpoints"]):
            continue
        for term in graph["terminals"]:
            if term["net"]==short:
                term["net"]=caption
        nets[caption]["endpoints"].append(tip)
        graph["nets"].remove(nets.pop(short))
        graph["review_flags"].append(dict(code="confirmed_caption",target=caption,
                                          detail="Repeated printed glyphs confirmed a clipped rail caption"))
    return graph


def parallel_pairs(graph):
    """Two contacts on the same side have an offset from the body center."""
    grouped=defaultdict(list)
    for t in graph["terminals"]:
        grouped[t["ref"]].append(t)
    for c in graph["components"]:
        pair=grouped[c["ref"]]
        if len(pair)!=2 or c["category"]!="discrete_2pin" or any(t["role"]!="inferred_order" for t in pair):
            continue
        p,q=sorted(pair,key=lambda t:t["xy"][1])
        x,y=p["xy"]
        u,v=q["xy"]
        cx,cy=c["center"]
        pitch=v-y
        if pitch>0 and abs(x-u)<.12*pitch and y<cy<v and .75*pitch<abs(cx-x)<2.5*pitch:
            yield p,q,cx


def printed_pair_order(graph,texts):
    """Read each lead independently when both glyphs lie above parallel stubs."""
    for p,q,cx in parallel_pairs(graph):
        pitch=q["xy"][1]-p["xy"][1]
        labels=[]
        for t in (p,q):
            x,y=t["xy"]
            candidates=[]
            for token in texts:
                if token.get("text") not in (p["pin"],q["pin"]) or not token.get("valid_json"):
                    continue
                a,b,c,d=token["box"]
                if min(x,cx)<(a+c)/2<max(x,cx) and .13*pitch<y-(b+d)/2<.77*pitch and d-b<.94*pitch:
                    candidates.append(token["text"])
            if len(candidates)==1:
                labels.extend(candidates)
        if len(labels)!=2 or len(set(labels))!=2:
            continue
        for t,label in zip((p,q),labels):
            for n in graph["nets"]:
                if n["name"]==t["net"]:
                    for contact in n["endpoints"]:
                        if contact["ref"]==t["ref"] and contact["xy"]==t["xy"]:
                            contact["pin"]=label
            t.update(pin=label,role="printed_pin")
