"""Complete printed leads and attach captions on otherwise floating contacts."""
from math import hypot
from collections import Counter, defaultdict
import cv2
import numpy as np


def printed_leads(front,bodies,discrete,p):
    """Require repeated outlines, a printed number, an ink path and a pin vote."""
    ch = front["scale"].char_h
    ink = front["strong_ink"]
    from topology_solver import _attach_point_to_wire
    for body in bodies:
        a,b,c,d = body["box"]
        if min(c-a,d-b)<3*ch:
            continue
        peers = [q for q in bodies for x,y,u,v in [q["box"]]
                 if abs(u-x-c+a)+abs(v-y-d+b)<.82*ch]
        if len(peers)<3:
            continue
        for edge,sign,side in [(a,-1,"left"),(c,1,"right")]:
            # Estimate lead length from both sides of equivalent outlines.
            lengths = [s["stem_len"] for q in peers for s in q["stems"]
                       if s["side"] in ("left","right") and .6*ch<s["stem_len"]<4.5*ch]
            if len(lengths)<5:
                continue
            length = round(float(np.median(lengths)))
            x = edge+sign*length
            if not 0<x<ink.shape[1]:
                continue
            l,r = sorted((x,edge))
            lines = ink[b:d,l:r].mean(axis=1)
            ys = np.flatnonzero(lines>.78)
            for rows in np.split(ys,np.flatnonzero(np.diff(ys)>1)+1):
                if not rows.size or len(rows)>.35*ch:
                    continue
                y = b+round(float(np.mean(rows)))
                if min(y-b,d-y)<.37*ch:
                    continue
                if any(hypot(x-xx,y-yy)<.85*ch for s in body["stems"] for xx,yy in [s["xy"]]):
                    continue
                h = round(.45*ch)
                if (p[5,max(0,y-h):y+h+1,max(0,x-h):x+h+1].max()<.23 and
                        p[1,y,l:r].mean()<.52):
                    continue
                boxes = [t["box"] for t in front["text_boxes"] for i,j,u,v in [t["box"]]
                         if l<(i+u)/2<r and .24*ch<y-(j+v)/2<1.22*ch
                         and .42*ch<v-j<1.54*ch and u-i<1.9*ch]
                if len(boxes)!=1:
                    boxes = [[l,max(0,y-round(1.42*ch)),r,y-round(.08*ch)]]
                body["stems"].append(dict(side=side,xy=[x,y],stem_len=length,pin_box=boxes[0],
                    rotated=False,wire_group=_attach_point_to_wire(x,y,front["wires"],.5*ch),pin_idx=-1))
    # Suppress partial duplicates containing only existing body contacts.
    def duplicate(q):
        for body in bodies:
            if len(body["stems"])<3:
                continue
            a,b,c,d = body["box"]
            x,y = q["center"]
            if not (a-ch<x<c+ch and b-ch<y<d+ch):
                continue
            if all(any(hypot(t["xy"][0]-s["xy"][0],t["xy"][1]-s["xy"][1])<.46*ch
                       for s in body["stems"]) for t in q["terminals"]):
                return True
        return False
    discrete[:] = [q for q in discrete if not duplicate(q)]


def direct_captions(front,bodies,image,reader,batch):
    """Read a small pointed enclosure's adjacent caption, excluding the frame."""
    from dual_discovery import crop_box, canonical_text, net_name_ok
    from semantic_contacts import predictions
    p = predictions(front)
    if p is None:
        return []
    ch = front["scale"].char_h
    ink = front["strong_ink"]
    jobs = []
    for q in bodies:
        for s in q["stems"]:
            if s.get("wire_group") is not None or s["side"] not in ("left","right"):
                continue
            x,y = map(round,s["xy"])
            sign = -1 if s["side"]=="left" else 1
            r = round(1.6*ch)
            a,b = max(0,x-r),max(0,y-r)
            patch = ink[b:y+r,a:x+r].astype(np.uint8)
            contours,_ = cv2.findContours(patch,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for ct in contours:
                l,t,w,h = cv2.boundingRect(ct)
                if not (.52*ch<w<1.32*ch and .57*ch<h<1.3*ch):
                    continue
                poly = cv2.approxPolyDP(ct,.115*ch,True).reshape(-1,2)
                if len(poly)!=5 or not cv2.isContourConvex(poly):
                    continue
                if not any(hypot(a+i-x,b+j-y)<.32*ch for i,j in poly.tolist()):
                    continue
                edge = a+l+(w if sign>0 else 0)+sign*round(.14*ch)
                row = round(.63*ch)
                if edge<0 or edge>=ink.shape[1]:
                    continue
                line = ink[max(0,y-row):y+row+1].any(axis=0)
                pos,gap = edge,0
                while 0<pos<len(line)-1 and abs(pos-edge)<10*ch:
                    gap = 0 if line[pos] else gap+1
                    if gap>.61*ch:
                        break
                    pos += sign
                stop = pos-sign*gap
                if abs(stop-edge)<ch:
                    continue
                lo,hi = sorted((edge,stop))
                top = max(0,y-row)
                if p[2,top:y+row,lo:hi].mean()<.36:
                    continue
                box = [lo,top,hi+1,y+row+1]
                jobs.append((s,box,crop_box(image,box,False,pad_ratio_x=.03,pad_ratio_y=.15)))
                break
    labels = []
    if jobs:
        res = reader.ocr_crops([im for s,b,im in jobs],batch_size=batch)
        for (s,box,_),r in zip(jobs,res,strict=True):
            name = canonical_text(r["text"])
            if r.get("valid_json") and net_name_ok(name):
                labels.append((s["xy"],name))
    return labels


def bind_floating(d,groups,scopes,ch):
    """Attach repeated labels directly at unconnected pins with visible captions."""
    from dual_discovery import SUPPLY_RE
    labels = d.get("direct_captions",[])
    seen = Counter(name for pt,name in labels)
    texts = [t for t in d["all_texts"] if t.get("valid_json") and SUPPLY_RE.fullmatch(t.get("text") or "")]
    counts = Counter(t["text"] for t in texts)
    bodies = {c["ref"]:c["box"] for c in d["components"] if c.get("box")}
    for i,t in enumerate(d["terminals"]):
        if t.get("group") is not None or t.get("no_net") or t["ref"] not in bodies or t["evidence"]!="body_edge":
            continue
        x,y = t["xy"]
        a,b,c,e = bodies[t["ref"]]
        options = [(name,"local") for (u,v),name in labels if seen[name]>=2 and hypot(u-x,v-y)<.36*ch]
        if not options:
            for tb in texts:
                name = tb["text"]
                if counts[name]<3 or tb.get("idx") in d["used_text_indices"]:
                    continue
                l,k,r,h = tb["box"]
                if not (r<x<a or l>x>c):
                    continue
                if min(abs(r-x),abs(l-x))<1.9*ch and abs((k+h)/2-y)<1.25*ch:
                    options.append((name,"power"))
        if len(set(options))==1:
            name,scope = options[0]
            t["group"] = g = -i-1
            groups[g].add(name)
            scopes.setdefault(name,scope)


def reunite(front,bodies):
    """Rejoin pieces of one outline only with a common, dense terminal lattice."""
    ch = front["scale"].char_h
    for rec in front.get("outline_proposals",front["bodies"]):
        a,b,c,d = rec["box"]
        if d-b<7*ch or d-b<2.5*(c-a) or c-a<1.5*ch:
            continue
        pieces = []
        for q in bodies:
            contacts = q["stems"]
            if len(contacts)<3:
                continue
            if all(b-.45*ch<y<d+.45*ch and (a-4*ch<x<a or c<x<c+4*ch)
                   for s in contacts for x,y in [s["xy"]]):
                pieces.append(q)
        if len(pieces)<2:
            continue
        stems = [s for q in pieces for s in q["stems"]]
        banks = [sorted([s["xy"] for s in stems if (s["xy"][0]<a)==left],key=lambda pt:pt[1])
                 for left in (True,False)]
        if min(map(len,banks))<4 or len(banks[0])!=len(banks[1]):
            continue
        left,right = map(np.asarray,banks)
        steps = np.diff(left[:,1])
        pitch = np.median(steps)
        if (pitch<.7*ch or max(abs(steps-pitch))>.25*pitch or
                max(abs(left[:,1]-right[:,1]))>.28*pitch or
                max(np.ptp(row[:,0]) for row in (left,right))>.35*ch or
                np.ptp(left[:,1])<.7*(d-b)):
            continue
        from layer_topology import _stem_pin_boxes
        for s in stems:
            x,y = s["xy"]
            side = "left" if x<a else "right"
            box,opts,rot = _stem_pin_boxes(front,rec["box"],side,x,y,front["scale"])
            s.update(side=side,stem_len=round(min(abs(x-a),abs(x-c))),pin_box=box,
                     pin_box_candidates=opts,rotated=rot)
        for q in pieces:
            bodies.remove(q)
        bodies.append(dict(box=rec["box"],center=[(a+c)/2,(b+d)/2],stems=stems))


def bank_direction(components,terminals):
    """Use a page-local direction prior only on repeated ambiguous pairs."""
    by_ref = defaultdict(list)
    for t in terminals:
        by_ref[t["ref"]].append(t)
    directions = []
    recovered = set()
    families = defaultdict(list)
    for c in components:
        ts = sorted(by_ref[c["ref"]],key=lambda t:t["xy"][1])
        if len(ts)<2:
            continue
        x,y = np.asarray([t["xy"] for t in ts]).T
        if np.ptp(x)>.1*np.ptp(y) or not np.ptp(y):
            continue
        if len(ts)>=3 and all(t["role"]=="printed_pin" and t["pin"].isdecimal() for t in ts):
            nums = [int(t["pin"]) for t in ts]
            delta = set(np.diff(nums))
            if delta in ({1},{-1}) and min(nums)==1:
                directions.append(nums[0]<nums[-1])
        if len(ts)>=3 and all(t.get("evidence")=="aligned_row" for t in ts):
            pins = [t["pin"] for t in ts]
            serial = [str(i) for i in range(1,len(ts)+1)]
            if pins==serial or pins==serial[::-1]:
                recovered.add(pins==serial)
        if len(ts)==2 and c["category"]=="discrete_2pin":
            keys = {t["pin"] for t in ts}
            if (all(t["role"]=="inferred_order" for t in ts) or
                (len(keys & {"1","2"})==1 and any(k.isalpha() for k in keys))):
                families["".join(s for s in c["ref"] if s.isalpha()),round(np.ptp(y)/max(1,c["box"][3]-c["box"][1]),1)].append(ts)
    if len(recovered)==1 and directions.count(next(iter(recovered)))>=2:
        directions.extend(recovered)
    if len(directions)<3 or sum(directions)>.25*len(directions):
        return
    for pairs in families.values():
        if len(pairs)<3:
            continue
        for ts in pairs:
            for i,t in enumerate(reversed(ts),1):
                t.update(pin=str(i),role="inferred_order")


def supported_pair(part, ink, scale):
    """Two physical leads need two compatible isolated glyphs for a printed pair.

    Work on the surrounding ink, since cropping through a wire creates a
    convincing standalone dash. A glyph clipped by the wider ROI is not
    evidence of a label at the lead.
    """
    terms = part["terminals"]
    if len(terms)!=2 or any(t.get("evidence")=="direct_port" for t in terms):
        return True
    ch = scale.char_h
    (x,y),(u,v) = [t["xy"] for t in terms]
    vertical = abs(v-y)>abs(u-x)
    candidates = []
    for t in terms:
        px,py = t["xy"]
        boxes = [t.get("pin_box"),t.get("pin_box_alt")]
        boxes.extend(t.get("pin_box_candidates",()))
        boxes.extend(t.get("pin_box_alt_candidates",()))
        boxes = [box for box in boxes if box]
        if not boxes:
            return False
        pad = round(.45*ch)
        l = max(0,int(min(box[0] for box in boxes))-pad)
        top = max(0,int(min(box[1] for box in boxes))-pad)
        r = int(max(box[2] for box in boxes))+pad
        b = int(max(box[3] for box in boxes))+pad
        patch = ink[top:b,l:r].astype(np.uint8)
        if not patch.size:
            return False
        options = []
        for a,k,w,h,area in cv2.connectedComponentsWithStats(patch)[2][1:].tolist():
            if not a or not k or a+w>=patch.shape[1] or k+h>=patch.shape[0]:
                continue
            if not (.42*ch<max(w,h)<1.47*ch and .09*ch<min(w,h)<1.1*ch
                    and .035*ch**2<area<.75*ch**2):
                continue
            cx,cy = l+a+w/2,top+k+h/2
            if not any(i<=cx<=m and j<=cy<=n for i,j,m,n in boxes):
                continue
            offset = cx-px if vertical else cy-py
            if .25*ch<abs(offset)<1.6*ch:
                options.append((offset,max(w,h)))
        if not options:
            return False
        candidates.append(options)
    return any(abs(a-b)<.56*ch and min(h,k)>.62*max(h,k)
               for a,h in candidates[0] for b,k in candidates[1])


