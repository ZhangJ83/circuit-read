"""Reconcile semantic maps with physical strokes and terminal geometry."""
from math import hypot
import cv2
import numpy as np
from scipy.spatial import cKDTree
from instance_solver import predictions


def reconcile(chroma, p):
    if p is None:
        return
    wire, symbol = chroma["wire_mask"], chroma["symbol_mask"]
    if not wire.any() or not symbol.any():
        return
    # Require reciprocal disagreement. A weak wire score alone can be a scan.
    if (p[0, wire].mean() < .3 and p[1, wire].mean() > .3
            and p[0, symbol].mean() > .5 and p[1, symbol].mean() < .3):
        chroma.update(wire_mask=symbol, symbol_mask=wire)


def text_regions(front, p, ch):
    if p is None:
        return []
    boxes = front["text_boxes"] + front["framed_labels"]
    taken = np.zeros(p.shape[1:], np.uint8)
    for b in boxes:
        x,y,u,v = map(int,b["box"])
        taken[max(0,y):v,max(0,x):u] = 1
    _, _, stats, _ = cv2.connectedComponentsWithStats((p[2] > .62).astype(np.uint8))
    out = []
    a,b,c,d = front["inner_bounds"]
    for x,y,width,height,area in stats[1:].tolist():
        u,v = x+width,y+height
        if x<a or y<b or u>c or v>d:
            continue
        if not (.52*ch <= min(width,height) <= 1.85*ch and
                1.05*ch <= max(width,height) <= 18*ch and area > .63*width*height):
            continue
        if taken[y:v,x:u].mean() > .2 or p[2,y:v,x:u].mean() < .79:
            continue
        ink = front["strong_ink"][y:v,x:u]
        if not .045 < ink.mean() < .62 or p[1,y:v,x:u][ink].mean() > .56:
            continue
        out.append(dict(box=[x,y,u,v],rotated=height>width,overbar=False,
                        source="semantic",mean_gray=float(front["gray"][y:v,x:u].mean())))
    return out


def peaks(prob, cut, ch):
    _,_,stats,xy = cv2.connectedComponentsWithStats((prob>cut).astype(np.uint8))
    valid = (stats[:,4] >= max(2,.007*ch*ch)) & (stats[:,4] <= ch*ch)
    valid[0] = False
    return np.rint(xy[valid]).astype(int)


def recover(front, bodies, discrete):
    from topology_solver import _attach_point_to_wire
    from layer_topology import _stem_pin_boxes
    p = predictions(front)
    scale = front["scale"]
    ch = scale.char_h
    texts = text_regions(front,p,ch)
    if p is None or front.get("terminal_rows") or front.get("direct_ports"):
        return texts
    xy = peaks(p[5],.46,ch)
    count = sum(len(b["stems"]) for b in bodies)+sum(len(d["terminals"]) for d in discrete)
    if len(xy)<5 or count >= .84*len(xy):
        return texts
    wires = front["wires"]
    def group(x,y):
        return _attach_point_to_wire(x,y,wires,.58*ch)

    # A closed outline may have no wire contacts on its power pins.
    # Require inward offsets on ink outside the core and a second side.
    for rec in front.get("outline_proposals",front["bodies"]):
        core = rec["box"]
        a,b,c,d = core
        if min(c-a,d-b)<2*ch:
            continue
        if any(a-ch<x<c+ch and b-ch<y<d+ch for x,y in [q["center"] for q in bodies]):
            continue
        stems = []
        for x,y in xy.tolist():
            if b-.16*ch<=y<=d+.16*ch and (x<a or x>c):
                side, dist, axis, sign = ("left",a-x,0,1) if x<a else ("right",x-c,0,-1)
            elif a-.16*ch<=x<=c+.16*ch and (y<b or y>d):
                side, dist, axis, sign = ("top",b-y,1,1) if y<b else ("bottom",y-d,1,-1)
            else:
                continue
            if not .45*ch<dist<5*ch or p[6+axis,y,x]*sign<.55*ch:
                continue
            xx,yy = (x+sign*dist,y) if axis==0 else (x,y+sign*dist)
            sl = np.s_[max(0,min(y,yy)-1):max(y,yy)+2,max(0,min(x,xx)-1):max(x,xx)+2]
            if p[1][sl].max(axis=axis).mean()<.48:
                continue
            box,opts,rot = _stem_pin_boxes(front,core,side,x,y,scale)
            stems.append(dict(side=side,xy=[x,y],stem_len=dist,pin_box=box,
                              pin_box_candidates=opts,rotated=rot,wire_group=group(x,y),pin_idx=-1))
        if len(stems)>=3 and len({s["side"] for s in stems})>=2:
            bodies.append(dict(box=core,center=[(a+c)/2,(b+d)/2],stems=stems))

    if count >= .48*len(xy):
        return texts
    # The corner of two abutting leads can carry two independent votes.
    # Locate it on actual orthogonal runs even if the pin peak is displaced.
    ink = (front["strong_ink"] & (p[1]>.27)).astype(np.uint8)
    span = max(1,round(.85*ch))
    kernel = np.ones((1,span),np.uint8)
    hor = cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel)
    vert = cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel.T)
    _,_,_,corners = cv2.connectedComponentsWithStats(hor & vert)
    corners = np.rint(corners[1:]).astype(int)
    junc = peaks(p[3],.5,ch)
    points = np.vstack((junc,corners,xy))
    if len(points)>4096:
        return texts
    fixed = len(junc)+len(corners)
    a,b,c,d = front["inner_bounds"]
    tree = cKDTree(points)
    options = []
    for i,k in sorted(tree.query_pairs(12*ch)):
        x,y = points[i].tolist()
        u,v = points[k].tolist()
        if not (a<x<c and a<u<c and b<y<d and b<v<d):
            continue
        axis = int(abs(v-y)>abs(u-x))
        length, jitter = sorted((abs(v-y),abs(u-x)), reverse=True)
        if length<2.2*ch or jitter>.29*ch:
            continue
        if (v<y if axis else u<x):
            x,y,u,v = u,v,x,y
        mid = ((x+u)/2,(y+v)/2)
        if any(r["box"][0]<=mid[0]<=r["box"][2] and r["box"][1]<=mid[1]<=r["box"][3] for r in bodies):
            continue
        if any(hypot(mid[0]-r["center"][0],mid[1]-r["center"][1])<ch for r in discrete):
            continue
        r = max(1,round(.19*ch))
        sl = (np.s_[y:v+1,max(0,min(x,u)-r):max(x,u)+r+1] if axis else
              np.s_[max(0,min(y,v)-r):max(y,v)+r+1,x:u+1])
        line = p[1][sl].max(axis=axis)
        if line.mean()<.5 or p[0][sl].max(axis=axis).mean()>.28:
            continue
        lead = max(1,round(min(.85*ch,.28*length)))
        runs = ink[sl].max(axis=axis)
        if min(runs[:lead].mean(),runs[-lead:].mean())<.44:
            continue
        tip = p[5][sl].max(axis=axis)
        votes = p[8+axis][sl].mean(axis=axis)
        inward = (p[6+axis,y,x]-p[6+axis,v,u])/length
        body = (votes[:lead].mean()-votes[-lead:].mean())/length
        support = tip[:lead].max()+tip[-lead:].max()
        anchored = int(i<len(junc))+int(k<len(junc))
        extent = min(round(2.2*ch),len(tip)//2)
        if anchored:
            support = max(support,.72*(tip[:extent].max()+tip[-extent:].max()))
        if support<.42 or max(inward,body)<.23:
            continue
        score = line.mean()+.32*support+.24*min(1,body)+.28*min(1,inward)
        score += .68*anchored+.025*length/ch
        score += .57*((i<fixed)+(k<fixed))-.3*jitter/ch
        options.append((float(score),axis,x,y,u,v))
    accepted = []
    for score,axis,x,y,u,v in sorted(options,reverse=True):
        def collides(t,e,f,g,h):
            if t!=axis:
                return False
            if t:
                x0,x1,y0,y1,delta = y,v,f,h,abs(e+g-x-u)
            else:
                x0,x1,y0,y1,delta = x,u,e,g,abs(f+h-y-v)
            overlap = min(x1,y1)-max(x0,y0)
            return delta<ch and overlap>.4*min(x1-x0,y1-y0)
        if any(collides(*other) for other in accepted):
            continue
        if any(t==axis and (min(hypot(x-e,y-f),hypot(u-g,v-h))<1.25*ch or
               hypot((x+u-e-g)/2,(y+v-f-h)/2)<1.45*ch) for t,e,f,g,h in accepted):
            continue
        first,last = group(x,y),group(u,v)
        if first is not None and first==last:
            continue
        accepted.append((axis,x,y,u,v))
    if len(accepted)<3:
        return texts
    # A collection of isolated bends is not a component bank. Require
    # actual wire attachments or independently observed shared leads.
    pts = [(a,b) for _,x,y,u,v in accepted for a,b in ((x,y),(u,v))]
    neighbors = cKDTree(pts).query_ball_point(pts,.55*ch)
    supported = sum(len(near)>1 or group(x,y) is not None
                    for (x,y),near in zip(pts,neighbors))
    if supported < .55*len(pts):
        return texts
    def extend(axis,x,y,sign):
        # Pin peaks can sit on the inner end of a lead. Follow only
        # uninterrupted axis-aligned ink to an observed orthogonal pin.
        if group(x,y) is not None:
            return x,y
        hits = []
        for other,a,b,c,d in accepted:
            if axis==other:
                continue
            for e,f in ((a,b),(c,d)):
                dx,dy = (f-y,e-x) if axis else (e-x,f-y)
                if not .38*ch<sign*dx<2.55*ch or abs(dy)>.31*ch:
                    continue
                pad = max(1,round(scale.stroke_w))
                l,t = max(0,min(x,e)-pad),max(0,min(y,f)-pad)
                patch = front["strong_ink"][t:max(y,f)+pad+1,l:max(x,e)+pad+1]
                if patch.size and patch.max(axis=axis).mean()>.91:
                    hits.append((e,f))
        return hits[0] if len(hits)==1 else (x,y)
    for axis,x,y,u,v in accepted:
        x,y = extend(axis,x,y,-1)
        u,v = extend(axis,u,v,1)
        r = round(ch*.85)
        box = [x-r,y,u+r,v] if axis else [x,y-r,u,v+r]
        terms = [dict(xy=[e,f],pin=side,role="physical_end",group=group(e,f),
                      evidence="instance_contact",pin_box=None,pin_rotated=bool(axis))
                 for (e,f),side in zip(((x,y),(u,v)),("top","bottom") if axis else ("left","right"))]
        discrete.append(dict(box=box,center=[(x+u)/2,(y+v)/2],category="discrete_2pin",
                             dnp=False,terminals=terms))
    return texts


def improves(base, alt, p, ch):
    """Reward distinct supported tips. Penalize duplicate and unsupported contacts."""
    def score(records):
        tips = [s["xy"] for r in records[0] for s in r["stems"]]
        tips += [s["xy"] for r in records[1] for s in r["terminals"]]
        r = max(1,round(.45*ch))
        seen = set()
        for x,y in tips:
            a,b = max(0,round(x)-r), max(0,round(y)-r)
            field = p[5,b:round(y)+r+1,a:round(x)+r+1]
            if field.size and field.max()>.43:
                dy,dx = np.unravel_index(field.argmax(),field.shape)
                seen.add((a+dx,b+dy))
        return len(seen)-.55*(len(tips)-len(seen))
    old,new = score(base),score(alt)
    return old<=0 or new>old+max(1,.06*old)


def anchors(texts, wires, scale, bodies):
    """Rank unambiguous free captions from the open end of their wire."""
    from collections import Counter
    from dual_discovery import SUPPLY_RE, net_name_ok, REF_RE
    ch = scale.char_h
    tol = max(.37*ch,2*scale.stroke_w)
    counts = Counter(t["text"] for t in texts if t.get("valid_json"))
    offsets = Counter()
    for t in texts:
        name = t.get("text")
        if counts[name]<3 or not name or not SUPPLY_RE.fullmatch(name):
            continue
        x,y,u,v = t["box"]
        for tip in wires["hanging_tips"]:
            px,py = tip["x"],tip["y"]
            dx,dy = tip["dir"]
            if not dx and dy and 0<((y+v)/2-py)*dy<4*ch and abs((x+u)/2-px)<4*ch:
                offsets[name,round(((x+u)/2-px)/ch),round(((y+v)/2-py)/ch)] += 1
    for idx,t in enumerate(texts):
        name = t.get("text")
        if not name or not t.get("valid_json") or len(name)>32 or len(name)<2:
            continue
        repeated = counts[name]>=2
        if REF_RE.fullmatch(name) and not repeated:
            continue
        if not net_name_ok(name) and not (repeated and REF_RE.fullmatch(name)):
            continue
        x,y,u,v = t["box"]
        cx,cy = (x+u)/2,(y+v)/2
        if any(a<=cx<=c and b<=cy<=d for a,b,c,d in bodies):
            continue
        supply = SUPPLY_RE.fullmatch(name)
        vertical = (v-y>u-x) if max(v-y,u-x)>1.45*min(v-y,u-x) else t.get("rotated")
        best = {}
        for tip in wires["hanging_tips"]:
            px,py = tip["x"],tip["y"]
            dx,dy = tip["dir"]
            if dx and dy and "seg" in tip:
                i,j,k,l = wires["segments"][tip["seg"]]
                if abs(i-k)>abs(j-l):
                    dy = 0
                elif abs(i-k)<abs(j-l):
                    dx = 0
            # At a right-angle end the caption baseline can be
            # perpendicular to the final short stub.
            corner = repeated and not vertical and bool(dy) and min(abs(px-x),abs(px-u))<.37*ch and abs(py-v)<.36*ch
            if (cx-px)*dx+(cy-py)*dy<0 and not corner:
                continue
            dist = hypot(max(0,x-px,px-u),max(0,y-py,py-v))
            if dist>3.9*ch:
                continue
            long = bool(dy) == bool(vertical)
            edge = min(abs(x-px),abs(u-px)) if dx else min(abs(y-py),abs(v-py))
            across = abs(py-cy) if dx else abs(px-cx)
            aligned = long and edge<.7*ch and across<1.3*ch and dist<.82*ch
            aligned = aligned or corner
            centered = across<.77*ch and dist<3.45*ch
            consistent = offsets[name,round((cx-px)/ch),round((cy-py)/ch)]>=3
            beside = (dy and not vertical and (min(abs(x-px),abs(u-px))<.5*ch or consistent)
                      and (.55 if consistent else 1.25)*ch<abs(cy-py)<3.8*ch)
            power = bool(supply and repeated and (centered or beside))
            if not aligned and not power:
                continue
            score = dist+.28*across+.24*edge
            # Parallel captions are normally printed just above a baseline.
            # A neighbor's wire at the top of the box is a weaker match.
            if aligned and dx and cy>py+.2*ch:
                score += .62*ch
            g = tip["group"]
            if g not in best or best[g][0]>score:
                best[g] = (score, power and not aligned)
        ranked = sorted((s,g,power) for g,(s,power) in best.items())
        if ranked and (len(ranked)==1 or ranked[1][0]-ranked[0][0]>tol):
            cost,g,power = ranked[0]
            yield idx,g,name,power,cost


def direct_frames(front, p):
    """Find pointed label enclosures on pages with little free wire ink."""
    if p is None or not front.get("chroma_multicolor"):
        return []
    mask = front["chroma"]["wire_mask"]
    if not mask.any() or p[0,mask].mean()>.12 or p[1,mask].mean()<.27:
        return []
    ch = front["scale"].char_h
    contours,_ = cv2.findContours(front["strong_ink"].astype(np.uint8),
                                   cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    frames = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if not 1.05*ch<min(w,h)<2.55*ch or max(w,h)<1.9*ch:
            continue
        poly = cv2.approxPolyDP(contour,.16*ch,True).reshape(-1,2)
        if len(poly)!=5 or not cv2.isContourConvex(poly):
            continue
        rot = h>w
        axis = int(rot)
        start,end = (y,y+h) if rot else (x,x+w)
        mid = x+w/2 if rot else y+h/2
        candidates = [(a,b) for a,b in poly.tolist() if abs((a if rot else b)-mid)<.28*ch]
        if len(candidates)!=1:
            continue
        pt = candidates[0]
        if min(pt[axis]-start,end-pt[axis])>.22*ch:
            continue
        box = [x,y,x+w,y+h]
        margin = max(1,round(.22*ch))
        crop = [x+margin,y+margin,x+w-margin,y+h-margin]
        crop[axis if pt[axis]<start+ch else axis+2] += round(.71*ch)*(1 if pt[axis]<start+ch else -1)
        if min(crop[2]-crop[0],crop[3]-crop[1])<.65*ch:
            continue
        if any(hypot(pt[0]-q["xy"][0],pt[1]-q["xy"][1])<.42*ch for q in frames):
            continue
        frames.append(dict(xy=pt,box=crop,frame=box,rotated=rot,group=len(frames)+1,direct=True))
    return frames if len(frames)>=8 else []


def framed_chains(front, frames, p):
    """A lead chain can terminate directly at two port vertices."""
    ch = front["scale"].char_h
    parts = []
    busy = set()
    pairs = []
    for a in frames:
        x,y = a["xy"]
        for b in frames:
            u,v = b["xy"]
            if abs(y-v)>.28*ch or not 3*ch<u-x<19*ch:
                continue
            if a["rotated"]!=b["rotated"]:
                continue
            row = round((y+v)/2)
            line = p[1,row-round(.32*ch):row+round(.32*ch)+1,x:u]
            if line.size and line.max(axis=0).mean()>.45:
                pairs.append((u-x,a["group"],b["group"]))
    for length,i,j in sorted(pairs):
        if i in busy or j in busy:
            continue
        a,b = frames[i-1],frames[j-1]
        x,y = a["xy"]
        u,v = b["xy"]
        y = round((y+v)/2)
        centers = []
        for t in front["text_boxes"]:
            l,t,r,z = t["box"]
            cx = (l+r)/2
            if x<cx<u and 1.8*ch<y-z<6.6*ch and r-l>1.15*ch:
                centers.append(cx)
        split = length>7*ch and any(c<x+.41*length for c in centers) and any(c>u-.41*length for c in centers)
        span = [x,round((x+u)/2),u] if split else [x,u]
        busy.update((i,j))
        for l,r in zip(span,span[1:]):
            terms = []
            for px,side,g in ((l,"left",i if l==x else None),(r,"right",j if r==u else None)):
                margin = round(min(1.7*ch,.38*(r-l)))
                a0,b0 = (px,px+margin) if px==l else (px-margin,px)
                terms.append(dict(xy=[px,y],pin=side,role="physical_end",group=g,
                    evidence="direct_port",pin_box=[a0,y-round(1.28*ch),b0,y],pin_rotated=False))
            parts.append(dict(box=[l,y-round(ch),r,y+round(ch)],center=[(l+r)/2,y],
                              category="discrete_2pin",dnp=False,terminals=terms))
    # Dense opposed port columns can be the pins of a single device.
    # Their small inter-row pitch and enclosing outline contradict the
    # independent chain interpretation.
    if len(parts)>=4:
        centers = [part["center"] for part in parts]
        tree = cKDTree(centers)
        close = sum(any(abs(x-centers[k][0])<ch and .5*ch<abs(y-centers[k][1])<2.6*ch
                        for k in tree.query_ball_point([x,y],3*ch)) for x,y in centers)
        if close>.4*len(parts):
            return
        covered = sum(any(l<=x<=r and t<=y<=b for q in front["bodies"]
                          for l,t,r,b in [q["box"]] if b-t>5*ch)
                      for x,y in centers)
        if covered>.35*len(parts):
            return
    if len(parts)<4 or len(busy)<.45*len(frames):
        return
    wires = dict(front["wires"])
    wires.update(segments=[],groups=[],junctions=[],crossings=[],hanging_tips=[],
                 wire_mask=np.zeros_like(front["strong_ink"]),path_tree=cKDTree([q["xy"] for q in frames]),
                 path_points=np.array([q["xy"] for q in frames]),path_groups=np.array([q["group"] for q in frames]))
    subset = dict(front,wires=wires,framed_labels=frames,direct_ports=True)
    return subset,([],parts,[],[])
