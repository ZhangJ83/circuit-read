"""Use repeated caption layouts to distinguish component labels from adjacent text."""
from collections import Counter, defaultdict
from math import hypot
import re


def layout_pairs(parts, texts, pairs, ch, pattern):
    # Choose a caption centered above a complete two-sided contact bank.
    # Side captions in the lead rows can belong to adjacent discrete parts.
    labels = []
    for t in texts:
        if not t.get("valid_json") or not t.get("text"):
            continue
        a,b,c,d = t["box"]
        labels.append(((a+c)/2, (b+d)/2, t))
    anchors = {}
    rows = []
    for i,part in enumerate(parts):
        if part.get("row_caption"):
            anchors[i] = part["row_caption"]
            continue
        a,b,c,d = part["box"]
        cx = (a+c)/2
        stems = part.get("stems", ())
        sides = Counter(t["side"] for t in stems)
        if min(sides["left"], sides["right"]) >= 4 and d-b > 2*(c-a):
            heads = [(b-y,t) for x,y,t in labels if abs(x-cx)<.65*ch
                     and .25*ch<b-y<5*ch and pattern.fullmatch(t["text"])]
            if len(heads)==1:
                gap, head = heads[0]
                values = [t for x,y,t in labels if abs(x-cx)<2*ch and .25*ch<b-y<gap-.55*ch
                          and len(t["text"])>len(head["text"]) and not pattern.fullmatch(t["text"])]
                if len(values)==1:
                    anchors[i] = head,values[0]
        if part["category"]!="discrete_2pin" or len(part["terminals"])!=2:
            continue
        p,q = sorted(t["xy"] for t in part["terminals"])
        if abs(p[1]-q[1])>.25*ch or q[0]-p[0]<2*ch:
            continue
        # An array can have designator-shaped values. Resolve the order
        # from prefix consistency across separate columns of the same shape.
        halves = []
        for x,y in (p,q):
            opts = [t for u,v,t in labels if abs(x-u)<1.05*ch and .45*ch<y-v<1.48*ch
                    and pattern.fullmatch(t["text"])]
            if len(opts)!=1:
                break
            halves.append(opts[0])
        if len(halves)==2:
            rows.append((i,cx,halves))
    groups = defaultdict(list)
    for i,cx,halves in rows:
        groups[pattern.fullmatch(halves[0]["text"])[1]].append((i,cx,halves))
    for group in groups.values():
        if len(group)<5 or max(x for _,x,_ in group)-min(x for _,x,_ in group)<6*ch:
            continue
        right = {pattern.fullmatch(h[1]["text"])[1] for _,_,h in group}
        if len(right)<2:
            continue
        for i,_,h in group:
            anchors[i] = h
    used = set()
    names = Counter(head["text"] for head,val in anchors.values())
    for i,(head,val) in anchors.items():
        if names[head["text"]]!=1:
            continue
        current = pairs.get(i)
        if not (current and current[0]==head["text"] and val["text"] in current[1]):
            pairs[i] = (head["text"],val["text"])
        used.update((head["idx"],val["idx"]))
    return used

def paired_rows(parts, texts, ch):
    """Separate adjacent opposed lead pairs with two independent captions per row."""
    proposals = []
    for part in parts:
        stems = part.get("stems", ())
        if len(stems)!=4:
            continue
        a,b,c,d = part["box"]
        if not (1.5*ch<c-a<6*ch and 1.5*ch<d-b<5*ch):
            continue
        ordered = sorted(stems,key=lambda s:s["xy"][1])
        group = []
        for j in (0,2):
            left,right = sorted(ordered[j:j+2],key=lambda s:s["xy"][0])
            x,y = left["xy"]
            u,v = right["xy"]
            if abs(y-v)>.23*ch or not (x<a and u>c) or not b<y<d:
                break
            captions = [(t,(l+r)/2) for t in texts for l,k,r,h in [t["box"]]
                        if t.get("valid_json") and r-l>=h-k and t.get("text")
                        and -.05*ch<y-(k+h)/2<1.2*ch]
            refs = [t for t,mid in captions if abs(mid-x)<1.25*ch and re.fullmatch(r"[RCL]\d+",t["text"])]
            vals = [t for t,mid in captions if c-.25*ch<mid<u+2.2*ch and
                    re.match(r"\d+[a-zA-Z]",t["text"].strip("~{}"))]
            if len(refs)!=1 or not vals:
                break
            val = max(vals,key=lambda t:len(t["text"]))
            half = .42*(d-b)/2
            terms = [dict(xy=s["xy"],group=s["wire_group"],pin=str(k),
                          evidence="split_pair",role="inferred_order")
                     for k,s in enumerate([left,right],1)]
            group.append(dict(kind_path="discrete",box=[a,round(y-half),c,round(y+half)],
                              center=[(x+u)/2,y],terminals=terms,category="discrete_2pin",
                              dnp=False,row_caption=(refs[0],val)))
        if len(group)==2:
            first,second = (q["row_caption"] for q in group)
            if (first[0]["text"]!=second[0]["text"] and first[0]["text"][0]==second[0]["text"][0]
                    and first[1]["text"].strip("~{}").split()[:1]==second[1]["text"].strip("~{}").split()[:1]):
                proposals.append((part,group))
    if len(proposals)<2:
        return
    for old,group in proposals:
        parts.remove(old)
        parts.extend(group)
        # A second detection covering only the two aligned caption glyphs
        # has no separate contacts or body.
        labels = [q["row_caption"][0]["box"] for q in group]
        for part in list(parts):
            ts = part.get("terminals",[])
            if len(ts)!=2 or part.get("row_caption"):
                continue
            if all(any(l-.25*ch<x<r+.25*ch and k-.25*ch<y<h+.25*ch
                       for t in ts for x,y in [t["xy"]]) for l,k,r,h in labels):
                parts.remove(part)


def outline_groups(wires, terminals, maps, scale):
    """Find unsupported high fan-out groups crossing a symbol interior.

    A real bus can have many contacts. Require both repeated contacts on
    one outline or anonymous fragments and neural evidence against a wire.
    """
    if maps is None:
        return set()
    by_group = defaultdict(list)
    for t in terminals:
        if t.get("group") is not None:
            by_group[t["group"]].append(t["ref"])
    suspect = {g for g,refs in by_group.items() if len(refs)>=8
               and (max(Counter(refs).values())>=.5*len(refs)
                    or sum(r.startswith("ANON_") for r in refs)>=.5*len(refs))}
    samples = defaultdict(list)
    for g,line in zip(wires["groups"],wires["segments"]):
        if g not in suspect:
            continue
        a,b,c,d = line
        n = max(1,round(hypot(c-a,d-b)/max(1,scale.stroke_w)))
        for j in range(n):
            f = (j+.5)/n
            x,y = round(a+f*(c-a)),round(b+f*(d-b))
            if 0<=x<maps.shape[2] and 0<=y<maps.shape[1]:
                samples[g].append((float(maps[0,y,x]),float(maps[1,y,x])))
    return {g for g,points in samples.items() if len(points)>=8
            and sum(w for w,s in points)<.16*len(points)
            and sum(s for w,s in points)>.38*len(points)}



def inner_numbers(parts, texts, ch):
    """Check a duplicated outer read against two interleaved inner pin banks."""
    for part in parts:
        stems = part.get("stems", ())
        n = len(stems)
        if n<10 or n%2 or len({s.get("pin_text") for s in stems})>.5*n:
            continue
        a,b,c,d = part["box"]
        banks = [sorted((s for s in stems if s["side"]==side),key=lambda s:s["xy"][1])
                 for side in ("left","right")]
        if any(len(row)!=n//2 for row in banks):
            continue
        left,right = banks
        pitch = (left[-1]["xy"][1]-left[0]["xy"][1])/(len(left)-1)
        if pitch<.8*ch or any(abs(s["xy"][1]-left[0]["xy"][1]-i*pitch)>.22*pitch
                              for row in banks for i,s in enumerate(row)):
            continue
        observations = []
        for side,row in enumerate(banks):
            for i,stem in enumerate(row):
                y = stem["xy"][1]
                for t in texts:
                    token = t.get("text") or ""
                    if not t.get("valid_json") or not token.isdecimal() or len(token)>4:
                        continue
                    l,k,r,h = t["box"]
                    dist = c-r if side else l-a
                    if 0<=dist<ch and a<=l<r<=c and h-k<1.65*ch and abs((h+k)/2-y)<.3*pitch:
                        observations.append((side,i,int(token)))
        models = []
        for order in (banks,banks[::-1]):
            for direction in (1,-1):
                seq = [s for pair in zip(*order) for s in pair][::direction]
                ids = {id(s):j for j,s in enumerate(seq,1)}
                hits = Counter(side for side,i,v in observations if ids[id(banks[side][i])]==v)
                if min(hits[0],hits[1])>=3 and sum(hits.values())>=max(.4*n,.85*len(observations)):
                    models.append(seq)
        if len(models)==1:
            for i,s in enumerate(models[0],1):
                s.update(pin_text=str(i),pin_valid=True,sequence_verified=True)

