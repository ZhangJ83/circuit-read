"""Localized ERC review. Never use the page or suite identity for a decision."""
from collections import Counter
from PIL import Image
from assignment import expected_numbers


def penalty(values, valid, expected):
    seen = Counter(v for v in values if valid(v))
    missing = sum(not valid(v) for v in values)
    repeated = sum(n-1 for n in seen.values())
    mismatches = sum(v != target for v, target in zip(values, expected) if target)
    return 4*missing + 3*repeated + 2*mismatches


def local_image(image, box, rotated, factor, crop):
    l,t,r,b = box
    if min(r-l,b-t)<=0 or (r-l)*(b-t) >= .4*image.width*image.height:
        return None
    patch = crop(image, box, rotated, pad_ratio_x=.16, pad_ratio_y=.15)
    if patch.width*patch.height >= .5*image.width*image.height:
        return None
    return patch.resize(tuple(max(1, round(factor*d)) for d in patch.size), Image.Resampling.LANCZOS)


def fields(parts, refs, reader, image, ch, batch_size, crop, valid_pin, ref_pattern):
    jobs = []
    groups = [(refs, "text", lambda s: bool(ref_pattern.fullmatch(s or "")), {})]
    for part in parts:
        stems = part.get("stems", ())
        if stems:
            groups.append((stems, "pin_text", valid_pin, expected_numbers(stems,ch)))
    for group, (objects, key, valid, expected) in enumerate(groups):
        labels = Counter(o.get(key) for o in objects)
        pins = key == "pin_text"
        orphan = pins and sum(o.get("wire_group") is None for o in objects) >= 2
        mega = pins and len(objects) >= 30 and len(labels) < .5*len(objects)
        for i,o in enumerate(objects):
            if o.get("sequence_verified"):
                continue
            value = o.get(key)
            weak = not o.get("pin_valid" if pins else "valid_json",True)
            conflict = labels[value]>1 or not valid(value)
            if not conflict and not weak and not (orphan and o.get("wire_group") is None) and not mega:
                continue
            box = o.get("pin_box" if pins else "box")
            if box is None:
                continue
            target = expected.get(id(o))
            if not conflict and not weak and (not target or value == target):
                continue
            jobs.append((group,i,box,o.get("rotated",False),mega,weak))
    # Retry unresolved crops at a second sampling density. Large fused regions
    # benefit from a smaller view, small lettering from supersampling.
    for attempt in range(2):
        views, active = [], []
        for group,i,box,rot,mega,weak in jobs:
            objects,key,valid,expected = groups[group]
            current = objects[i].get(key)
            if attempt and valid(current) and sum(o.get(key)==current for o in objects)==1:
                continue
            factor = (.75 if mega else 2.) if not attempt else 1.5
            view = local_image(image,box,rot,factor,crop)
            if view is None:
                continue
            views.append(view)
            active.append((group,i,weak))
        if not views:
            continue
        for (group,i,weak), result in zip(active,reader.ocr_crops(views,batch_size=batch_size),strict=True):
            objects,key,valid,expected = groups[group]
            value = (result.get("text") or "").strip()
            if not result.get("valid_json") or not valid(value):
                continue
            old = [o.get(key) for o in objects]
            targets = [expected.get(id(o)) for o in objects]
            trial = old.copy()
            trial[i] = value
            # An already valid caption can be a real pin even if its
            # neighbor was misread. Require independent sequence support.
            if key=="pin_text" and valid(old[i]) and not weak:
                if targets[i]!=value or len(objects)<4:
                    continue
            if value != old[i] and value in old:
                continue
            if penalty(trial,valid,targets) >= penalty(old,valid,targets):
                continue
            objects[i][key] = value
            objects[i]["pin_valid" if key=="pin_text" else "valid_json"] = True


def reread_fusion(entity, image, front, ch, split):
    """Re-evaluate a fused outline on a crop without mutating the page map cache."""
    import cv2
    import numpy as np
    from instance_unet import infer_instances
    provider = front.get("geom_provider")
    maps = getattr(provider,"instances",None)
    if maps is None or not getattr(provider,"v14",False) or provider.model is None:
        return None
    x,y,r,b = entity["bbox"]
    if max(r-x,b-y) < 8*ch or min(r-x,b-y)<ch:
        return None
    margin = round(1.5*ch)
    l,t = max(0,x-margin),max(0,y-margin)
    u,v = min(image.width,r+margin),min(image.height,b+margin)
    if (u-l)*(v-t) >= .35 * image.width*image.height:
        return None
    # Require independent tip votes for two widely separated centers.
    mask = (maps[5,t:v,l:u] > .55).astype("uint8")
    count, _, _, centers = cv2.connectedComponentsWithStats(mask)
    if not 5<=count<=1025:
        return None
    coords = np.rint(centers[1:]).astype(int) + [l,t]
    xx,yy = coords.T
    votes = coords + maps[6:8,yy,xx].T
    inside = (votes[:,0]>=x)&(votes[:,0]<r)&(votes[:,1]>=y)&(votes[:,1]<b)
    votes = votes[inside]
    if len(votes)<4 or max(np.ptp(votes,axis=0))<4*ch:
        return None
    center = np.median(votes,axis=0)
    initial = np.linalg.norm(votes-center,axis=1)
    if np.count_nonzero(initial>2*ch)<2:
        return None
    factor = .75 if max(u-l,v-t)>32*ch else 1.5
    patch = image.crop((l,t,u,v))
    size = tuple(max(1,round(d*factor)) for d in patch.size)
    result = infer_instances(patch.resize(size,Image.Resampling.LANCZOS),provider.model,provider.device)
    local = np.stack([cv2.resize(m,patch.size) for m in result])
    local[6::2] *= patch.width/size[0]
    local[7::2] *= patch.height/size[1]
    # split uses coordinates relative to the supplied raster.
    class Local:
        instances = local
    sub = dict(entity,bbox=[x-l,y-t,r-l,b-t])
    pieces = split([sub],dict(geom_provider=Local,strong_ink=mask),ch)
    if len(pieces)<2:
        return None
    for piece in pieces:
        a,c,d,e = piece["bbox"]
        piece["bbox"] = [a+l,c+t,d+l,e+t]
    # Score on independent native-resolution votes, charging a complexity
    # penalty for each extra body. Reject unsupported or singleton shards.
    proposed = np.array([[(a+d)/2,(c+e)/2] for a,c,d,e in (p["bbox"] for p in pieces)])
    distances = np.linalg.norm(votes[:,None]-proposed,axis=2)
    support = np.bincount(distances.argmin(1),minlength=len(pieces))
    cost = distances.min(axis=1).sum() + 2*ch*(len(pieces)-1)
    if support.min()>=2 and cost<initial.sum():
        return pieces
    return None


def recover_cluster(image, result, adapter, reader, batch, region_check):
    """Re-read one orphan cluster. Never discard a separate region of the page."""
    import numpy as np
    from scipy.spatial import cKDTree
    from dual_discovery import REF_RE, _fragment_flood, _read_once, box_center
    from monochrome_front import analyze_monochrome
    front = result["front"]
    terminals = result["terminals"]
    missing = [t for t in terminals if t.get("group") is None or t.get("no_net")]
    if len(missing)<4 or len(missing)<.5*len(terminals):
        return result
    ch = front["scale"].char_h
    points = [box_center(t["box"]) for t in result["all_texts"]
              if t.get("valid_json") and REF_RE.fullmatch(t.get("text") or "")]
    if len(points) < 4:
        return result
    # Connected components of nearby designators must include the orphan
    # tips. Prevent a detached title block from widening a review crop.
    anchor = len(points)
    points.extend(t["xy"] for t in terminals)
    points.extend(c["center"] for c in result["components"])
    tree = cKDTree(points)
    todo = [anchor]
    group = set()
    while todo:
        i = todo.pop()
        if i not in group:
            group.add(i)
            todo.extend(j for j in tree.query_ball_point(points[i], 24*ch) if j not in group)
    if any(i not in group for i in range(anchor,len(points))) or sum(i<anchor for i in group)<4:
        return result
    pts = np.array([points[i] for i in sorted(group)])
    l,t = np.maximum(0,4*np.floor((pts.min(axis=0)-6*ch)/4)).astype(int)
    r,b = np.minimum(image.size,4*np.ceil((pts.max(axis=0)+6*ch)/4)).astype(int)
    if (r-l)*(b-t) >= .6*image.width*image.height or min(r-l,b-t)<6*ch:
        return result
    crop = image.crop(tuple(map(int,(l,t,r,b))))
    patch = crop.resize(tuple(round(.75*n) for n in crop.size),Image.Resampling.BICUBIC)
    local = analyze_monochrome(patch)
    prepared = _read_once(patch,local,adapter,geometry_only=True)
    if not prepared or _fragment_flood(*prepared[:2]):
        return result
    if sum(map(len,prepared[:2])) <= len(result["components"]):
        return result
    alt = _read_once(patch,local,adapter,batch_size=batch,ocr_adapter=reader,
                     region_check=region_check,_allow_multiscale=False,prepared=prepared)
    def quality(read):
        names = {c["ref"] for c in read["components"] if REF_RE.fullmatch(c["ref"])}
        pins = read["terminals"]
        linked = [p for p in pins if p.get("group") is not None and not p.get("no_net")]
        nets = Counter(p["group"] for p in linked)
        defects = sum("duplicate" in f["code"] for f in read["review_flags"])
        density = sum(k*(k-1)/2 for k in nets.values())/max(1,len(pins))
        score = 2*len(names) + len(linked) - defects - (len(pins)-len(linked))
        return names,score,density,len(linked)
    old,base,_,linked = quality(result)
    names,score,density,new = quality(alt)
    if (score<=base or new<=linked or len(names)<len(old)+2 or not old.issubset(names)
            or len(names)<.6*len(alt["components"]) or density>12):
        return result
    alt["coord_origin"] = (int(l),int(t))
    alt["coord_ratio"] = (crop.width/patch.width,crop.height/patch.height)
    alt["review_flags"].append(dict(code="orphan_cluster_reread",target="page",
        detail=f"Recovered a localized cluster with {new-linked} additional connected contacts"))
    return alt
