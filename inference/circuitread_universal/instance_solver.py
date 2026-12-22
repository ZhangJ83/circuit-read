"""Instance votes, global assignment and targeted electrical consistency checks."""
from collections import Counter
from math import hypot
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

def predictions(front):
    p=getattr(front.get("geom_provider"),"instances",None)
    if p is not None and p.shape[1:]==front["strong_ink"].shape:
        return p

def split_fused(entities,front,ch):
    """Require distinct body votes supported by two or more separated pin peaks."""
    p=predictions(front)
    if p is None:
        return entities
    import cv2
    out=[]
    for e in entities:
        x,y,u,v=e["bbox"]
        if max(u-x,v-y)<6*ch or e["npix"]<6*ch:
            out.append(e)
            continue
        a,b=max(0,int(x-ch)),max(0,int(y-ch))
        tips=p[5,b:int(v+ch),a:int(u+ch)]
        h,w=tips.shape
        count,_,_,centers=cv2.connectedComponentsWithStats((tips>.55).astype("uint8"))
        if count<5 or count>1025:
            out.append(e)
            continue
        coords=np.rint(centers[1:]).astype(int)+[a,b]
        xx,yy=coords.T
        votes=coords+p[6:8,yy,xx].T.astype(float)
        tree=cKDTree(votes)
        seeds=[]
        for i in np.argsort([-len(j) for j in tree.query_ball_point(votes,1.5*ch)]):
            near=tree.query_ball_point(votes[i],1.5*ch)
            c=np.median(votes[near],axis=0)
            if (len(near)>=2 and x<=c[0]<=u and y<=c[1]<=v
                    and all(np.linalg.norm(c-s)>4*ch for s in seeds)):
                seeds.append(c)
        if len(seeds)<2:
            out.append(e)
            continue
        iy,ix=np.where(e["sub"])
        px,py=ix+x,iy+y
        centers=np.column_stack([px,py])+p[8:10,py,px].T
        dist,idx=cKDTree(seeds).query(centers)
        parts=[]
        for j in range(len(seeds)):
            mask=idx==j
            if mask.sum()<max(ch*2,.03*len(idx)) or np.median(dist[mask])>1.8*ch:
                break
            xs,ys=px[mask],py[mask]
            l,t,r,d=map(int,(xs.min(),ys.min(),xs.max()+1,ys.max()+1))
            sub=np.zeros((d-t,r-l),bool)
            sub[ys-t,xs-l]=True
            parts.append(dict(sub=sub,bbox=[l,t,r,d],npix=int(mask.sum())))
        out.extend(parts if len(parts)==len(seeds) else [e])
    return out

def assign_owners(parts,p,ch):
    """Match observed contacts to available boundary slots, preserving capacity."""
    slots=[(i,t) for i,c in enumerate(parts) for t in c.get("stems",())]
    if p is None or not slots:
        return
    xy=np.asarray([t["xy"] for _,t in slots],float)
    targets=np.asarray([parts[i]["center"] for i,_ in slots])
    radius=max(2,round(.7*ch))
    tree=cKDTree(xy)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    rows=[];cols=[];cost=[]
    for i,(x,y) in enumerate(xy):
        a,b=max(0,round(x)-radius),max(0,round(y)-radius)
        tip=p[5,b:round(y)+radius+1,a:round(x)+radius+1]
        vote=targets[i]
        if tip.size and tip.max()>.48:
            dy,dx=np.unravel_index(tip.argmax(),tip.shape)
            vote=np.array([a+dx,b+dy])+p[6:8,b+dy,a+dx]
        for j in tree.query_ball_point(xy[i],2.2*ch):
            if i!=j and slots[i][0]==slots[j][0]:
                continue
            distance=np.linalg.norm(xy[i]-xy[j])
            owner=np.linalg.norm(vote-targets[j])
            rows.append(i);cols.append(j)
            cost.append(.001+distance+.7*min(owner,6*ch)+(.5*ch if j!=i else 0))
    matrix=csr_matrix((cost,(rows,cols)),shape=(len(xy),len(xy)))
    src,dst=min_weight_full_bipartite_matching(matrix)
    groups=[[] for _ in parts]
    for i,j in sorted(zip(src,dst),key=lambda z:z[1]):
        groups[slots[j][0]].append(slots[i][1])
    for part,stems in zip(parts,groups):
        if stems:part["stems"]=stems

def repair(parts,refs,wires,text,used,reserved,reader,image,ch,batch_size,crop,valid_pin,ref_pattern):
    """Re-read conflicted fields at higher resolution, then assign unused pin tokens once."""
    counts=Counter(r["text"] for r in refs)
    jobs=[]
    for r in refs:
        if counts[r["text"]]>1 or not r.get("valid_json",True):
            jobs.append((r,"text",r["box"],r.get("rotated",False)))
    contacts=[t for c in parts for t in c.get("stems",())]
    nets=Counter(t.get("wire_group") for t in contacts)
    stubs=wires.get("hanging_tips",[])
    stub_tree=cKDTree([(s["x"],s["y"]) for s in stubs]) if stubs else None
    for part in parts:
        stems=part.get("stems",())
        labels=Counter(t.get("pin_text") for t in stems)
        for t in stems:
            if t.get("sequence_verified"):continue
            value=t.get("pin_text")
            group=t.get("wire_group")
            if t.get("pin_box") is not None and (not valid_pin(value) or labels[value]>1
                    or group is None or (stub_tree is not None and stub_tree.query(t["xy"])[0]<ch) or nets[group]>max(12,len(contacts)*.25)):
                jobs.append((t,"pin_text",t["pin_box"],t.get("rotated",False)))
    views=[]
    from PIL import Image
    for obj,key,box,rot in jobs:
        im=crop(image,box,rot,pad_ratio_x=.16,pad_ratio_y=.15)
        views.append(im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS))
    for (obj,key,_,_),r in zip(jobs,reader.ocr_crops(views,batch_size=batch_size),strict=True):
        s=(r.get("text") or "").strip()
        if not r["valid_json"]:continue
        if key=="text" and ref_pattern.fullmatch(s) and counts[s]==0:
            obj[key]=s
            counts[s]+=1
        if key=="pin_text" and valid_pin(s) and (not valid_pin(obj.get(key)) or not obj.get("pin_valid")):
            obj[key]=s
            obj["pin_valid"]=True
    pool=[t for t in text if t.get("idx") not in used and t.get("idx") not in reserved
          and t.get("text") and valid_pin(t["text"])]
    failed=[]
    for c in parts:
        claimed=set()
        for t in sorted(c.get("stems",()),key=lambda s:s.get("wire_group") is None):
            v=t.get("pin_text")
            if (t.get("sequence_verified") or valid_pin(v)) and v not in claimed:claimed.add(v)
            else:failed.append((t,claimed))
    if not failed or not pool:return
    limit=2.5*ch
    costs=np.full((len(failed),len(pool)+len(failed)),limit)
    for i,(t,claimed) in enumerate(failed):
        x,y=t["xy"]
        for j,r in enumerate(pool):
            if r["text"] in claimed:continue
            a,b,c,d=r["box"]
            costs[i,j]=hypot(max(a-x,0,x-c),max(b-y,0,y-d))+.45*ch*(not r.get("valid_json",False))
    for i,j in zip(*linear_sum_assignment(costs)):
        if j>=len(pool) or costs[i,j]>=limit:continue
        t,claimed=failed[i];r=pool[j]
        if r["text"] not in claimed:
            t["pin_text"]=r["text"]
            claimed.add(r["text"])
            used.add(r["idx"])

def reread_context(reader,image,parts,pairs,assigned,refs,ch,valid,pattern):
    """Use joint reads only for missing or contradicted evidence."""
    import json,torch
    from math import atan2,pi
    prompt="Read the central component. Return JSON [ref,value,[pin numbers in clockwise order from top]]."
    jobs=[]
    for i,part in enumerate(parts):
        stems=part.get("stems",[])
        if not stems or len(stems)>64:continue
        ref=refs[assigned[i]]["text"] if i in assigned else None
        texts=[t.get("pin_text") for t in stems]
        conflicts=len(texts)-len(set(texts))+sum(not valid(t) for t in texts)
        aligned=ref and pairs.get(i,(None,))[0]==ref
        if aligned and not conflicts and len(stems)<8:continue
        if all(t.get("sequence_verified") for t in stems):continue
        x,y=part["center"]
        dx=max([abs(x-t["xy"][0]) for t in stems]+[ch])+3*ch
        dy=max([abs(y-t["xy"][1]) for t in stems]+[ch])+3*ch
        crop=image.crop((max(0,x-dx),max(0,y-dy),min(image.width,x+dx),min(image.height,y+dy)))
        order=sorted(stems,key=lambda t:atan2(t["xy"][0]-x,y-t["xy"][1])%(2*pi))
        jobs.append((i,ref,crop,order,conflicts+int(not aligned)))
    jobs=sorted(jobs,key=lambda j:(-j[4],-len(j[3])))[:12]
    with torch.inference_mode(),reader._own_modules(),torch.autocast("cuda",enabled=reader.device=="cuda",dtype=reader.dtype):
        for j in range(0,len(jobs),4):
            batch=jobs[j:j+4]
            enc=reader.encode_crops([r[2] for r in batch])
            out=(reader._decode_batch(enc,[prompt]*len(batch),192) if reader.device=="cuda"
                 else [reader.model.decode(e,prompt,192) for e in enc])
            for (i,ref,_,order,_),r in zip(batch,out):
                try:
                    a,b,pins=json.loads(r["raw"])
                    if not isinstance(a,str) or not pattern.fullmatch(a) or not isinstance(b,str):continue
                    region=pairs.get(i)
                    trusted=a==ref or (region and region[0]==a)
                    if ref and not trusted:continue
                    if not isinstance(pins,list) or not all(isinstance(s,str) and valid(s) for s in pins):continue
                    if len(pins)!=len(order) or len(set(pins))!=len(order):continue
                    old=[t.get("pin_text") for t in order]
                    support=sum(s==o for s,o in zip(pins,old))
                    if not trusted and support<2:continue
                    if not region or (a==ref and region[0]!=a and not region[1] and support>=2):
                        pairs[i]=(a,b)
                    # A joint reading can repair duplicate or interior captions
                    # only when the order is anchored by independent pin reads.
                    counts=Counter(old)
                    strong=trusted and support>=max(2,len(order)*.55)
                    for s,t,o in zip(pins,order,old):
                        if t.get("sequence_verified"):continue
                        if not valid(o) or (strong and (counts[o]>1 or (s.isdigit() and not o.isdigit()))):
                            t.update(pin_text=s,pin_valid=True)
                except (ValueError,TypeError):continue
