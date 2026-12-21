"""Detect opposed rows of repeated leads from measured stroke geometry."""
from collections import Counter
import numpy as np
import cv2

def lines(ink,length,vertical):
    kernel=np.ones((1,int(length)),np.uint8)
    f=cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel.T if vertical else kernel)
    stats=cv2.connectedComponentsWithStats(f,connectivity=8)[2]
    return [(x,y,x+w-1,y+h-1) for x,y,w,h,_ in stats[1:].tolist()]

def regular_rows(front):
    ink=front["strong_ink"].astype(np.uint8)
    scale=front["scale"]
    ch=scale.char_h
    stroke=max(1,round(scale.stroke_w))
    height,width=ink.shape
    bodies=[]
    for transpose in [False,True]:
        m=ink.T.copy() if transpose else ink
        edges=sorted(lines(m,round(9*ch)|1,True))
        for i,(x,y,u,v) in enumerate(edges):
            left=(x+u)//2
            if u-x>ch:continue
            for a,b,c,d in edges[i+1:]:
                right=(a+c)//2
                if right-left>min(28*ch,v-y):break
                if right-left<1.5*ch or c-a>ch or max(abs(b-y),abs(d-v))>ch:continue
                pad=round(1.45*ch)
                if left<pad or right+pad>=m.shape[1]:continue
                # Two independent exterior runs must terminate at the same row.
                both=(m[y:v+1,left-pad:left+1].mean(1)>.86)&(m[y:v+1,right:right+pad+1].mean(1)>.86)
                yy=np.flatnonzero(both)+y
                if len(yy)<8:continue
                centers=[int(round(t.mean())) for t in np.split(yy,np.flatnonzero(np.diff(yy)>1)+1)]
                if len(centers)<8:continue
                gaps=np.diff(centers)
                pitch=np.median(gaps)
                if pitch<.65*ch or max(abs(gaps-pitch))>.22*pitch or centers[-1]-centers[0]<.78*(v-y):continue
                extensions=[]
                for row in centers:
                    strip=m[row-stroke:row+stroke+1].any(0)
                    ll=np.flatnonzero(~strip[:left])
                    rr=np.flatnonzero(~strip[right:])
                    extensions.append((left-ll[-1]-1 if len(ll) else left,
                                       rr[0]-1 if len(rr) else len(strip)-right-1))
                ext=np.array(extensions)
                base=float(np.percentile(ext,25))
                if not 1.45*ch<=base<=8*ch:continue
                if np.mean(abs(ext-base)<.35*ch)<.4:continue
                # Locate the center of the end marker on a repeated stroke.
                offsets=[]
                for row,rr in zip(centers,ext):
                    for sign,edge,dist in [(-1,left,rr[0]),(1,right,rr[1])]:
                        if abs(dist-base)>.35*ch:continue
                        margin=round(min(.33*pitch,.58*ch))
                        idx=edge+sign*np.arange(max(1,int(base)-margin),int(base)+margin)
                        if idx.min()<0 or idx.max()>=m.shape[1]:continue
                        region=m[row-margin:row+margin+1,idx]
                        peak=region.sum(0)
                        if peak.max()>=3*stroke:
                            offsets.append(abs(np.mean(idx[peak>=peak.max()*.85])-edge))
                length=round(np.median(offsets) if offsets else base)
                if left<length or right+length>=m.shape[1]:continue
                def point(xx,yy):return [int(yy),int(xx)] if transpose else [int(xx),int(yy)]
                def rect(x,y,u,v):return point(x,y)+point(u,v)
                stems=[]
                for row in centers:
                    for edge,sign in [(left,-1),(right,1)]:
                        tip=edge+sign*length
                        side=(("top" if sign<0 else "bottom") if transpose else ("left" if sign<0 else "right"))
                        lo,hi=sorted([edge+sign*(stroke+1),tip])
                        top=max(0,row-round(.88*pitch))
                        bottom=row-stroke
                        mask=m[top:bottom,lo:hi]
                        yy,xx=np.where(mask)
                        box=None
                        if len(xx):
                            box=rect(lo+xx.min(),top+yy.min(),lo+xx.max()+1,top+yy.max()+1)
                        stems.append(dict(xy=point(tip,row),side=side,stem_len=length,pin_box=box,
                            pin_box_candidates=[],rotated=transpose,wire_group=None,pin_idx=-1))
                bodies.append(dict(box=rect(left,y,right,v),center=point((left+right)/2,(y+v)/2),stems=stems,
                                   pitch=float(pitch),transposed=transpose))
                break
    return bodies


def match_banks(front):
    """Require regular lead rows to dominate the observed layout."""
    from dual_discovery import _attach_group
    banks=regular_rows(front)
    if len(banks)<2:return
    stems=[s for b in banks for s in b["stems"]]
    if len(stems)<.45*len(front["text_boxes"]):return
    ch=front["scale"].char_h
    wires=front["wires"]
    groups={}
    for s in stems:
        g=_attach_group(s["xy"],wires,.6*ch)
        s["wire_group"]=g
        if g is not None:groups.setdefault(g,[]).append(s["xy"])
    if len(groups)<2 or sum(map(len,groups.values()))<.08*len(stems):return
    # A rail projecting past a set of parallel leads can end in a power
    # symbol. Only printed text along its outward axis may name that group.
    supply=[]
    runs={}
    for seg,g in zip(wires["segments"],wires["groups"]):
        if g in groups:
            runs.setdefault(g,[]).extend([seg[:2],seg[2:]])
    for group,ends in runs.items():
        if len(groups[group])<2:continue
        contacts=np.asarray(groups[group])
        ends=np.asarray(ends)
        for axis in range(2):
            if np.ptp(contacts[:,axis])<ch:continue
            for sign in (-1,1):
                extreme=np.argmax(sign*ends[:,axis])
                x,y=map(int,ends[extreme])
                if sign*ends[extreme,axis]-np.max(sign*contacts[:,axis])<.55*ch:continue
                dx,dy=(sign,0) if axis==0 else (0,sign)
                # Require a projecting line in the normal direction.
                if not any(g==group and abs(seg[axis]-seg[axis+2])>ch*.4
                           and abs(seg[1-axis]-(x,y)[1-axis])<ch*.4
                           for seg,g in zip(wires["segments"],wires["groups"])):continue
                u,v=x+dx*3*ch,y+dy*3*ch
                supply.append(dict(x=x,y=y,dir=(dx,dy),group=group,
                                   symbol_box=[min(x,u)-ch,min(y,v)-ch,max(x,u)+ch,max(y,v)+ch]))
    # Isolate printed lead captions from the reference and value pools.
    keep=[]
    for t in front["text_boxes"]:
        a,b,c,d=t["box"];x,y=(a+c)/2,(b+d)/2
        def inside(bank):
            l,i,r,j=bank["box"]
            margin=bank["stems"][0]["stem_len"]+ch*.45
            if bank["transposed"]:return l<=x<=r and i-margin<=y<=j+margin
            return l-margin<=x<=r+margin and i-ch*.5<=y<=j
        if not any(inside(bank) for bank in banks):keep.append(t)
    return dict(front,terminal_rows=banks,regular_banks=True,rail_tips=supply,text_boxes=keep)


def sequence(stems,ink):
    """Vote for a printed alphabetic prefix and an integer progression."""
    import re
    for side in {s["side"] for s in stems}:
        axis=int(side in ("left","right"))
        items=sorted((s for s in stems if s["side"]==side),key=lambda s:s["xy"][axis])
        votes=Counter()
        casing=Counter()
        relative=[]
        for i,s in enumerate(items):
            m=re.fullmatch(r"([a-zA-Z]+)([0-9]+)",s.get("pin_text") or "")
            if m:
                casing[m[1]]+=1
                if len(m[1])==1 and s.get("pin_box") and axis:
                    x,y,u,v=s["pin_box"]
                    word=ink[y:v,x:u]
                    if word.size:
                        # Estimate the initial glyph height relative to the
                        # digits. A short x-height disambiguates letter case.
                        gap=np.where(~word.any(0))[0]
                        expected=(u-x)/len(m[0])
                        gap=gap[(gap>.48*expected)&(gap<1.45*expected)]
                        if len(gap):
                            split=gap[np.argmin(abs(gap-expected))]
                            first=np.flatnonzero(word[:,:split].any(1))
                            rest=np.flatnonzero(word[:,split:].any(1))
                            if len(first)>1 and len(rest)>1:
                                relative.append((np.ptp(first)+1)/(np.ptp(rest)+1))
                for stride in (-2,-1,1,2):
                    votes[m[1].casefold(),stride,int(m[2])-stride*i]+=1
        top=votes.most_common(2)
        if not top or top[0][1]<max(4,len(items)*.5) or (len(top)>1 and top[1][1]==top[0][1]):continue
        prefix,stride,start=top[0][0]
        prefix=max((v for v in casing if v.casefold()==prefix),key=casing.get)
        if len(relative)>=4 and np.median(relative)<.87:
            prefix=prefix.lower()
        if min(start,start+stride*(len(items)-1))<0:continue
        for i,t in enumerate(items):
            t.update(pin_text=prefix+str(start+stride*i),pin_valid=True,sequence_verified=True)
