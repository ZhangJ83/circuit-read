"""Cross-check repeated banks and ambiguous rail spellings within one drawing."""
from collections import Counter,defaultdict
from statistics import median


def _bank(terms):
    """Return a single collinear bank with a regular pitch in reading order."""
    if len(terms)<3 or any(t["role"]!="printed_pin" for t in terms):
        return None
    x,y=zip(*(t["xy"] for t in terms))
    axis=int(max(y)-min(y)>max(x)-min(x))
    cross=(x,y)[1-axis]
    order=sorted(terms,key=lambda t:t["xy"][axis])
    gaps=[b["xy"][axis]-a["xy"][axis] for a,b in zip(order,order[1:])]
    pitch=median(gaps)
    if pitch<=0 or max(cross)-min(cross)>.2*pitch or max(abs(d-pitch) for d in gaps)>.2*pitch:
        return None
    return axis,order


def reconcile_banks(components,by_ref,flags):
    """Two independent copies must support a monotone row with identical orientation."""
    families=defaultdict(list)
    for c in components:
        if not c["value"].strip():
            continue
        terms=by_ref[c["ref"]]
        bank=_bank(terms)
        if bank:
            axis,order=bank
            families[c["category"],c["value"],axis,len(order)].append(order)
    for rows in families.values():
        if len(rows)<3:
            continue
        votes=Counter()
        sequences=[]
        for row in rows:
            labels=tuple(t["pin"] for t in row)
            sequences.append(labels)
            if not all(s.isdecimal() and len(s)<=5 for s in labels):
                continue
            steps={int(b)-int(a) for a,b in zip(labels,labels[1:])}
            if steps in ({1},{-1}):
                votes[labels]+=1
        if not votes:
            continue
        winner,count=votes.most_common(1)[0]
        if count<2 or count<=len(rows)/2:
            continue
        for row,labels in zip(rows,sequences):
            if labels==winner:
                continue
            # A uniform one-position shift, not a mirrored or partial unit.
            if not all(s.isdecimal() and len(s)<=5 for s in labels):
                continue
            shift={int(a)-int(b) for a,b in zip(labels,winner)}
            if shift not in ({-1},{1}):
                continue
            for term,label in zip(row,winner):
                term["pin"]=label
                term["role"]="inferred_order"
            flags.append(dict(code="bank_consensus",target=row[0]["ref"],
                detail=f"Uniform shift in a printed bank, corrected from {count} matching rows"))
            yield row[0]["ref"]


def rail_aliases(nets,by_ref):
    """Identify root-local spellings of a repeated power rail.

    A local label must span independent devices. The power symbol must
    feed multiple pins of the same bank. No additional spellings, nested
    scopes, shared devices or implicit anonymous-rail propagation.
    """
    groups=defaultdict(list)
    for n in nets:
        name=n["name"]
        if not name.startswith("#") and "/" not in name.removeprefix("/"):
            groups[name.removeprefix("/").casefold()].append(n)
    for variants in groups.values():
        if len(variants)!=2:
            continue
        local,power=sorted(variants,key=lambda n:n["scope"])
        if local["scope"]!="local" or power["scope"]!="power":
            continue
        if not local["name"].startswith("/") or power["name"].startswith("/"):
            continue
        attached=[Counter(t["ref"] for t in n["endpoints"]) for n in (local,power)]
        if set(attached[0]) & set(attached[1]) or len(attached[0])<2:
            continue
        if any(not any(count>=3 and len(by_ref[r])>count for r,count in a.items()) for a in attached):
            continue
        yield power["name"],local["name"]


def reconcile(doc):
    terms=doc["terminals"]
    flags=doc["review_flags"]
    by_ref=defaultdict(list)
    for term in terms:
        by_ref[term["ref"]].append(term)
    changed=list(reconcile_banks(doc["components"],by_ref,flags))
    aliases=dict(rail_aliases(doc["nets"],by_ref))
    if not aliases and not changed:
        return doc
    for source,target in aliases.items():
        flags.append(dict(code="review_rail_alias",target=target,
                          detail=f"Check inferred alias {source} across separate repeated pin banks"))
    endpoints=defaultdict(list)
    for t in terms:
        t["net"]=aliases.get(t["net"],t["net"])
        endpoints[t["net"]].append({k:t[k] for k in ("ref","pin","xy")})
    doc["nets"]=[dict(n,endpoints=endpoints[n["name"]]) for n in doc["nets"] if n["name"] in endpoints]
    return doc
