"""Reconstruct causal motion streams. Only the public development train/validation telemetry is read."""
from base39 import *
import force38 as old
import force_offset38 as offset
import force_oof38 as stated
from functools import lru_cache

ROOT=OUT/"free"
for child in ("models","pred","report","pilot","scores","sensitivity"):
    (ROOT/child).mkdir(exist_ok=True,parents=True)
AXES="xyz"
LINEAR=("mean","linear","physics")
NETS=("motion50","error12","error50","residual50","past50")
PANELS=("train","validation")
INNER=(0,1,2,3,4)
DATA=ROOT/"series.npz"
META=ROOT/"series.json"
W=np.exp(np.arange(-5,1)/3.)
W=W/W.sum()


def source():
    return signed(__file__,old.__file__,offset.__file__,stated.__file__)


def terms(q,v,u):
    # No fixed sample time or link masses. The coefficients absorb the units of per-row differences.
    k=np.arange(len(q))
    before=lambda a,j:a[(k-j).clip(min=0)]
    speed=(v+before(v,1)+before(v,2))/3.
    dv=(v-before(v,3))/3.
    dq=(q-before(q,3))/3.
    slip=np.tanh((q-before(q,8))/.012)
    block=np.cumsum(q[:,1:],1)
    gravity=np.column_stack([np.sin(block),np.cos(block)])
    columns=[]
    for j in range(4):
        # Base rotation has no gravity column in this rigid chain.
        feature=np.column_stack([v[:,j],speed[:,j],dv[:,j],dq[:,j],
               np.tanh(v[:,j]/.10),np.tanh(speed[:,j]/.10),slip[:,j]])
        take=np.tile((np.arange(3)>=j-1)&(j!=0),2)
        columns.append(np.column_stack([feature,gravity*take]))
    linear=np.column_stack([q,v,u-q,speed,dv,dq,before(q,5),before(u-q,5)])
    return np.stack(columns,1),linear


def stream(x):
    assert x.ndim==2 and x.shape[1]==16
    u,q,v,i=np.split(x,4,1)
    lag=np.concatenate((np.zeros_like(i[:1]),i[:-1]))
    physical,linear=terms(q,v,u)
    return dict(inputs=np.column_stack([q,v,u-q,lag]),current=i,physical=physical,linear=linear)


def build():
    blocks=[]
    records=[]
    offset0=0
    index=read(old.WORK/"data.json")["files"]
    for part,tag in enumerate(PANELS):
        path=old.WORK/("seen_"+tag+".npz")
        assert index[path.name]["sha"]==sha(path)
        a=load(path,"ref","rec","x")
        directions=index[path.name]["directions"]
        groups={}
        for rec in np.unique(a["rec"]):
            rows=np.flatnonzero(a["rec"]==rec)
            assert (np.diff(rows)==1).all()
            ref=int(a["ref"][rows[0]])
            assert (a["ref"][rows]==ref).all()
            seq=a["x"][rows]
            values=np.concatenate([seq[...,:4],seq[...,8:20]],-1)
            np.testing.assert_array_equal(values[1:,:-1],values[:-1,1:])
            raw=np.concatenate((values[0,:11],values[:,-1]))
            assert len(raw)>60
            full=stream(raw)
            point=len(raw)//2
            mask=raw.copy()
            mask[point:,12:]+=2.
            mask[point+1:,:12]+=.4
            check=stream(mask)
            for k in ("inputs","physical","linear"):
                np.testing.assert_array_equal(full[k][:point+1],check[k][:point+1])
            name=directions[rec]
            count=groups.get((name,ref),0)
            groups[name,ref]=count+1
            t=np.arange(len(raw))
            idx=np.r_[np.full(11,-1,int),rows]
            fill=lambda v:np.full(len(t),v,int)
            blocks.append(dict(**full,part=fill(part),ref=fill(ref),record=fill(rec),
                 uid=fill(len(records)),axis=fill(AXES.index(name[6])),inner=fill(count//2),
                 row=t,original=idx))
            records.append(dict(tag=tag,record=int(rec),count=count,ref=ref,starts=offset0,length=len(raw)))
            offset0+=len(raw)
        assert len(groups)==12 and set(groups.values())==({8}if part==0 else {1})
    data={k:np.concatenate([row[k]for row in blocks])for k in blocks[0]}
    assert len(records)==108
    expected=[]
    for axis in AXES:
        ranges=[]
        for fold in INNER:
            fit,query=split(data,axis,fold)
            ranges.append(query)
            entry=dict(axis=axis,fold=fold,fit_files=len(np.unique(data["uid"][fit])),
                query_files=len(np.unique(data["uid"][query])),fit_rows=len(fit),query_rows=len(query))
            assert (entry["fit_files"],entry["query_files"])==((32,36) if fold==4 else (24,16))
            expected.append(entry)
        all0=np.concatenate(ranges)
        assert len(np.unique(all0))==len(all0)
        assert set(data["uid"][all0])==set(data["uid"][(data["part"]==0)|(data["axis"]==AXES.index(axis))])
    scores=[]
    for panel in (0,1):
        n=[int(((data["ref"]==ref)&(data["row"]>=55)&(data["part"]==panel)).sum())for ref in (0,1)]
        assert n==[26537,26537] if panel==0 else n==[3274,3274]
        scores.append(n)
    save(DATA,**data)
    write(META,dict(hash=sha(DATA),source=source(),input=sha(old.WORK/"data.json"),
       counts=scores,files=len(records),entries=len(data["row"]),folds=expected))
    print(len(records),scores,flush=True)


def get():
    x=read(META)
    assert x["source"]==source()and x["hash"]==sha(DATA)
    return load(DATA)


def split(d,axis,fold):
    assert fold in INNER
    hold=d["axis"]==AXES.index(axis)
    train=(d["part"]==0)&~hold
    valid=d["row"]>=50
    if fold==4:
        q=hold
        fit=train
    else:
        q=train&(d["inner"]==fold)
        fit=train&~q
    kept=np.flatnonzero(valid&fit&(d["ref"]==1))
    test=np.flatnonzero(valid&q)
    assert not set(d["uid"][kept])&set(d["uid"][test])
    assert (d["ref"][kept]==1).all()
    return kept,test


def weights(d,ix):
    _,group,n=np.unique(d["uid"][ix],return_inverse=True,return_counts=True)
    q=1./n[group]
    return q/q.sum()


def linearfit(x,y,w):
    mx=w@x
    my=w@y
    z=x-mx
    gram=z.T@(z*w[:,None])
    ridge=.02*np.diag(np.diag(gram).clip(min=1.e-9))
    coef=np.linalg.solve(gram+ridge,z.T@((y-my)*w[:,None]))
    return my-mx@coef,coef


def baseline(d,fit,mode):
    y=d["current"][fit]
    w=weights(d,fit)
    if mode=="mean":
        return np.broadcast_to(w@y,d["current"].shape)
    if mode=="linear":
        x=d["linear"]
        b,a=linearfit(x[fit],y,w)
        return b+x@a
    assert mode=="physics"
    out=[]
    for j in range(4):
        x=d["physical"][:,j]
        b,a=linearfit(x[fit],y[:,j:j+1],w)
        out.append(b+x@a)
    return np.column_stack(out)


def options():
    yield from ((a,m,0)for a in AXES for m in LINEAR)
    yield from ((a,m,s)for a in AXES for m in NETS for s in SEEDS)


def prefix(a,m,s,fold):
    return f"{a}_{m}_{s}_f{fold}"


def paths(a,m,s,fold):
    x=prefix(a,m,s,fold)
    q=ROOT/"pred"/(x+".npz")
    return [q,q.with_suffix(".json")]+([]if m in LINEAR else [ROOT/"models"/(x+".pt")])


if __name__=="__main__":
    build()
