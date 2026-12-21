"""History-only ranking of compatible drive explanations using distinct virtual actions."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p19_bench import digest,store_json,initial
from p25_prepare import integrate
import p21_cache as pc
from p26_model import batch
import p26_core as core
from p28_bank import pool,lib,TAG,VIEWS
from p27_features import simulate
from p29_generate import ROOTS

PANELS=[k+"_"+v for k in ROOTS for v in VIEWS]
HERE=Path(__file__).resolve().parent
CODE={**TAG,**{k:digest(HERE/k) for k in ("p29_generate.py","p29_bank.py","p25_prepare.py","p28_bank.py")}}


def location(x,c,panel):
    if panel=="train":return x,"train"
    key,view=panel.split("_")
    core.ROOTS["fresh"]=ROOTS[key]
    return c/"new"/key/view,"fresh"


def virtual(x,rx,params):
    # No evaluation reference, gain, planned suffix or label enters these probes.
    n,m=params.shape[:2]
    flat=params.reshape(n*m,16)
    h=np.repeat(rx[:,:,0],m,axis=0)
    engine=pc.native(x)
    _,end,_=integrate(engine,initial(h),flat,h[:,None],np.zeros((n*m,1)))
    tick=np.arange(96)
    offset=np.stack([np.zeros(96),.071*(tick<25),-.071*(tick<25),
        .04*np.where(tick<31,1.,np.where(tick<62,-1.,0.)),
        -.04*np.where(tick<31,1.,np.where(tick<62,-1.,0.))])
    ref=h[:,0,None]
    plan=np.clip(ref[:,None]+offset[None],-.32,.32)
    _,_,y=integrate(engine,end[:,0],flat,plan,np.zeros((len(h),5)))
    cost=1000.*np.sqrt(((y-ref[:,None])**2).mean(-1))
    y=1000.*(y[:,1:,7::8]-y[:,:1,7::8])
    return y.reshape(n,m,-1),cost.reshape(n,m,5)


def proposals(x,b,rx,p,extra):
    n=len(p)
    u=np.ascontiguousarray(rx,dtype=float)
    more=[]
    for scale in (.8,1.25):
        q=extra.copy()
        q[...,4]=np.clip(q[...,4]*scale,.002,.012)
        q[...,15]=np.clip(q[...,15]/scale,.4,1.9)
        more.append(q)
    cand=np.ascontiguousarray(np.concatenate([p,pool(extra),*more],1),dtype=float)
    assert cand.shape==(n,32,16)
    err=np.empty((n,32,5));temp=np.empty((n,32,25))
    lib(b)(n,32,*(a.ctypes.data for a in (u,cand,err,temp)))
    contrast,cost=virtual(x,u,cand)
    assert np.isfinite(contrast).all() and np.isfinite(cost).all() and np.isfinite(err).all()
    # Change of ranking under common virtual actions; compare every pair of the five.
    j,k=np.triu_indices(5,1)
    rank=np.tanh((cost[:,:,j]-cost[:,:,k])/1.5)
    div=np.sqrt(np.mean((contrast[:,:,None]-contrast[:,None])**2,-1))
    dis=np.mean(np.abs(rank[:,:,None]-rank[:,None]),-1)
    energy=np.log1p(err[:,:,0])
    same=np.all(cand[:,:,None]==cand[:,None,:],axis=3)
    ans={}
    for name in ("fit","impact"):
        rows=np.arange(n)[:,None]
        sel=np.tile(np.arange(4),(n,1))
        s=energy.copy()
        s[:,:4]=np.inf
        for pos in range(4):
            # Both policies get identical 32 proposals and the same admissibility gate.
            novel=~same[rows,sel].any(1)
            ok=novel & (s<=s.min(1,keepdims=True)+.22)
            ok=np.where(ok.any(1,keepdims=True),ok,s==s.min(1,keepdims=True))
            distance=(.095*np.log1p(div/1.5)+.16*dis)[rows,sel].min(1)
            priority=s-distance if name=="impact" and pos else s
            ix=np.where(ok,priority,np.inf).argmin(1)
            assert np.all(ix>=4)
            s[np.arange(n),ix]=np.inf
            sel=np.column_stack([sel,ix])
        chosen=sel[:,4:]
        bank=cand[rows,chosen]
        index=np.arange(n)[:,None,None]
        selected=dis[index,sel[:,:,None],sel[:,None,:]]
        diag=np.column_stack([energy[rows,chosen].mean(1),(chosen>=24).mean(1),
                        ((chosen>=8)&(chosen<24)).mean(1),selected.mean((1,2))])
        ans.update({name+"_extra":bank,name+"_errors":err[rows,sel],name+"_index":chosen,name+"_diag":diag})
    return ans


def tag(root,phase,panel,j):
    return dict(source=digest(root/phase/f"batch_{j:04d}.json"),bank=digest(root/"bank"/f"{phase}_{j:04d}.json"),
                     code=CODE,panel=panel,start=j)


def build(job):
    x,d,b,c,panel,j=job
    root,phase=location(x,c,panel)
    out=c/"cache"/f"{panel}_{j:04d}.npz"
    expected=tag(root,phase,panel,j)
    if out.with_suffix(".json").exists():
        assert json.loads(out.with_suffix(".json").read_text())==dict(tag=expected,sha=digest(out))
        return j
    a=batch(root,phase,j)
    pieces=[proposals(x,b,*(a[k][i:i+16] for k in ("rx","p","extra"))) for i in range(0,256,16)]
    records={k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    if panel=="train":
        for k in ("fit","impact"):
            raw=simulate(d,dict(a,extra=records[k+"_extra"],errors=records[k+"_errors"]),5)
            for field in ("hist","action","pilot"):records[k+"_"+field]=raw[field]
    np.savez_compressed(out,**records)
    store_json(out.with_suffix(".json"),dict(tag=expected,sha=digest(out)))
    print(panel,j,records["impact_diag"].mean(0),flush=True)
    return j


def read(x,c,panel,j):
    root,phase=location(x,c,panel)
    f=c/"cache"/f"{panel}_{j:04d}.npz"
    assert json.loads(f.with_suffix(".json").read_text())==dict(tag=tag(root,phase,panel,j),sha=digest(f))
    with np.load(f,allow_pickle=False) as z:return root,phase,batch(root,phase,j),{k:z[k] for k in z.files}


def test(x,b):
    a=batch(x,"train",0)
    u={k:a[k][:16].copy() for k in ("rx","p","extra")}
    z=proposals(x,b,**u)
    valid=u["rx"][:,:,4]==0
    for j in (1,2,5):u["rx"][:,:,j][~valid]=123.
    v=proposals(x,b,**u)
    for k in z:np.testing.assert_array_equal(z[k],v[k])
    for i in range(0,16,4):
        # Same known command for the four paired parameter variants.
        assert np.unique(u["rx"][i:i+4,:,0],axis=0).shape[0]==1
    print("PASS history-only proposal input isolation",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=5);p.add_argument("--phase",choices=["train","eval"],required=True)
    opt=p.parse_args()
    test(opt.x,opt.b)
    tasks=[(opt.x,opt.d,opt.b,opt.c,k,j) for k in (["train"] if opt.phase=="train" else PANELS)
           for j in range(0,1024 if k=="train" else 256,32)]
    with ProcessPoolExecutor(opt.jobs) as workers:
        assert list(workers.map(build,tasks))==[t[-1] for t in tasks]
    print("PASS",opt.phase,len(tasks))
