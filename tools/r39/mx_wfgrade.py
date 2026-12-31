"""Causal frozen-policy evaluation in the denser actuator simulator."""
import json,os,sys,numpy as np,torch
from pathlib import Path
from mx_wfread import RF,KEYS,METHODS,SLOT,DIR,STEP,N,ROOTS,REPEAT,COUNT,verify,Task,result,dep,nodes,code,PRE,checksum,export
from wf_sim import PANELS,truth
F=RF+("mx_wfgrade.py",DIR/"wfread/summary/done.json")
def relabel(d,r,j):
    x=d["params"];pre=PRE[d["plans"]]
    h,target,value=truth(r,j,x,pre)
    return checksum(h),target.cpu().numpy(),value.cpu().numpy()
def events(d,t,y):
    cols=np.arange(len(d["params"]))[:,None,None]
    which=np.arange(COUNT)[None,:,None]
    cost=[];squares=[]
    for i,(_,a,head)in enumerate(METHODS):
        q=d["tail"][:,i].astype(int)
        assert d["eligible"][cols,a,q].all()
        v=y[cols,a,which,q,:3]
        error=d["est"][:,i]-t[:,a,:,None]
        assert v.shape==(len(q),COUNT,REPEAT,3)and error.shape==(*q.shape,8)
        cost.append(v);squares.append((error*error).mean(-2))
    return np.stack(cost,1),np.stack(squares,1)
def run(r,j,out):
    p=verify(DIR/"wfread"/code(r,j))
    d=dict(np.load(p/"decisions.npz"))
    sig,t,y=relabel(d,r,j)
    assert sig==json.loads((p/"result.json").read_text())["digest"]
    a,b=events(d,t,y)
    assert np.isfinite(a).all()and np.isfinite(b).all()
    np.savez(out/"actual.npz",score=a,states=b)
    result(dict(n=STEP,r=r,j=j,decisions=int(d["tail"].size),
        branches=STEP*len(SLOT)*COUNT*49,observations=STEP*len(SLOT)*COUNT,
        replay=True,draws=REPEAT))
def parent_metrics(data,part):
    # Work separately on every scenario and noise draw before applying any mean or all-pass rule.
    y=data[:,:,part];b=y[:,:1];d=b-y
    gain=d[...,0]>1.e-7
    burden=(d[...,1:]< -1.e-7).any(-1)
    worse=d[...,0]< -1.e-7
    high=(y[...,1:]>1.05*b[...,1:]+1.e-7).any(-1)
    full=gain&~burden;slack=~worse&~burden
    allf=lambda z:z.all((2,3))
    anyf=lambda z:z.any((2,3))
    return dict(joint=allf(full),within=allf(slack),track=allf(gain),burden=anyf(burden),over5=anyf(high),
          no_worse=allf(~worse),rate=full.mean((2,3)),loss_mrad=y[...,0].mean((2,3)),
          gain_mrad=d[...,0].mean((2,3)),min_mrad=d[...,0].min((2,3)),rms_gain=d[...,1].mean((2,3)),
          peak_gain=d[...,2].mean((2,3)))
def combine(out):
    # Read only the amount needed for each group. Predictions are already signed.
    score=[];state=[];traces=[]
    for r,j in nodes():
        p=dep(code(r,j));traces.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"actual.npz")as f:score.append(f["score"]);state.append(f["states"])
    y=np.concatenate(score);err=np.concatenate(state);del score,state
    assert y.shape==(2*N,len(KEYS),COUNT,REPEAT,3)
    assert err.shape==(2*N,len(KEYS),COUNT,8)
    rows=[];scores=[];prices=[];spec=[];vectors=[]
    axes=(("active","direct"),("active","active_physics"),("active","nodiff"),("active","nocross"),
          ("active","recurrent"),("active","raw"),("active","physics"),("active","pair_active"),
          ("active","buffer_active"),("direct","direct_physics"),("physics","direct_physics"),
          ("pair_active","pair_direct"),("buffer_active","buffer_direct"),("buffer_physics","buffer_direct_physics"))
    pairs=(("active","direct","active_blind","direct_blind"),("physics","direct_physics","physics_blind","direct_blind"))
    for name,part in PANELS.items():
        s=parent_metrics(y,part);truth=np.sqrt(err[:,:,part].mean(2))
        assert not s["joint"][:,0].any()and s["within"][:,0].all()
        for z,(a,b)in enumerate(axes):
            i,j=KEYS.index(a),KEYS.index(b)
            for label in ("joint","gain_mrad","burden","over5"):
                u=s[label][:,i].astype(float)-s[label][:,j].astype(float)
                spec.append(dict(group=name,method=a,reference=b,metric=label,n=len(u),value=u.mean(),
                     higher=int((u>1.e-7).sum()),lower=int((u< -1.e-7).sum())))
                vectors.append(u)
        for a,b,c,d in pairs:
            val=lambda k:s["gain_mrad"][:,KEYS.index(k)]
            A,D,A0,D0=map(val,(a,b,c,d))
            net=A-D;more=A-A0-D+D0;cost=D0-A0
            assert max(abs(net-more+cost))<1.e-9
            prices.append(dict(group=name,method=a,n=len(A),A=A.mean(),D=D.mean(),A0=A0.mean(),D0=D0.mean(),
                extra=more.mean(),preparation=cost.mean(),net=net.mean(),won=int((net>1.e-7).sum()),
                lost=int((net< -1.e-7).sum()),min=net.min(),max=net.max()))
        for scope,sl in (("all",slice(None)),("r31",slice(0,N)),("r32",slice(N,2*N))):
            for h,key in enumerate(KEYS):
                a={k:v[sl,h]for k,v in s.items()}
                n=len(a["joint"]);r=dict(group=name,root=scope,method=key,n=n,conditions=len(part),repeat=REPEAT)
                rows.append(dict(**r,**{k:int(v.sum())if v.dtype==bool else float(v.mean())for k,v in a.items()}))
                state0=truth[sl,h].mean(0)
                scores.append(dict(**r,**dict(zip(("q4_rad","v4_rad_s","motor4_nm","drag4_nm","q5_rad","v5_rad_s",
                         "motor5_nm","drag5_nm"),state0))))
    mat=np.stack(vectors,1)/(2*N)
    rng=np.random.default_rng(62961);boot=[]
    for _ in range(32):
        w=np.hstack([rng.multinomial(N,np.full(N,1./N),size=500)for r in ROOTS]);boot.append(w@mat)
    for r,(lo,hi)in zip(spec,np.quantile(np.vstack(boot),[.025,.975],axis=0).T):r.update(lo=lo,hi=hi)
    for label,v in (("outcomes",rows),("states",scores),("price",prices),("pairs",spec)):
        export(out/(label+".csv"),v)
    result(dict(n=N*2,roots=ROOTS,methods=len(KEYS),decisions=sum(v["decisions"]for v in traces),
        score_branches=sum(v["branches"]for v in traces),prefixes=sum(v["observations"]for v in traces),
        digests=sum(v["replay"]for v in traces),samples=REPEAT,count=COUNT,bootstrap=16000))
def plan():
    jobs={code(r,j):Task("mx_wfgrade.py",(r,j),files=F+(DIR/"wfread"/code(r,j)/"done.json",),gpu=5000)for r,j in nodes()}
    jobs["summary"]=Task("mx_wfgrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":combine(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
