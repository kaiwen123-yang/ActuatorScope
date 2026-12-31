"""Measure incurred angular and motor costs only after both decision stages have been signed.
Every re-evaluation starts with the same pre-registered hard limits."""
from mx_wlissue import (F,ROLES,SPECS,KEYS,REPEAT,PRE,K,DIR,Task,dep,verify,result,export,Path,
   torch,np,blocks,which,observe,continuation,checksum,sys,json,os)
from mx_wiread import generated
from mx_wfgrade import parent_metrics
from mx_wlbase import ROOTS,COUNT,STEP
from we_bank import bank
from wf_sim import DENSE
GROUP={"all":np.arange(32),"primary":np.arange(8,32),"standard":np.arange(8,24),"extra":np.arange(8),
        "endpoints":np.arange(8,16),"interior":np.arange(16,24),"shift":np.arange(24,32)}
S=F+("mx_wfgrade.py","mx_wlgrade.py",DIR/"wlissue/summary/done.json")
def replay(r,j):
    p=verify(DIR/"wlissue"/which(r,j));u=verify(DIR/"wlprice"/which(r,j))
    d=dict(np.load(u/"plans.npz"))
    a=dict(np.load(p/"issued.npz"))
    meta=json.loads((p/"result.json").read_text())
    x=d["params"];pre=PRE[d["plans"]];z=a["answer"].astype(int)
    who=np.array([q[1]for q in SPECS])
    q=K[z,0]
    np.testing.assert_array_equal(q,K[a["initial"],0])
    # No command before the stop can be changed by newly arrived observations.
    late=continuation(x,pre[:,who],q,r,j)
    assert checksum(late)==meta["later"]
    world,e=generated(r,j,len(pre))
    obs,states,y=bank(x,pre,world,DENSE)
    h=obs[:,:,:,None]+torch.as_tensor(e[:,None],device="cuda")
    assert checksum(h)==meta["earlier"]
    assert torch.equal(late[...,:8],h[:,who])
    clock=np.arange(len(x))[:,None,None,None];ix=who[None,:,None,None]
    assert d["valid"][clock,ix,z].all()
    v=y.cpu().numpy()[clock,ix,np.arange(32)[None,None,:,None],z,:3]
    assert v.shape==(STEP,len(KEYS),32,REPEAT,3)and np.isfinite(v).all()
    return v,a["changed"]
def score(r,j,out):
    v,revised=replay(r,j)
    np.savez(out/"value.npz",y=v)
    result(dict(root=r,j=j,n=len(v),choices=int(np.prod(v.shape[:-1])),checks=2,branches=STEP*len(ROLES)*32*49))
def close(out):
    scores=[];log=[]
    for r,j in blocks():
        p=dep(which(r,j));d=json.loads((p/"result.json").read_text())
        assert d["root"]==r and d["j"]==j and d["n"]==STEP
        scores.append(np.load(p/"value.npz")["y"]);log.append(d)
    y=np.concatenate(scores);del scores
    n=len(y);assert n==2*COUNT
    reports=[];pairs=[];effects=[];numerics=[]
    comparisons=(("replan_A","original_A"),("replan_A","fallback_A"),("replan_A","dense_A"),
          ("replan_A","replan_D"),("replan_A","replan_Aphys"),("replan_A","replan_P"),
          ("replan_A","replan_Agru"),("replan_A","replan_Anodiff"),("replan_A","replan_Anc"),
          ("update_A","replan_A"),("update_A","update_Aphys"),("update_D","replan_D"),
          ("replan_A","replan_A0"),("replan_D","replan_D0"),("replan_D","fallback_D"))
    for group,I in GROUP.items():
        z=parent_metrics(y,I);diff=y[:,:,I]-y[:,:1,I]
        peak=(diff[...,2]>1.e-7).any((2,3));rms=(diff[...,1]>1.e-7).any((2,3))
        assert not z["joint"][:,0].any()and z["within"][:,0].all()
        for scope,index in (("all",slice(None)),("r31",slice(0,COUNT)),("r32",slice(COUNT,None))):
            for h,k in enumerate(KEYS):
                v={k0:q[index,h]for k0,q in z.items()}
                reports.append(dict(group=group,root=scope,method=k,n=len(v["joint"]),settings=len(I),repeats=REPEAT,
                       **{k0:int(x.sum())if x.dtype==bool else float(x.mean())for k0,x in v.items()},
                       peak_fail=int(peak[index,h].sum()),rms_fail=int(rms[index,h].sum()),
                       over1=int((v["min_mrad"]>1.).sum()),worst_peak_nm=diff[index,h,:,:,2].max()))
        for k,t in comparisons:
            for label in ("joint","within","gain_mrad","burden","over5"):
                q=z[label]
                g=q[:,KEYS.index(k)].astype(float)-q[:,KEYS.index(t)].astype(float)
                pairs.append(dict(group=group,method=k,ref=t,metric=label,n=len(g),delta=g.mean(),
                       higher=int((g>1.e-7).sum()),lower=int((g< -1.e-7).sum())))
                numerics.append(g)
        def gain(k):return z["gain_mrad"][:,KEYS.index(k)]
        D,A,D0,A0=map(gain,("replan_D","replan_A","replan_D0","replan_A0"))
        paid=D0-A0;extra=(A-A0)-(D-D0);v=A-D
        assert abs(extra-paid-v).max()<1.e-9
        effects.append(dict(group=group,n=n,direct=D.mean(),active=A.mean(),D0=D0.mean(),A0=A0.mean(),
           extra=extra.mean(),paid=paid.mean(),value=v.mean(),positive=int((v>1.e-7).sum()),negative=int((v< -1.e-7).sum())))
    mat=np.stack(numerics,1)/n;draws=[];rng=np.random.default_rng(63375)
    for _ in range(32):
        w=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for g in ROOTS])
        draws.append(w@mat)
    for key,(lo,hi)in zip(pairs,np.quantile(np.vstack(draws),[.025,.975],axis=0).T):
        key.update(low=lo,high=hi)
    for key,r in (("control",reports),("differences",pairs),("decomposition",effects)):
        export(out/(key+".csv"),r)
    result(dict(n=n,roots=ROOTS,settings=32,primary=24,bootstrap=16000,methods=len(KEYS),
       actions=sum(v["choices"]for v in log),branches=sum(v["branches"]for v in log),
       exact_checks=sum(v["checks"]for v in log),repeats=REPEAT))
def plan():
    q={which(r,j):Task("mx_wlgrade.py",(r,j),files=S+tuple(DIR/g/which(r,j)/"done.json"for g in
        ("wlprice","wlissue")),gpu=5200)for r,j in blocks()}
    q["summary"]=Task("mx_wlgrade.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:score(int(sys.argv[1]),int(sys.argv[2]),out)
