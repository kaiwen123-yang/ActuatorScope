"""Replay a legal 2x2 intervention on access by the continuation generator and the ranker."""
from mx_tadexec import FILES,DIR,Task,tag,verify,dep,result,export,Path,np,json,os,sys,POP,SPEC,NAMES,DECISIONS
from mx_flow import TOP
from tc_score import paired
from tm_program import masks
def plan():
    f=FILES+("mx_tfx.py","mx_tadexec.py","mx_tadpick.py","mx_tac.py","tab_value.py","tac_policy.py",
             TOP/"experiments/r39/tfx_plan.md",DIR/"tadexec/summary/done.json",
             *(DIR/g/tag(r,i)/"done.json" for g in ("tadpick","tadexec") for r,i in POP))
    return {"summary":Task("mx_tfx.py",files=f)}
def cases(r,i):
    t=tag(r,i)
    with np.load(verify(DIR/"tadexec"/t)/"outcomes.npz")as f:v=f["all"];a=f["deployed"]
    with np.load(verify(DIR/"tadpick"/t)/"choice.npz")as f:m=f["index"];price=f["score"]
    grid=v[:,:30].reshape(len(SPEC),3,2,5,56)
    x=grid[:,0]
    y=[];acts=[];scores=[]
    for k in ("natural_mask","natural"):
        j=DECISIONS.index(k)
        assert not m[:,j,0].any() and (m[:,j,1]==len(acts)).all()
        q=m[:,j,2]
        b=price[:,j,:]
        assert np.array_equal(q,b.argmax(-1))
        np.testing.assert_array_equal(x[np.arange(len(SPEC)),len(acts),q],a[:,NAMES.index(k)])
        acts.append(q);scores.append(b)
    for generator in (0,1):
        for q in acts:
            y.append(x[np.arange(len(SPEC)),generator,q])
    return x,np.stack(y,1),np.stack(acts,1),np.stack(scores,1)
def analyze(x,y,acts,scores,pop=POP):
    n=len(pop);idx=np.arange(n);r=np.array(pop)[:,0]
    b=x[:,:,0,0];m=masks(y,b[:,:,None])
    assert np.array_equal(b,x[:,:,1,0])
    d={k:(v.any(1)if k in ("high","rejected")else v.all(1)).astype(float) for k,v in m.items()}
    d.update(window_gain_mm=(b[:,:,None,1]-y[...,1]).mean(1))
    # Utility is scored per cell, while full is the all-conditions endpoint.
    u=m["full"]+.08*m["task"]-.55*m["high"]+.04*np.tanh((b[:,:,None,1]-y[...,1])/.1)
    d["utility"]=u.mean(1)
    cells=[];effects=[]
    for j,k in enumerate(("neither","ranker_only","generator_only","both")):
        cells.append(dict(method=k,n=n,**{c:(float(h[:,j].mean()) if c in ("utility","window_gain_mm") else int(h[:,j].sum())) for c,h in d.items()}))
    for name,z in d.items():
        a,b1,c,d1=z.T
        main=d1-a;gen=c-a;rank=b1-a;ix=d1-b1-c+a
        assert abs(main-gen-rank-ix).max()<1.e-10
        for term,v in (("total",main),("generator_off_rank",gen),("rank_off_generator",rank),
                       ("interaction",ix),("generator_on_rank",d1-b1),("rank_on_generator",d1-c),
                       ("generator_average",gen+.5*ix),("rank_average",rank+.5*ix)):
            assert np.isfinite(v).all()
            effects.append(dict(outcome=name,term=term,count_diff=float(v.sum()),**paired(v,idx,r,False)))
    # Dominance and value of information for this exact finite legal action bank.
    rules=[];details=[]
    for j,label in enumerate(("masked","observed")):
        q=x[:,:,j]
        hit=masks(q,q[:,:,:1])
        real=hit["full"]+.08*hit["task"]-.55*hit["high"]+.04*np.tanh((q[:,:,:1,1]-q[...,1])/.1)
        forecast=scores[:,:,j].astype(float);picked=acts[:,:,j]
        take=lambda Q,act:np.take_along_axis(Q,act[...,None],-1)[...,0]
        best=real.argmax(2)
        regret=take(real,best)-take(real,picked)
        err=abs(real-forecast)
        bound=take(err,best)+take(err,picked)
        assert np.min(regret)>-1.e-10 and np.max(regret-bound)<1.e-6
        order=np.sort(real,axis=2);safe=order[:,:,-1]-order[:,:,-2]>2.*err.max(2)
        assert not np.any(safe&(regret>1.e-7))
        ok=hit["full"]
        fixed=ok.all(1).any(1)
        sign=ok.reshape(n,2,4,5).all(2).any(-1).all(1)
        flexible=ok.any(-1).all(1)
        actual=take(ok,picked).all(1)
        assert (fixed<=sign).all() and (sign<=flexible).all()and(actual<=flexible).all()
        nbest=real.mean(1).max(-1)
        hbest=real.reshape(n,2,4,5).mean(2).max(-1).mean(-1)
        per=real.max(-1).mean(1)
        used=take(real,picked).mean(1)
        rules.append(dict(orientation=label,n=n,cells=int(np.prod(regret.shape)),full=int(actual.sum()),
             fixed=int(fixed.sum()),split_gain=int(sign.sum()),per_cell=int(flexible.sum()),
             split_extra=int((sign&~fixed).sum()),residual_extra=int((flexible&~sign).sum()),
             choice_utility=used.mean(),fixed_utility=nbest.mean(),gain_utility=hbest.mean(),upper=per.mean(),
             regret=regret.mean(),error_bound=bound.mean(),max_excess=np.max(regret-bound),
             gap_certified=int(safe.sum()),correct=int((regret<1.e-7).sum()),
             opportunities=int(ok.any(2).sum()),lost=int((ok.any(2)&~take(ok,picked)).sum())))
        for l,(root,i)in enumerate(pop):
            details.append(dict(root=root,parent=i,orientation=label,full=int(actual[l]),fixed=int(fixed[l]),
                split=int(sign[l]),best=int(flexible[l]),regret=regret[l].mean(),
                bound=bound[l].mean(),chosen=used[l],any=per[l]))
    return dict(cells=cells,effects=effects,opportunity=rules,parents=details)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    q=[cases(r,i)for r,i in POP]
    x,y,c,p=map(np.stack,zip(*q))
    rows=analyze(x,y,c,p)
    for k,v in rows.items():export(out/(k+".csv"),v)
    result(dict(n=len(x),conditions=len(x)*8,moved=int((c[...,0]!=c[...,1]).sum()),episodes=0))
