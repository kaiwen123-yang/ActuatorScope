"""Unprivileged action design. Inputs end at 950 ms. Selection is deferred until 1200 ms."""
from jx_control import FD_RATIOS,HYPOTHESES,qualifies,stack_mn,replay_horizon,offer
from jx_transfer import observe_cut,featurize
from jx_response import JG_FILES,HEADS,materialize,transform_data,SENS_SEEDS,DIR,verify
from mx_jxlearn import nid
import numpy as np
from time import perf_counter

P_FILES=JG_FILES+("mx_jxlearn.py","jx_project.py",DIR/"jxlearn/summary/done.json")
CONFIGS=(("nominal",0.,False),("row",.25,False),("row",.5,False),("row",1.,False),
         ("conditioned",.5,False),("conditioned",1.,False),("direct",1.,False),
         ("row",.5,True),("conditioned",.5,True))
LABELS=("model","row25","row50","row100","context50","context100","direct100","dual_row","dual_context")

def read_heads():
    packets={}
    for k in HEADS:
        packets[k]=[]
        for s in SENS_SEEDS:
            p=verify(DIR/"jxlearn"/nid(k,s))
            packets[k].append(tuple(dict(np.load(p/(file+".npz")))for file in ("stats","weights")))
    return packets

def averaged(d,k,packets):
    a={key:v[None]for key,v in d.items()}
    e=np.mean([materialize(weights,transform_data(a,stats),k)[0]*stats["s"][:,None]
                for stats,weights in packets[k]],0)
    assert e.shape==(3,30,48)and np.isfinite(e).all()
    return e

def search(info,delta,dual=False):
    # delta is expressed in native outcome units per *physical* coefficient.
    g=[z["G"]for z in info]
    from jx_control import motion_scales
    col=motion_scales(dict(y=info[0]["output"]))
    gradient=[a+b for a,b in zip(g,delta)]
    v=stack_mn(gradient+g if dual else gradient,col)
    direction=info[0]["estimate"]["basis"]@v.reshape(8,6)
    best=0.;factor=0.;answer=np.zeros_like(direction)
    if abs(direction).max()>1.e-10:
        for step in FD_RATIOS:
            lower=np.inf
            for z,error in zip(info,delta):
                y=replay_horizon(z["estimate"],step*direction)["y"]
                if dual and not qualifies(y,z["output"]):break
                y[:30]+=step*(error@v)
                if not qualifies(y,z["output"]):break
                lower=min(lower,float(z["output"][1]-y[1]))
            else:
                if lower>best:best=lower;factor=step;answer=step*direction
    assert np.isfinite(answer).all()and not answer[:5].any()
    return answer,np.array([abs(direction).max(),best,factor])

def project(origin,ctx,models,packets,hyp,parity=False):
    d,info=featurize(origin,ctx,models,hyp)
    t=perf_counter()
    old=d["slope"]
    active=np.linalg.norm(old,axis=-1)>1.e-10
    extras={"nominal":np.zeros_like(old)}
    for k in HEADS:
        extra=averaged(d,k,packets)-old
        extra[~active]=0.
        extras[k]=extra/d["column"]
    head_ms=1000.*(perf_counter()-t)
    moves=[];signals=[]
    for k,a,dual in CONFIGS:
        m,s=search(info,a*extras[k],dual)
        moves.append(m);signals.append(s)
    if parity:
        old_plan=offer([q["estimate"]for q in info],("stack",))[0]["stack"]
        np.testing.assert_array_equal(moves[0],old_plan)
    return np.stack(moves),np.stack(signals),head_ms
