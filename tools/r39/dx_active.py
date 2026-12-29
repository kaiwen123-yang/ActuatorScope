"""A: actual preparation cost versus the causal information in received pulse responses.
B and C: use the same action space to separate a second physical model from learned corrections.
"""
from mx_dxguard import *

VISIBLE=("natural","pulse","mute")
TRACK=("smooth","hard","paired","physics2","mixed2","mixed3","sensor2","early2")
DROP=slice(5,9) # received packets t250,300,350,400. Initial pose at array index zero.
ACTIVEFILES=GF+("mx_dxguard.py","mx_dxguard2.py","dx_active.py",DIR/"dxguard2/weights/done.json")

def masked(d,geo,co,hard):
    # The low-level mass estimator and issued register remain factual. Only high-level readings are dropped.
    z=np.zeros((3,67));packs=[]
    for t in range(START,P+1):
        pre=predictions(geo,co,d["u"][:t],z,hard)
        adjusted=[]
        for y,A,V,p,n in pre:
            idx=slice(4*12,8*12)
            G=A.copy();G[idx]=0.
            ref=y.copy();ref[4:8]=d["obs"][DROP]
            cov=np.linalg.solve(G.T@G+3*np.eye(len(p)),np.eye(len(p)))
            adjusted.append((ref,G,cov,p,n))
        pack0=assimilation(d["obs"][1:t+1],adjusted)
        for row in pack0:
            np.testing.assert_array_equal(row["raw"][4:8],np.zeros((4,12)))
        z=np.stack([o["z"]for o in pack0]);packs.append(pack0)
    return packs

def options_a(d,geo,co,W,mute=False):
    observed=dict(d,obs=d["obs"].copy())
    if mute:
        # Past issued commands remain available. No high-level access to the withheld rows.
        observed["obs"][DROP]=observed["obs"][4]
        a=masked(observed,geo,co,False)
        b=masked(observed,geo,co,True)
    else:
        a=filter_bank(observed,co,geo,False)
        b=filter_bank(observed,co,geo,True)
    keys=encode(observed,a)
    models=dict(smooth=(*decide(keys,"smooth"),False),hard=(*decide(compact(b),"hard"),True))
    for k in ("paired","telemetry"):
        models[k]=(*decide(keys,k,W[k]),False)
    cases={k:scenario(observed,geo,co,*v)for k,v in models.items()}
    arms=dict(smooth=("smooth",),hard=("hard",),paired=("paired",),physics2=("smooth","hard"),
              mixed2=("paired","hard"),mixed3=("paired","smooth","hard"),sensor2=("telemetry","hard"))
    paths={k:approve(observed,co,[cases[r]for r in members])for k,members in arms.items()}
    # Stale directions come from both equation sets at 650. Re-evaluate their common direction at 700.
    prev=[]
    for u,hard in ((a,False),(b,True)):
        z,j=decide(compact(u[:-1]),"smooth")
        prev.append(scenario(observed,geo,co,z,j,hard,sub=1))
    direction,margin=joint_direction(prev,basis("hinge"))
    val=EMPTY.copy();cnt=0
    if np.any(direction):
        for step in STRIDE:
            c=step*direction
            for k in ("paired","hard"):
                w=cases[k]
                t=forecast_native(w["p"],co[P:],next_law(observed,c),1,0,w["snap"],observed["xyz"])
                cnt+=1
                if not admissible(t["score"]-w["score"]):break
            else:
                val=c;break
    paths["early2"]=val,margin,cnt
    assert tuple(paths)==TRACK
    return dict(action=np.stack([v[0]for v in paths.values()]),margin=np.array([v[1]for v in paths.values()]),
                mode=np.array([v[1]for v in models.values()]),theta=np.stack([v[0]for v in models.values()]),
                score=np.stack([keys["objective"][-1],compact(b)["objective"][-1]]))

def check_mute(seed,i,weights):
    d,*_=prefix9(seed,i,"play",1)
    g=Geometry(d["q"]);co=compile_geo(d)
    v=options_a(d,g,co,weights,True)
    changed=dict(d,obs=d["obs"].copy())
    changed["obs"][DROP]+=np.random.default_rng([seed,i]).normal(size=(4,12))
    a=options_a(changed,g,co,weights,True)
    for k,t in a.items():np.testing.assert_array_equal(v[k],t)
    return float(abs(a["action"]).max())
