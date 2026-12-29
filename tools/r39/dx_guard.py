"""C3 dry run on several explicit actuator hypotheses. Forecasts only, no execution state."""
from dx_paced import *
GUARDFILES=PACEDFILES+("dx_guard.py",)
def scenario(d,geo,co,z,j,hard=False,sub=2,support="hinge",guard=1.):
    p=model_vector(geo,z,j,hard)
    initial=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P,sub=sub)
    snap=initial["snap"]
    B=basis(support)
    core=forecast_native(p,co[P:],next_law(d),1,48,snap,d["xyz"],B,sub=sub)
    A,b,t=problem(core["score"],core["J"],core["region"],guard=guard)
    return dict(p=p,snap=snap,score=core["score"],A=A,b=b,t=t,
                agreement=np.mean(((initial["obs"]-d["obs"][1:])/TOL)**2))

def joint_direction(cases,B):
    A=np.vstack([q["A"]for q in cases]);b=np.concatenate([q["b"]for q in cases])
    v,m=choose_directions(A,b,cases[0]["t"])
    return (B@v[0].reshape(8,6) if v else EMPTY.copy()),m

def approve(d,co,cases,steps=STRIDE,B=None,sub=2):
    if B is None:B=basis("hinge")
    v,margin=joint_direction(cases,B)
    count=0
    if np.any(v):
        for scale in steps:
            change=scale*v
            for w in cases:
                a=forecast_native(w["p"],co[P:],next_law(d,change),1,0,w["snap"],d["xyz"],sub=sub)
                count+=1
                if not admissible(a["score"]-w["score"]):break
            else:
                return change,margin,count
    return EMPTY.copy(),margin,count

def filter_options(d,geo,co,networks):
    common=filter_bank(d,co,geo,False)
    keys=encode(d,common)
    other=filter_bank(d,co,geo,True)
    vals=compact(other)
    models=dict(memory=(*decide(keys,"memory"),False),smooth=(*decide(keys,"smooth"),False),
                hard=(*decide(vals,"hard"),True))
    for k,W in networks.items():models[k]=(*decide(keys,k,W),False)
    return models,common,other

def reset_estimator(d,geo,co,networks):
    models,a,b=filter_options(d,geo,co,networks)
    cases={k:scenario(d,geo,co,*v)for k,v in models.items()}
    return models,cases,a,b

def option_paths(d,geo,co,models,cases,a):
    rows={k:approve(d,co,[v])for k,v in cases.items()}
    rows["two"]=approve(d,co,[cases["paired"],cases["hard"]])
    rows["three"]=approve(d,co,[cases[k]for k in ("paired","smooth","hard")])
    for tick,sub,key in ((12,1,"start12"),(13,1,"start13"),(14,1,"last1")):
        x=decide(compact(a[:tick-START+1]),"smooth")if tick<P else models["paired"][:2]
        v,mar,_=proposal_direction(d,geo,co,*x,False,sub=sub)
        u,_,_,cnt=vet(geo,co,d,*models["paired"],v,None)
        rows[key]=(u,mar,cnt)
    return rows

def inspect_actions(environment,models,proposals):
    data=response_views(*environment,np.stack([EMPTY]+[a[0]for a in proposals.values()]))
    return data
