"""Packet-clock observer. No future measurements. Re-linearize each candidate history once
per measurement from the load dwell to the first decision, caching the NEXT innovation.
"""
from dx_fast import *

OBSFILES=FASTFILES+("dx_online.py",)
NMODES=len(MODES)
START=10
UPDATE_STEPS=P-START+1
TOL=np.repeat([.00018,.018],6)

def factor(y0,jac,z,dim,t):
    # One linearization. All derivatives are in standardized physical coordinates.
    a=(jac[:t,:,:dim]/TOL[:,None]).reshape(-1,dim)
    H=a.T@a+3.*np.eye(dim)
    V=np.linalg.solve(H,np.eye(dim))
    return y0[:t],a,V,z[:dim].copy(),t

def prepare_stage(geo,co,plan,z,j,t,refresh):
    par=params(geo.q0,z,j,geo)
    out=simulate(par,co[:t],plan[:t],t,sens=56,refresh=refresh)
    # Only the registered family of parameters is active in each candidate.
    return factor(out["obs"],out["H"]*STEP_COLS,z,SIZE[j],t)

def prepare_all(geo,co,plan,z,t,refresh=5):
    assert len(plan)>=t and t<=P
    return [prepare_stage(geo,co,plan,z[j],j,t,refresh)for j in range(NMODES)]

def assimilate(measured,prior,detail=False):
    # Recompute a regularized history objective. Never multiply a reused likelihood twice.
    updated=np.zeros((4,49));bad=np.empty(4)
    evidence=np.zeros((4,49,4));tail=np.zeros((4,2,12))
    resid=np.zeros((4,P,12))
    for j,(y0,A,V,theta,t)in enumerate(prior):
        n=len(theta)
        assert measured.shape==y0.shape==(t,12)
        r=((measured-y0)/TOL).ravel()
        h=A.T@r
        delta=V@(h-3.*theta)
        z=np.clip(theta+delta,-1.,1.)
        error=r-A@(z-theta)
        updated[j,:n]=z
        bad[j]=error@error+3.*(z@z)+.50*n
        tail[j,0]=r[-12:]
        tail[j,1]=error[-12:]
        if detail:
            resid[j,:t]=error.reshape(t,12)
            evidence[j,:n,0]=np.sqrt(np.maximum(np.diag(V),0.))
            evidence[j,:n,1]=delta
            evidence[j,:n,2]=np.log1p(np.linalg.norm(A,axis=0))
            evidence[j,:n,3]=(z-theta)
    return updated,bad,tail,resid,evidence

def initial(d,co,geo,refresh=5):
    u=d["u"][:START]
    # Known protocol for [0,500) with no feedback-dependent commands.
    return prepare_all(geo,co,schedule_open(u),np.zeros((4,49)),START,refresh)

def stream(d,co=None,geo=None,refresh=5):
    if co is None:co=compile_geo(d)
    if geo is None:geo=Geometry(d["q"])
    state=initial(d,co,geo,refresh)
    record=[]
    plan=schedule_open(d["u"][:P])
    for t in range(START,P+1):
        pack=assimilate(d["obs"][1:t+1],state,t==P)
        record.append(pack)
        if t<P:state=prepare_all(geo,co,plan[:t+1],pack[0],t+1,refresh)
    return collect(record)

def collect(record):
    return dict(codes=np.stack([z[0]for z in record]),score=np.stack([z[1]for z in record]),
                tail=np.stack([z[2]for z in record]),res=record[-1][3],ev=record[-1][4])

def best_fit(pack):
    j=int(pack["score"][-1].argmin())
    return pack["codes"][-1,j].copy(),j

def branch(d,co,z,mode,geo=None,refresh=5):
    if geo is None:geo=Geometry(d["q"])
    p=params(d["q"],z,mode,geo)
    a=simulate(p,co[:P],schedule_open(d["u"][:P]),P,refresh=refresh)
    return p,a["snap"],a["obs"]
