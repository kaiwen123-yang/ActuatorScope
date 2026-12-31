"""History-dependent trajectory coordinates and risk across operating points.
The controller reads a single prefix and no actual suffix or hold sequence."""
from yc_solve import (rays,envs,recheck,backtrack,normalize,T,active,unit,length,mapping,np,action)
from wa_solver import raw
from zk_solve import core
from zs_read import PEAK
REGULAR=("physics","joint","wide","joint_firm","joint_rough")
PROFILES=("robust","envelope","unguarded","smooth","coefficient","stress","anchor","peaks","hard_events","profile",
           "fixed_pose","small_budget","conservative","broad","coarse")
ALIGN=("match_phy","match_new","match_joint","match_prior","smaller")
MODES=(*REGULAR,*PROFILES,*ALIGN)
def peak_rows(x,k):
    if k=="analytic":z=x["X"][:,30:43];D=x["K"][:,30:43]
    else:z=x[k+"_z"][:,30:43];D=x[k+"_J"]
    score=np.maximum(x["past"],z.max(0))
    # Keep near-competitors as distinct potential maxima rather than averaging opposing slopes.
    numerator=np.maximum(.00045,.021*score)
    order=z[5:].argsort(0)[::-1][:3]+5
    out=np.zeros((3,30,48))
    for r,j in enumerate(order):
        gap=score-z[j,np.arange(13)]
        prob=np.exp(-np.maximum(gap,0.)/numerator)
        prob[prob<.06]=0.
        out[r,PEAK]=unit(D[j,np.arange(13)].astype(float),1.e-9)*prob[:,None]
    return out
def risks(x,R,method):
    base=x["DG"];d=x["D"]
    main="wide"if method=="broad"else "joint"
    voters=x[main+"_votes"].astype(float)
    if method=="stress":rates=d[3:]
    elif method=="anchor":rates=np.concatenate((d[:3],voters))
    elif method=="peaks":rates=voters
    elif method=="profile":rates=np.concatenate((d[3:],voters))
    elif method=="hard_events":rates=np.concatenate((d,x["strong_votes"]))
    else:rates=np.concatenate((d,voters))
    u=unit(rates@R,1.e-9)
    if method not in ("envelope","stress","anchor","profile","hard_events"):
        sets=[]
        for net in ("analytic",main,"event"):
            g=peak_rows(x,net);prob=length(g)
            sets.append(unit(g@R)*prob[...,None])
        u=np.concatenate((u,*sets))
    return u
def coordinates(R,Q,weight=.95):
    # Within-row variation only. Constant row directions do not alter the metric.
    mean=Q.mean(0,keepdims=True)
    v=(Q-mean).reshape(-1,48)
    G=v.T@v
    scale=48.*weight/max(float(G.trace()),1.e-12)
    H=np.eye(48)+scale*G
    val,vec=np.linalg.eigh(H)
    S=(vec/np.sqrt(val))@vec.T
    gap=float(abs(S.T@H@S-np.eye(48)).max());assert gap<1.e-7
    return R@S,gap,float(val.max()/val.min())
def hard(x,H,R,method):
    p=x["DG"]@R
    q=H@R
    A=[unit(z[active(z)])for z in p]
    u=unit(p.mean(0))
    if method!="stress":
        mask=active(q);mask[np.r_[4,5,18:30]]=False
        A.append(unit(q[mask]))
        u=.34*u+.66*unit(q)
    d=-.8*(.16*u[0]+.84*u[1])
    return np.concatenate(A),d
def direct(x,geo,method):
    if method in REGULAR:
        key=method.split("_")[0]
        q={k:x[key+"_"+k]for k in ("G","votes","prob")}if key!="physics"else None
        v,d=rays(geo,x,x["DG"],q,method)
        return v,np.r_[d,0.,1.,0.,0.]
    key="wide"if method=="broad"else "joint"
    H=x[key+"_G"].astype(float)
    if method=="stress":H=x["DG"].mean(0)
    if method=="hard_events":H=x["strong_G"].astype(float)
    shape="equal"if method=="fixed_pose"else "state"
    width=1.6 if method in ("smooth","envelope","profile","anchor","stress","hard_events","fixed_pose","peaks")else 1.
    R,ratio=mapping(geo,x,np.pad(H,((0,0),(12,0))),kind=shape,width=width)
    R=R[12:,12:];gap=0.;cond=1.
    Q=risks(x,R,method)
    if method not in ("unguarded","envelope","profile","anchor","stress","hard_events","peaks"):
        R,gap,cond=coordinates(R,Q,3. if method=="coarse"else .95)
        Q=risks(x,R,method)
    A,d=hard(x,H,R,method)
    weight=9. if method=="small_budget"else 180. if method=="conservative"else 48.
    if method=="coefficient":weight=0.
    w,cert=action(A,d,Q,weight)
    ok=bool(w.any()and (A@w).max()<-1.e-10)
    a=R@w if ok else np.zeros(48)
    a=a/max(abs(T@a).max(),1.e-12)
    return a,np.array([ok,cert["valid"],-(A@w).max(),ratio[2:].mean(),gap,cond,cert.get("primal",0.),cert.get("tight",0.)])
def strategy(t):
    if t in ("physics","stress","match_phy"):return "physics"
    if t in ("wide","broad"):return "wide"
    if t=="hard_events":return "event"
    return "joint"
def solve(v,x,geo):
    states=envs(v,x);past=x["past"];plans={};notes=[]
    for k in (*REGULAR,*PROFILES):
        a,meta=direct(x,geo,k)
        plans[k],f=backtrack(states,past,a);notes.append(np.r_[meta,f])
    for names,base in ((("match_phy","match_new"),("physics","robust")),(("match_joint","match_prior"),("robust","joint"))):
        aligned,_=normalize(states,past,[plans[q]for q in base])
        for key,a in zip(names,aligned):plans[key]=a
    w=plans["robust"]*.36
    if w.any()and not recheck(states,past,(T@w).reshape(39,6))[0]:w=plans["robust"]
    plans["smaller"]=w
    a=np.stack([plans[k]for k in MODES])
    assert np.isfinite(a).all()and abs(a@T.T).max()<=.000800001 and not (a@T.T)[:,:30].any()
    return dict(alpha=a,proof=np.stack(notes))
