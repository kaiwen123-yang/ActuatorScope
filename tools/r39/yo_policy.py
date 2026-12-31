"""Rotate direction costs into trajectory coordinates. Every method retains the identical constraints."""
from yh_policy import (direct,T,action,np,length,unit,mapping,risks,hard,backtrack,normalize,envs,recheck)
from yn_learn import inputs,models,predict
from mx_ynpredict import references
PRINCIPAL="blend"
RUN=("coarse","blend","error","mean","diagonal","reordered","size","common","unweighted",
     "fixed","atoms","off","low","high")
EXTRA=("match_blend","match_coarse","guard_blend","guard_coarse","zero")
POL=RUN+EXTRA
def nets():return {k:models(k)for k in ("joint","atoms","diagonal")}
def matrices(d,net):
    z=lambda k:d[k][None]
    f=inputs(z("h"),z("aux"),z("X"),z("K"),z("DG")[:,:,0],z("past"),z("scale"))
    q={k:predict(f,v)[0]for k,v in net.items()};q["scale"]=f["scale"][0]
    fixed=references(f,net["joint"][0][1]["mean"])
    q["mean"]=fixed["mean"][0];q["fixed"]=fixed["nominal"][0]
    return q
def gram(x):
    z=x.reshape(-1,48)
    return z.T@z
def norm(M):return M/max(np.trace(M),1.e-12)
def core(x,geo):
    g=x["joint_G"].astype(float)
    L,_=mapping(geo,x,np.pad(g,((0,0),(12,0))),kind="state",width=1.)
    L=L[12:,12:];Q=risks(x,L,"coarse")
    first=Q.mean(0,keepdims=True)
    fam=norm(gram(Q-first));total=norm(gram(Q));avg=norm(gram(first))
    return g,L,fam,total,avg
def transform(R,c):
    X=R/c["scale"][:,None]
    for k in ("joint","mean","atoms","diagonal","fixed"):
        Q=c[k]
        vals,U=np.linalg.eigh(.5*(Q+Q.T))
        assert vals.min()>-1.e-6
        M=(U*vals.clip(0.))@U.T
        yield k,norm(X.T@M@X)
def shapes(a,c):
    g,R,S,M,B=a
    w=dict(transform(R,c))
    h=w["joint"]
    index=np.random.default_rng(67422).permutation(48)
    shuffled=h[index][:,index]
    return dict(coarse=S,blend=.5*(S+h),error=h,mean=.5*(S+w["mean"]),diagonal=.5*(S+w["diagonal"]),
        reordered=.5*(S+shuffled),size=M,common=B,unweighted=np.zeros_like(S),
        fixed=.5*(S+w["fixed"]),atoms=.5*(S+w["atoms"]),off=.5*(S+norm(np.diag(np.diag(h)))),
        low=.8*S+.2*h,high=.2*S+.8*h)
def solve(a,x,Q):
    g,L,S,_,_=a
    H=np.eye(48)+144.*Q
    val,v=np.linalg.eigh(H)
    root=(v/np.sqrt(val))@v.T
    gap=float(abs(root.T@H@root-np.eye(48)).max())
    assert val.min()>.99999 and gap<1.e-7
    R=L@root
    A,d=hard(x,g,R,"coarse");rates=risks(x,R,"coarse")
    w,proof=action(A,d,rates,48.)
    y=R@w if w.any()and (A@w).max()< -1.e-10 else np.zeros(48)
    return y/max(abs(T@y).max(),1.e-12),np.r_[proof["valid"],gap,val[-1],proof.get("primal",0.)]
def guard(x,states,z):
    # Development-only safety ablation. Retain the old pass threshold; a smaller dose must pass screening again.
    v=x["X"][:,15:30];p=x["X"][:,31:43]
    s=np.sqrt((v[:,3:]**2).mean(0))
    base=np.r_[s,np.maximum(x["past"][1:],p.max(0))]
    values=np.concatenate((x["DG"],x["D"]))[:,6:,:]@z
    risk=float((np.maximum(0.,values)/(np.maximum(1.e-6,base)+1.e-9)).max())
    factor=min(1.,.02/max(1.e-10,risk))
    if factor==1. or not z.any():return z,factor,risk
    a=factor*z
    if not recheck(states,x["past"],(T@a).reshape(39,6))[0]:return a*0.,0.,risk
    return a,factor,risk
def moves(x,geo,v,c):
    a=core(x,geo);M=shapes(a,c);S=envs(v,x)
    q={};records=[];check=0.
    for k in RUN:
        d,stats=solve(a,x,M[k])
        if k in ("coarse","unweighted"):
            t,_=direct(x,geo,"coarse"if k=="coarse"else"unguarded")
            check=max(check,float(abs(d-t).max()))
        q[k],_=backtrack(S,x["past"],d);records.append(stats)
    pair,_=normalize(S,x["past"],[q["blend"],q["coarse"]])
    q.update(match_blend=pair[0],match_coarse=pair[1])
    extra=[]
    for k in ("blend","coarse"):
        z,t,r=guard(x,S,q[k]);q["guard_"+k]=z;extra.append([t,r])
    q["zero"]=np.zeros(48);alpha=np.stack([q[k]for k in POL])
    assert check<1.e-5 and abs(alpha@T.T).max()<=.00080001
    return dict(alpha=alpha,check=check,guards=extra,proof=np.stack(records))
def policy(x,A):
    d={}
    for j,k in enumerate(POL):
        a=A[:,j];q=(a@T.T).reshape(3,39,6)
        H=np.einsum("hlca,ha->hlc",x["joint_M"].astype(float),a)
        d[k]=(q,H,"full")
    return x["cmd"],x["raw"].astype(float),d
