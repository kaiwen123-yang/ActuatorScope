"""Signed predictions for 168 held development parents. Read legal files only before sealing each tensor."""
from mx_wyfit import (KINDS,SEEDS,rows,GROUP,DIR,N,read,F,os,sys,Path,json,np,load,torch,predict,encode,Task,dep,
        name,verify,setup,result,export)
import mx_ztfit as zt
MODES=(*KINDS,"classic","physics")
SPLITS=("cal","dev")
S=F+("mx_wypredict.py",DIR/"wyfit/summary/done.json",*tuple(DIR/"wyfit"/name(k,j)/"done.json"for k in KINDS for j in SEEDS),
     *tuple(DIR/"ztfit"/zt.name("coupled",j)/"done.json"for j in zt.SEEDS))
def files(k):
    x=tuple(DIR/"zsdata"/("p"+k+str(j))/"done.json"for j in range(0,GROUP[k][1],2))
    return x+tuple(DIR/p/t/"done.json"for p in ("ztbasis","ztpeaks","wykernel")for t in rows(k))
def legal(k):
    keys=("h","aux","past","scale","q","ref","corrected","base","response")
    inputs=[]
    for j in range(0,GROUP[k][1],2):
        with np.load(verify(DIR/"zsdata"/("p"+k+str(j)))/"legal.npz")as f:inputs.append({t:f[t]for t in keys})
    x={t:np.concatenate([d[t]for d in inputs])for t in keys}
    W=[];V=[]
    for t in rows(k):
        with np.load(verify(DIR/"ztbasis"/t)/"vectors.npz")as a,np.load(verify(DIR/"ztpeaks"/t)/"peaks.npz")as b:
            j=a["jac"];z=a["ref"];j[...,30:43,:]=b["jac"];z[...,30:43]=b["peak"]
            W.append(j);V.append(z)
    return dict(x,W=np.concatenate(W),integrated=np.concatenate(V))
def run(k,out):
    setup(64810)
    if k in KINDS:net=load(k,"cuda")
    if k=="classic":net=zt.load("coupled","cuda")
    errors=[];first=[];total=0
    for t in SPLITS:
        x=legal(t);d=encode(x);K=read(t)
        def solve(m,a,r):
            if k in KINDS:return predict(m,a,net,"cuda")
            if k=="classic":return zt.predict(m,net,"cuda",True)
            return dict(z=m["X"],W=m["W"],G=r[:,:,0])
        q=solve(d,K,x["response"])
        sub=solve({a:v[:3,:1].copy()for a,v in d.items()},K[:3,:1].copy(),x["response"][:3,:1])
        for field in ("z","W","G"):
            w=q[field][:3,:1];e=float((abs(w-sub[field])/(1.+abs(w))).max())
            errors.append(e)
        first.append(float(abs(q["z"][:,:,0,43:]-x["ref"][:,:,0,43:]).max()))
        total+=len(q["G"])
        np.savez(out/(t+".npz"),**{a:q[a]for a in ("z","W","G")})
    assert max(errors)<.001 and total==168,errors
    assert k not in KINDS or max(first)<1.e-6
    result(dict(name=k,n=total,other=max(errors),u25=max(first),memory=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    f=S+files("cal")+files("dev")
    q={k:Task("mx_wypredict.py",(k,),files=f,gpu=6500)for k in MODES}
    q["summary"]=Task("mx_wypredict.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(k)/"result.json").read_text())for k in MODES]
        export(out/"cross.csv",q);result(dict(n=168,methods=len(q),maxerr=max(t["other"]for t in q)))
    else:run(sys.argv[1],out)
