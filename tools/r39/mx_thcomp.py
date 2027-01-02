"""Axis-only signed intervention and a model-derived compensation scale. Exploration on observed 480."""
from mx_tcexec import (EFILES,DEV,DIR,asset,tag,read,verify,dep,Task,result,old,plans,KIND,T,METHODS,np,Path,os,sys,json,
                      play,weigh,load_control,control,export)
from tc_score import evaluate,save
from mx_flow import TOP
LAMBDA=(-.5,.5,1.,1.5,2.,3.)
NAMES=("hold","coarse","tiny","cut","reverse","half","up15","twice","triple","meter","meter_tiny","blind",
       "energy","learned")
TESTS=tuple((k,"coarse")for k in NAMES[3:])+(("meter_tiny","tiny"),)
F=EFILES+("mx_thcomp.py","mx_tcexec.py","mx_yhexec.py","tc_score.py",TOP/"experiments/r39/th_design.md",
    DIR/"tcfactor/summary/done.json",DIR/"tcexec/summary/done.json")
def scales(alpha):
    cap=abs(alpha@T.T).max(-1)
    height=abs((alpha@T.T).reshape(-1,39,6)[:,:,0]).max(1)
    coeff=np.minimum(np.array(LAMBDA)[None],(cap/np.maximum(height,1.e-12))[:,None])
    a=np.broadcast_to(alpha[:,None],(*coeff.shape,48)).copy()
    a[:,:,::6]*=coeff[:,:,None]
    assert (abs(a@T.T).max(-1)<=cap[:,None]+1.e-10).all()
    return a,coeff
def energy(d,z,net):
    # Two first-axis RMS and two peak outputs in each of three bias views.
    v=d["K"][:,:, [3,9,31,37], :].astype(float)
    if net:
        v[:,:,2:]=d["joint_J"][:,:,[1,7],:]
    a=np.einsum("ntca,nja->njtc",v,z)
    raw=d["X"][:,:,[3,9,31,37]]
    g=d["joint_z"][:,:,[3,9,31,37]].astype(float)
    past=d["past"][:,[1,7]][:,None,:]
    scores=[]
    for weight in ((.5,1.,1.5)if net else (0.,)):
        p=raw+(g-raw)*weight
        base=p[:,None,:,:2];shift=a[...,:2]
        delta=(shift*(2*base+shift)).mean(2)
        rms=delta/(base**2).mean(2).clip(1.e-8)
        m=np.maximum(past,p[:,None,:,2:].max(2))
        peak=(np.maximum(past,(p[:,None,:,2:]+a[...,2:]).max(2))-m)/m.clip(1.e-5)
        vector=np.concatenate((rms*.5,peak),2)
        scores.append(np.maximum(vector,0.).max(-1)+.10*vector.mean(-1))
    q=np.stack(scores).max(0)
    j=1+q[:,1:].argmin(-1)
    j=np.where(q[np.arange(len(j)),j]<q[:,2]-1.e-8,j,2)
    return j
def actions(d):
    primary=d["alpha"][:,0]
    z,c=scales(primary)
    u=dict(zip(NAMES[4:9],[z[:,j]for j in (0,1,3,4,5)]))
    u.update(meter=primary,meter_tiny=primary*.36,blind=primary)
    for k,net in (("energy",False),("learned",True)):
        q=energy(d,z,net);u[k]=z[np.arange(3),q]
    b={}
    for k,a in u.items():
        p,h,_=control({"joint_M":d["K"][:,:,49:]if k.startswith("meter")else d["joint_M"]},a)
        b[k]=p,h,("blind"if k=="blind"else "full")
    return (d["cmd"],d["raw"].astype(float),b),np.stack(list(u.values()),1)
def run(r,i):
    d=read(r,i)
    policy,alpha=actions(d)
    orig=old(r,i)
    a,info=play(r,i,load_control(["fuse"]),weigh(),policy,(orig["y"],orig["wire"]))
    with np.load(verify(DIR/"tcexec"/tag(r,i))/"path.npz")as t:
        base=np.concatenate((orig["y"][:,:,:1],t["y"][:,:,[0,1,2]]),2)
    score=np.concatenate((base,a["y"]),2).reshape(12,len(NAMES),40)
    assert np.isfinite(score).all()
    return dict(y=score,alpha=alpha,old=d["alpha"][:,0],errors=a["errors"]),info
def plan():
    p={tag(r,i):Task("mx_thcomp.py",(r,i),files=F+(asset(r,i),DIR/"tbref"/tag(r,i)/"done.json",
          DIR/"tcexec"/tag(r,i)/"done.json"))for r,i in DEV}
    p["summary"]=Task("mx_thcomp.py",("summary",),tuple(p));return p
def grade(out):
    y=[];a=[];b=[];info=[]
    for r,i in DEV:
        p=dep(tag(r,i))
        with np.load(p/"test.npz")as f:
            y.append(f["y"]);a.append(f["alpha"]);b.append(f["old"])
        info.append(json.loads((p/"result.json").read_text()))
    q=evaluate(np.stack(y),NAMES,DEV,TESTS,0);x=np.stack(a);p=np.stack(b)
    ids=np.abs(p[...,::6]).max(-1)>1.e-11
    base=(p[...,::6]**2).sum(-1)
    ratios=[];details=[]
    for j,k in enumerate(NAMES[4:]):
        scale=(p[...,::6]*x[:,:,j,::6]).sum(-1)/base.clip(1.e-24)
        if k=="meter_tiny":assert np.allclose(scale[ids],.36)
        for f in LAMBDA:
            ratios.append(dict(method=k,n=int(ids.sum()),scale=f,count=int((ids&(abs(scale-f)<1.e-8)).sum())))
        details.append(dict(method=k,parents=len(y),mean=float(scale[ids].mean()),same=int((ids&(abs(scale-1.)<1.e-8)).sum())))
    q.update(ratios=ratios,actions=details)
    save(out,q)
    result(dict(parents=len(y),calls=sum(z["calls"]for z in info),gap=max(z["lead"]for z in info),
        logical=sum(z["logical"] for z in info)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        q,b=run(*map(int,sys.argv[1:]))
        np.savez(out/"test.npz",**q);result(b)
