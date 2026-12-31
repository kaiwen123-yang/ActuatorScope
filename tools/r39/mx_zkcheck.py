"""Separate training and evaluation, derivative error by physical parent."""
from mx_zkfit import MODELS,SEEDS,FF,load,label,inputs,tensors,torch,data,setup
from mx_qyarena import GRID,key,legal,name,FORE
from qx_stats import export,compare,receipt
from mx_flow import Task,DIR,result,verify,dep
from pathlib import Path
import os,json,sys,numpy as np
CHANNELS=("force_N","current_A","shaft_Nm","command_mrad")
NAMES=(*CHANNELS,*("d"+q for q in CHANNELS),"peakI_A","peakT_Nm","cmd_specific_mrad","anti_F_N","anti_U_mrad")
def collect(r,i):
    z=[legal(r,t)for t in range(i,i+6)]
    d={k:np.concatenate([v[k]for v in z])for k in ("trace","hyp","obs","hidden")}
    h=d["hyp"].astype(int)
    return d["obs"][:,None],d["hidden"][:,None],h[:,None],d["trace"][np.arange(len(h)),h,None,:,5:]
@torch.no_grad()
def predict(nets,a,h,g,x):
    return np.mean([net(*tensors(inputs(a,h,g,x,s)))[0].cpu().numpy()for net,s in nets],0)
def bank(k,device="cuda"):
    return [(net.to(device),s)for net,s in (load(k,j)for j in SEEDS)]
def predictions(k,out):
    setup(48193)
    nets=bank(k)
    from kv_learn import arrays,intervals
    t=arrays("check","prefix",["obs","hidden","hyp","virtual"])
    v=predict(nets,t["obs"],t["hidden"],t["hyp"],intervals(t["virtual"])[...,5:,:])
    np.savez(out/"kv.npz",pred=v)
    for r,i in GRID:
        if i%6:continue
        v=predict(nets,*collect(r,i))
        assert np.isfinite(v).all()
        np.savez(out/(key(r,i)+".npz"),pred=v[:,0].reshape(6,3,8,39,49))
    result(dict(mode=k,kv=len(t["obs"]),qy=len(GRID)))
def scores(pred,y):
    # N x historical_model x future x action x time x component
    err=pred.astype(float)-y
    rms=lambda v:np.sqrt((v*v).mean(axis=tuple(range(1,v.ndim))))
    def channels(v):return [rms(v[...,sl])*m for sl,m in [(0,1.),(slice(3,9),1.),(slice(9,15),1.),(slice(43,49),1000.)]]
    delta=err[:,:,:,1:]-err[:,:,:,:1]
    mean=err.mean(3,keepdims=True)
    peaks=pred[...,31:43].max(-2)-y[...,31:43].max(-2)
    peaks=peaks[:,:,:,1:]-peaks[:,:,:,:1]
    contrast=delta[:,1:]-delta[:,:1]
    return np.stack([*channels(err),*channels(delta),rms(peaks[...,:6]),rms(peaks[...,6:]),
               rms((err-mean)[...,43:])*1000,rms(contrast[...,0]),rms(contrast[...,43:])*1000],-1)
def grade(out):
    # KV has two genuinely different mechanisms. QY has three historical models; no mechanism label.
    a,h,g,x,y,state=data("check")
    tags=["physical",*MODELS]
    r=np.stack([scores(v[:,:,None],y[:,:,None])for v in
                [x]+[np.load(dep(k)/"kv.npz")["pred"]for k in MODELS]],1)
    rows=[]
    for group,ix in (("all",np.arange(72)),("new",np.flatnonzero(np.arange(72)%4>=2))):
        for tag,v in zip(tags,r[ix].mean(0)):
            rows.append(dict(group=group,method=tag,n=len(ix),**dict(zip(NAMES,v))))
    export(out/"kv.csv",rows)
    rows=[];tags=["physical","coupled","returning",*MODELS];pieces=[]
    for r,i in GRID:
        if i%6:continue
        truth=[]
        for j in range(i,i+6):
            with np.load(verify(DIR/"qyarena"/name(r,j))/"truth.npz")as f:
                truth.append(np.concatenate((f["wave"],f["cmd"]),-1))
        y=np.stack(truth)[:,:,:,:6]
        with np.load(verify(DIR/"qyarena"/key(r,i))/"sealed.npz")as f:
            p=np.concatenate((f["wave"],f["command"]),-1)
        v=[p[:,:,FORE.index(t)]for t in tags[:3]]+[np.load(dep(k)/(key(r,i)+".npz"))["pred"]for k in MODELS]
        pieces.append(np.stack([scores(t[:,:,None,:6],y)[:,:-2]for t in v],1))
    values=np.concatenate(pieces)
    rows,pairs=compare(tags,values,NAMES[:-2],[("separate",k)for k in tags if k!="separate"])
    for t in rows:t["group"]=t["group"].replace("r31","r51").replace("r32","r52")
    for t in rows:
        if t["method"]=="physical"and t["group"]=="all":assert abs(t["dcommand_mrad"]-.0265497581639323)<1.e-8
    export(out/"qy.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(roots=[4070051,4070052],kv=72,qy=144))
def plan():
    files=FF+receipt("zkfit")+("mx_qyarena.py","qx_stats.py")
    tasks={k:Task("mx_zkcheck.py",(k,),files=files,gpu=4000)for k in MODELS}
    tasks["grade"]=Task("mx_zkcheck.py",("grade",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="grade":grade(out)
    else:predictions(k,out)
