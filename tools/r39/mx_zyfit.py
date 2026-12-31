"""Train a causally revisable direction on the measured feedback response teacher."""
from zy_train import *
from mx_flow import result,Task
from zs_basis import basis
import json,os,sys,time
from pathlib import Path
MODES=("closed","static","read_only","nocross","equal","recurrent")
INIT=(55201,55202,55203)
STEPS=2000
FF=YFILES+("mx_zyfit.py",)
def label(k,j):return k+str(j)
@torch.no_grad()
def check(net,x,f,obs,s):
    h=tensors([a[:2]for a in x],"cpu")
    v=net(*h)[0]
    # Changing a packet after the j-th irrevocable decision cannot affect any coefficient already fixed.
    bad=[]
    for j,t in enumerate(CLOCKS[:-1]):
        pert=[z.clone()for z in h]
        pert[-1][:,:,:,t-24+1:]+=.09
        u=net(*pert)[0]
        bad.append(float(abs(u[...,:18+j*6]-v[...,:18+j*6]).max()))
    extra=[a.clone()for a in h]
    extra[-1][:,:,1]+=.07
    noise=float(abs(net(*extra)[0][:,:,0]-v[:,:,0]).max())
    subset=[a.clone()for a in h]
    for z in subset:z[:,1]+=.05
    branch=float(abs(net(*subset)[0][:,0]-v[:,0]).max())
    seqerr=0.
    for i in (0,1):
        for j in (0,1):
            state=None;increment=[]
            ctx=tensors([a[i:i+1,:1]for a in x[:5]],"cpu")
            value,jac,active,last=net.initial_plan(*ctx);state=last[0][None].contiguous()
            for k,z in enumerate(obs[i,0,j]):
                raw=obs[i,0,j,0]if net.mode=="static"else z
                m=torch.as_tensor(standard(raw,s["m0"],s["m1"]))
                zt,state=net.track(net.sensors(m[None,None]),state)
                at=np.flatnonzero(CLOCKS==k+24)
                if not len(at):continue
                d=slice(12+6*int(at[0]),18+6*int(at[0]))
                a=net.update(zt,value[:,:,d],jac[:,:,:,d],active[0])[0][0,0]
                increment.append(a.numpy())
            seqerr=max(seqerr,float(abs(v[i,0,j,12:].numpy()-np.concatenate(increment)).max()))
    assert max(noise,branch,*bad)<1.e-5 and seqerr<1.e-5
    return dict(future=max(bad),independent=noise,mechanism=branch,stream=seqerr)
def train(k,j,out):
    start=time.perf_counter();setup(j)
    f,y,t=read("fit",k=="equal");s=specification(f,y);x=encode(f,y,s)
    m=Feedback(k)
    z=optimize(m,(*x,*t),STEPS,24,j)
    m.cpu().eval();tests=check(m,x,f,y,s)
    torch.save(m.state_dict(),out/"net.pt")
    save(out/"scale.npz",**s);save(out/"trace.npz",loss=z)
    result(dict(seed=j,method=k,steps=len(z),parents=len(y),**tests,final=float(z[-40:,0].mean()),
           memory_mb=torch.cuda.max_memory_allocated()/1.e6,elapsed=time.perf_counter()-start))
def load(k,device="cpu"):
    group=[]
    for j in INIT:
        p=verify(DIR/"zyfit"/label(k,j));s=dict(np.load(p/"scale.npz"))
        m=Feedback(k)
        m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        group.append((m.to(device).eval(),s))
    return group
def plan():
    req=FF+sources("fit")
    return {label(k,j):Task("mx_zyfit.py",(k,j),files=req,gpu=8700)for j in INIT for k in MODES}
if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
