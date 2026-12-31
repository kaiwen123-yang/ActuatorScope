"""Dual-dose peak transfer. No outcome from any current control panel is used for fitting."""
from mx_ybfit import *
from yd_event import Event,STYLES
from mx_yameter import GROUP
from mx_ybpredict import block,SPLITS
SEEDS=(65811,65812,65813)
STEPS=2400
DF=F+("yd_event.py","mx_ydfit.py","mx_ybpredict.py")
def dose(n):
    labels=[]
    for j in range(0,n,4):
        with np.load(verify(DIR/"yaports"/key("fit",j))/"response.npz")as a:
            q=a["parts"].mean(2)[:,:,:,:,np.r_[4,18:30],:]
            v=np.stack((q[...,0]+q[...,1],q[...,0]-q[...,1]),-1).swapaxes(3,4)
            f=v/np.array([.00003,.0003])[None,None,:,None,None,None]
            assert f.shape==(4,2,2,13,48,2)and np.isfinite(f).all()
            labels.append(f.astype("f"))
    return np.concatenate(labels)
def train_event(k,j,out=None,n=432,steps=STEPS):
    setup(j);start=time.perf_counter();s,v,y=dataset("joint",n)
    net=Event(k,s);d=dose(n)
    # Recover the actual signed central slopes from the paired, one-sided labels, in identical units.
    err=abs(.5*(d[:,:,0,...,0]-d[:,:,0,...,1])-y[2][:,:,np.r_[4,18:30],:48])
    gap=float((err/(1.+abs(y[2][:,:,np.r_[4,18:30],:48]))).max());assert gap<1.e-4,gap
    log=optimize(net,(*v,*y,d),steps,12,j)
    assert np.isfinite(log).all() and log[:,0].max()<300.
    net.cpu().eval()
    r=dict(kind=k,seed=j,n=n,steps=steps,batch=12,start=float(log[:40,0].mean()),end=float(log[-40:,0].mean()),
      memory_mb=torch.cuda.max_memory_allocated()/1.e6,**check(net,v),seconds=time.perf_counter()-start,dose=gap)
    if out is not None:
        torch.save(net.state_dict(),out/"net.pt")
        save(out/"spec.npz",**s);save(out/"trace.npz",trace=log);result(r)
    return r
def load_event(kind,device="cpu",seeds=SEEDS):
    models=[]
    for seed in seeds:
        r=verify(DIR/"ydfit"/name(kind,seed));s=dict(np.load(r/"spec.npz"));net=Event(kind,s)
        net.load_state_dict(torch.load(r/"net.pt",map_location="cpu",weights_only=True))
        models.append((net.to(device).eval(),s))
    return models
def plan():
    f=DF+sources("fit")+tuple(DIR/"ybbank"/key(k,j)/"done.json"for k,j in blocks()if k=="fit")
    f+=tuple(DIR/"yaports"/key("fit",j)/"done.json"for j in range(0,432,4))
    q={name(k,j):Task("mx_ydfit.py",(k,j),files=f,gpu=13600)for j in SEEDS for k in STYLES}
    q["summary"]=Task("mx_ydfit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(name(k,j))/"result.json").read_text())for k in STYLES for j in SEEDS]
        export(out/"training.csv",a)
        result(dict(n=len(a),steps=sum(r["steps"]for r in a),labels=max(r["dose"]for r in a),
            superposition=max(r["linear_cost"]for r in a),peak_mb=max(r["memory_mb"]for r in a)))
    else:train_event(sys.argv[1],int(sys.argv[2]),out)
