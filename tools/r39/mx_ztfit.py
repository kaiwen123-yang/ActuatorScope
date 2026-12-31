"""Signed training for full local feedback responses and competing peak times."""
from zt_input import *
from zt_model import LocalMap
from kv_learn import tensors,save,optimize,setup,torch
from pathlib import Path
import time,os,sys
VARIANTS=("coupled","winner","frame","timing","nocross","noresponse","recurrent")
SEEDS=(52101,52102,52103)
STEPS=2200
FIT=TF+("zt_model.py","mx_ztfit.py")
def name(k,j):return k+str(j)
def checks(model,values):
    args=tensors([v[:2]for v in values],"cpu")
    with torch.no_grad():
        z=model(*args)
        switch=[v.clone()for v in args]
        for v in switch:v[:,1]*=-.25
        # Square sums are energies. Restore a nonnegative sum for the unrelated branch.
        switch[-1].abs_()
        def gap(a,b):return float(abs(a-b).max())
        other=max(gap(a[:,0],b[:,0])for a,b in zip(z,model(*switch)))
        time=[v.clone()for v in args]
        time[2][:,:,17:]+=.1;time[3][:,:,17:]+=.01;time[4][:,:,17:]+=.1
        early=max(gap(a[:,:,:17],b[:,:,:17])for a,b in zip(z[:2],model(*time)[:2]))
        lag=(basis().cumsum(0)==0.).repeat(6,axis=1)
        leak=float(abs(z[1].numpy().transpose(0,1,2,4,3)[:,:,lag]).max())
        probs=float(abs(z[-1].sum(-1)-1.).max())
    assert all(torch.isfinite(v).all()for v in z)
    assert max(other,early,leak,probs)<1.e-5,(other,early,leak,probs)
    return dict(other=other,early=early,leak=leak,prob=probs)
def training(k,j,out,steps=STEPS,num=432,keep=True):
    start=time.perf_counter();setup(j)
    d,t=timed_trace("fit",num,frame=k=="frame")
    x=encode(d);y=supervision(t);del d,t
    s=scales(x,y);v=design(x,s)
    model=LocalMap(k,s);log=optimize(model,(*v,*target(y)),steps,16,j)
    assert np.isfinite(log).all()and log[:,0].max()<100.
    model.cpu().eval()
    status=dict(kind=k,seed=j,n=num,steps=steps,loss=float(log[-40:,0].mean()),
             memory_mb=torch.cuda.max_memory_allocated()/1.e6,
             **checks(model,v),seconds=time.perf_counter()-start)
    if keep:
        torch.save(model.state_dict(),out/"net.pt")
        save(out/"spec.npz",**s);save(out/"trace.npz",trace=log)
        result(status)
    return model,s,status
def load(k,device="cpu"):
    q=[]
    for seed in SEEDS:
        root=verify(DIR/"ztfit"/name(k,seed))
        s=dict(np.load(root/"spec.npz"));net=LocalMap(k,s)
        net.load_state_dict(torch.load(root/"net.pt",map_location="cpu",weights_only=True))
        q.append((net.to(device).eval(),s))
    return q
@torch.no_grad()
def predict(x,models,device="cpu",keep_response=False,chunk=16):
    rows=[]
    for i in range(0,len(x["X"]),chunk):
        v={k:q[i:i+chunk]for k,q in x.items()}
        a=tensors(design(v,models[0][1]),device)
        stack=[m(*a)for m,s in models]
        out={}
        for j,f in enumerate(("z","W","G","sd","prob")):
            if not keep_response and f=="W":continue
            values=torch.stack([w[j]for w in stack])
            out[f]=values.mean(0).cpu().numpy()
            if f=="G":out["spread"]=values.std(0,unbiased=False).cpu().numpy()
        assert all(np.isfinite(t).all()for t in out.values())
        rows.append(out)
    return {k:np.concatenate([v[k]for v in rows])for k in rows[0]}
def plan():
    f=FIT+inputs_for("fit")
    return {name(k,j):Task("mx_ztfit.py",(k,j),files=f,gpu=14000)for j in SEEDS for k in VARIANTS}
if __name__=="__main__":training(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
