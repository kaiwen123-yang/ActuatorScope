"""End-to-end training. Only development fitting histories, no response scores from other folds."""
from wj_learn import (S,KINDS,SEEDS,Joint,shared,training,tensors,start,verify,torch,np,nn,files,parts,DIR,unit)
from mx_flow import Task,result,dep
from pathlib import Path
from jx_state import setup
from qx_stats import export
import time,os,sys,json
STEPS=960
def key(k,j):return k+str(j)
def sources():
    return tuple(dict.fromkeys(S+("mx_wjfit.py",)+files("fit")+parts("fit")+
      tuple(start(k,j)/"done.json"for k in KINDS for j in SEEDS)))
def seed(k,j):
    p=verify(start(k,j));s=dict(np.load(p/"spec.npz"));net=Joint(k,s)
    net.B.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
    return net,s
def predict_one(m,v):
    with torch.no_grad():
        out,(x,e,A,d,R)=m(*v)
        a=(R@x[...,None]).squeeze(-1)
    return (a,out[2].flatten(0,1),x,e)
def check(m,data):
    v=tensors([z[:4]for z in data[:10]],"cpu")
    a=predict_one(m,v);u=[t.clone()for t in v]
    for t in u:t[:,1]*=.8
    b=predict_one(m,u)
    w=predict_one(m,tuple(t[:,:1].contiguous()for t in v))
    same=max(float(abs(p[::2]-q[::2]).max())for p,q in zip(a[:3],b[:3]))
    solo=max(float((abs(p[::2]-q)/(1.+abs(p[::2]))).max())for p,q in zip(a[:3],w[:3]))
    early=float(abs(a[0][:,:12]).max())
    assert same<1.e-5 and early==0. and np.isfinite(solo)
    return dict(sibling=same,forbidden=early,solo=solo)
def train(k,j,out=None,n=432,steps=STEPS):
    begin=time.perf_counter();setup(j)
    net,s=seed(k,j)
    data=training(shared(n),s)
    vals=tensors(data);net=net.cuda()
    head=[p for name,p in net.named_parameters()if not name.startswith("B.")]
    optimizer=torch.optim.AdamW([dict(params=net.B.parameters(),lr=.00008),dict(params=head,lr=.0012)],
                 weight_decay=.005,fused=True)
    idx=torch.as_tensor(np.random.default_rng(j).integers(0,n,size=(steps,12)),device="cuda")
    history=[];start_time=time.perf_counter()
    for step in range(steps):
        if step in (steps*2//3,steps*9//10):
            for g in optimizer.param_groups:g["lr"]*=.28
        optimizer.zero_grad(set_to_none=True)
        chosen=idx[step]
        loss,aux=net.loss(*(a[chosen]for a in vals));loss.backward()
        size=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        optimizer.step()
        history.append(torch.cat((loss.detach()[None],size.detach()[None],aux)))
        if (step+1)%240==0:print(k,j,step+1,float(loss.detach()),flush=True)
    log=torch.stack(history).cpu().numpy()
    assert np.isfinite(log).all()
    elapsed=time.perf_counter()-start_time
    net=net.cpu().eval()
    info=check(net,data)
    row=dict(mode=k,initialization=j,steps=steps,parents=n,batch=12,
        first=float(log[:min(20,steps//2),0].mean()),last=float(log[-min(20,steps//2):,0].mean()),
        prediction=log[-20:,2].mean().item(),decision=log[-20:,3].mean().item(),failures=int(np.round(log[:,4].sum()*24)),
        primal=log[:,5].max().item(),stationarity=log[:,6].max().item(),complementarity=log[:,7].max().item(),
        peak_mb=torch.cuda.max_memory_allocated()/1.e6,elapsed=elapsed,seconds=time.perf_counter()-begin,**info)
    if out is not None:
        torch.save(net.state_dict(),out/"model.pt")
        np.savez(out/"loss.npz",trace=log);result(row)
    return row
def load(k,device="cpu"):
    a=[]
    for j in SEEDS:
        p=verify(DIR/"wjfit"/key(k,j));s=dict(np.load(verify(start(k,j))/"spec.npz"))
        m=Joint(k,s);m.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
        a.append((m.eval().to(device),s))
    return a
def plan():
    f=sources()
    q={key(k,j):Task("mx_wjfit.py",(k,j),files=f,gpu=12500)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_wjfit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"training.csv",rows)
        result(dict(runs=len(rows),steps=sum(m["steps"]for m in rows),projections=sum(m["steps"]*24 for m in rows),
            invalid=sum(m["failures"]for m in rows),sibling=max(m["sibling"]for m in rows),
            solo=max(m["solo"]for m in rows),peak_mb=max(m["peak_mb"]for m in rows)))
    else:train(sys.argv[1],int(sys.argv[2]),out)
