"""Joint multi-task training. Fit-only scalers and common training batches."""
from mx_tlroll import (FILES,TOP,groups,name,DIR,Task,verify,dep,result,export,Path,os,sys,json)
from tl_observer import VERSIONS,read,scales,Observer,np,torch,nn
import time,hashlib
SEEDS=(86701,86702,86703)
UPDATES=5700
BATCH=48
NAMES=("loss","state","future","interaction","classification","grad")
F=FILES+("mx_tlroll.py","tl_observer.py","mx_tlfit.py",TOP/"experiments/r39/tl_observer.md",
         DIR/"tlroll/summary/done.json")
def key(t,s):return t+str(s)
def seed(t):
    torch.set_num_threads(1);torch.manual_seed(t)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
def select(data,i,k):
    return [data[v][i,k].flatten(0,2)for v in ("x","prior","physics","y")]
def train(t,s,d,norm,out,steps=UPDATES):
    seed(s);start=time.monotonic()
    data={k:q.cuda()for k,q in d.items()}
    net=Observer(t,norm).cuda()
    generator=np.random.default_rng([s,86700]);ids=generator.integers(0,len(d["x"]),size=(steps,BATCH))
    assert BATCH%4==0
    kinds=np.broadcast_to(np.arange(BATCH)%4,ids.shape).copy()
    digest=hashlib.sha256(ids.tobytes()+kinds.tobytes()).hexdigest()
    choices=torch.as_tensor(ids,device="cuda")
    task=torch.as_tensor(kinds[0],device="cuda")
    full=task.repeat_interleave(6)
    index=torch.empty_like(choices[0])
    lr=torch.tensor(.0013,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.003,capturable=True,fused=True)
    def run():
        opt.zero_grad(set_to_none=True)
        loss,v=net.loss(*select(data,index,task),full)
        loss.backward()
        scale=nn.utils.clip_grad_norm_(net.parameters(),1.5,foreach=True)
        opt.step()
        return torch.cat((v,scale.detach()[None]))
    tr=torch.empty((steps,len(NAMES)),device="cuda")
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for j in range(steps):
            val=.00004+.5*(.0013-.00004)*(1.+np.cos(np.pi*j/steps))
            lr.fill_(float(val));index.copy_(choices[j])
            if j<6:tr[j].copy_(run());continue
            if j==6:
                with torch.cuda.graph(graph,stream=stream):row=run()
            graph.replay();tr[j].copy_(row)
    torch.cuda.current_stream().wait_stream(stream)
    val=tr.cpu().numpy();assert np.isfinite(val).all()
    counts={int(v["step"].item()) for v in opt.state.values()}
    assert counts=={steps}
    if out is not None:
        np.savez(out/"history.npz",trace=val)
        torch.save(net.cpu().state_dict(),out/"model.pt")
    return dict(method=t,seed=s,steps=steps,batch=BATCH,parents=len(ids[0]),training=len(d["x"]),
                params=sum(v.numel()for v in net.parameters()),peak_MB=torch.cuda.max_memory_allocated()/1.e6,
                seconds=time.monotonic()-start,index=digest,
                **dict(zip(NAMES,map(float,val[-min(100,steps):].mean(0)))))
def plan():
    f=F+tuple(DIR/"tlroll"/name(r,i)/"done.json"for r,i in groups("fit"))
    jobs={"normalize":Task("mx_tlfit.py",("normalize",),files=f)}
    jobs.update({key(t,s):Task("mx_tlfit.py",(t,s),("normalize",),files=f,gpu=12300)for s in SEEDS for t in VERSIONS})
    jobs["summary"]=Task("mx_tlfit.py",("summary",),tuple(jobs))
    return jobs
def receipt(k):return tuple(DIR/"tlfit"/key(k,s)/"done.json"for s in SEEDS)
def model(k,dev="cpu"):
    with np.load(verify(DIR/"tlfit/normalize")/"norm.npz")as v:sd=dict(v)
    nets=[]
    for p in receipt(k):
        net=Observer(k,sd);root=verify(p.parent)
        net.load_state_dict(torch.load(root/"model.pt",map_location="cpu",weights_only=True))
        nets.append(net.eval().to(dev).requires_grad_(False))
    return nets
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);t=sys.argv[1];seed(86700)
    if t=="normalize":
        values=read("fit");spec=scales(values)
        np.savez(out/"norm.npz",**{k:v.numpy()for k,v in spec.items()})
        result(dict(parents=len(values["x"]),episodes=len(values["x"])*24))
    elif t=="summary":
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for k in VERSIONS for s in SEEDS]
        assert len(set(z["index"]for z in rows))==3
        assert all(len({z["index"]for z in rows if z["seed"]==s})==1 for s in SEEDS)
        export(out/"runs.csv",rows)
        result(dict(models=len(rows),steps=sum(q["steps"]for q in rows),max_MB=max(q["peak_MB"]for q in rows)))
    else:
        with np.load(dep("normalize")/"norm.npz")as f:sc=dict(f)
        result(train(t,int(sys.argv[2]),read("fit"),sc,out))
