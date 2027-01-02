"""Exact batch matching with the same parent order and proposals in every variant."""
from td_twin import Twin,VARIANTS,tensor,target,order,torch,np,nn
from td_data import stats,dataset
from mx_tdteach import (DIR,TOP,Task,verify,dep,result,export,FIT,CAL,chunk,
                        Path,os,sys,json,setup,FILES)
import time,hashlib
SEEDS=(84101,84102,84103)
STEPS=4100;BATCH=24;MOVES=6
CONFIG=FILES+("td_data.py","td_twin.py","mx_tdfit.py","mx_flow.py","mx_tmux.sh","zk_pool.py",
    TOP/"experiments/r39/td_model.md",DIR/"tdteach/summary/done.json")
NAMES=("loss","current","level","path","price","contrast","risk","likelihood","norm")
def key(k,s):return k+str(s)
def order_ids(n,seed,steps):
    g=np.random.default_rng([seed,911]);j=g.integers(n,size=(steps,BATCH))
    a=g.integers(1,19,size=(steps,BATCH,MOVES))
    # Include one of the two reference amplitudes in every batch and more varied changes in the rest.
    a[:,:,0]=1+(np.arange(steps)[:,None]%2)
    return j,a
def train(k,seed,data,out,steps=STEPS):
    setup(seed)
    t=time.monotonic()
    d=tensor(data,"cuda");s=stats(data)
    model=Twin(k,s).cuda()
    lr=torch.tensor(.0016,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.002,capturable=True,fused=True)
    ix,actions=order_ids(len(data["hist"]),seed,steps)
    digest=hashlib.sha256(ix.tobytes()+actions.tobytes()).hexdigest()
    jj=torch.as_tensor(ix,device="cuda");aa=torch.as_tensor(actions,device="cuda")
    idx=torch.empty_like(jj[0]);act=torch.empty_like(aa[0])
    record=torch.empty((steps,9),device="cuda")
    def step():
        opt.zero_grad(set_to_none=True)
        loss,row=model.loss(d,idx,act)
        loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.25,foreach=True)
        opt.step()
        return torch.cat((row.detach(),norm.detach()[None]))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for j in range(steps):
            val=.00006+.5*(.0016-.00006)*(1.+np.cos(np.pi*j/steps))
            lr.fill_(float(val));idx.copy_(jj[j]);act.copy_(aa[j])
            if j<6:
                record[j].copy_(step());continue
            if j==6:
                # Capture enqueues kernels but does not execute them. Replay j=6 once.
                with torch.cuda.graph(graph,stream=stream):row=step()
            graph.replay()
            record[j].copy_(row)
    torch.cuda.current_stream().wait_stream(stream)
    y=record.cpu().numpy()
    assert np.isfinite(y).all()
    counts={int(z["step"].item())for z in opt.state.values()}
    assert counts=={steps},counts
    if out:
        np.savez(out/"stats.npz",**s)
        np.savez(out/"trace.npz",history=y)
        torch.save(model.cpu().state_dict(),out/"net.pt")
    return dict(method=k,seed=seed,n=len(data["hist"]),steps=steps,batch=BATCH,actions=MOVES,order=digest,
       parameters=sum(p.numel()for p in model.parameters()),seconds=time.monotonic()-t,
       peak_MB=torch.cuda.max_memory_allocated()/1.e6,**dict(zip(NAMES,map(float,y[-min(100,steps):].mean(0)))))
def paths(k):return [DIR/"tdfit"/key(k,s)for s in SEEDS]
def models(k,dev="cpu"):
    out=[]
    for p in paths(k):
        root=verify(p)
        with np.load(root/"stats.npz") as f:m=Twin(k,dict(f))
        m.load_state_dict(torch.load(root/"net.pt",map_location="cpu",weights_only=True))
        out.append(m.to(dev).eval().requires_grad_(False))
    return out
def plan():
    f=CONFIG+tuple(DIR/"tdteach"/chunk(i)/"done.json"for i in range(len(FIT)))
    jobs={key(k,s):Task("mx_tdfit.py",(k,s),files=f,gpu=8400)for s in SEEDS for k in VARIANTS}
    jobs["summary"]=Task("mx_tdfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for s in SEEDS for k in VARIANTS]
        assert all(len({r["order"]for r in rows if r["seed"]==s})==1 for s in SEEDS)
        export(out/"training.csv",rows)
        result(dict(n=len(rows),steps=sum(r["steps"]for r in rows),orders=len(set(r["order"]for r in rows))))
    else:result(train(sys.argv[1],int(sys.argv[2]),dataset(range(len(FIT))),out))
