"""Five equal-budget estimators, fixed ending step. No test-time model selection."""
import os,sys,json,time
from pathlib import Path
from mx_flow import result,dep,Task,verify_graph
from jx_state import (JointState,to_array,check_state,torch,np,nn,tens,array_oct,
                      J_SEEDS,J_KINDS,J_FILES,setup,OCT_BATCH,OCT_STEPS,id_j,save)

def fit(name,seed,out=None):
    start=time.perf_counter()
    setup(seed)
    pilot=out is None
    x,y,_=array_oct("train",count=2 if pilot else None)
    sample={k:v[:1].copy()for k,v in x.items()}
    x,y=tens(x),tens(y)
    model=JointState(name).cuda()
    lr=torch.tensor(.0017,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,fused=True,capturable=True)
    steps=32 if pilot else OCT_STEPS
    draws=np.random.default_rng(seed).integers(0,len(x["x"]),(steps,OCT_BATCH))
    indices=torch.tensor(draws,device="cuda")
    idx=torch.empty_like(indices[0])
    def step():
        opt.zero_grad(set_to_none=True)
        val=model.loss_j({k:v[idx]for k,v in x.items()},{k:v[idx]for k,v in y.items()})
        val.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([val.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    trace=[]
    with torch.cuda.stream(stream):
        for h in range(5):
            idx.copy_(indices[h]);trace.append(step())
        with torch.cuda.graph(graph,stream=stream):u=step()
        for h in range(5,steps):
            if h==2*steps//3:lr.fill_(.00049)
            if h==9*steps//10:lr.fill_(.00014)
            idx.copy_(indices[h]);graph.replay();trace.append(u.clone())
            if (h+1)%768==0:print(name,seed,h+1,u[0].item(),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    scores=torch.stack(trace).cpu().numpy()
    assert np.isfinite(scores).all()and scores[:,0].std()>0.
    gap,w=check_state(model,sample)
    print(name,seed,steps,gap,round(time.perf_counter()-start,1),flush=True)
    if not pilot:
        save(out/"wire.npz",**w)
        torch.save(model.state_dict(),out/"net.pt")
        save(out/"trace.npz",loss=scores)
        result(dict(version=name,seed=seed,updates=steps,parents=len(x["x"]),batch=OCT_BATCH,
               parameters=sum(p.numel()for p in model.parameters()),step_gap=gap,tail=float(scores[-128:,0].mean()),
               seconds=time.perf_counter()-start,reserved_MB=torch.cuda.max_memory_reserved()/1.e6))

def plan():
    verify_graph("dxoctet",True)
    jobs={id_j(m,s):Task("mx_jxfit.py",(m,s),files=J_FILES,gpu=4600)for s in J_SEEDS for m in J_KINDS}
    jobs["summary"]=Task("mx_jxfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(id_j(m,s))/"result.json").read_text())for s in J_SEEDS for m in J_KINDS]
        assert all(t["updates"]==3072 and t["parents"]==1024 and t["parameters"]==174625 for t in rows)
        result(dict(train_root=4019431,methods=J_KINDS,seeds=J_SEEDS,max_packet=max(q["step_gap"]for q in rows),fits=rows))
    else:fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
