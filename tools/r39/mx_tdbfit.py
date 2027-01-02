from tdb_response import KINDS,Refiner,targets,correct,torch,seed,load
from mx_tda import (FORM,SPLITS,ids,job,TOP,DIR,Task,verify,dep,result,export,Path,os,sys,np,json)
import hashlib,time
SEEDS=(95111,95112,95113)
BATCH=128
STEPS=3000
F=FORM+("mx_tdbfit.py","mx_tda.py","mx_tulabel.py","tdb_response.py",
       TOP/"experiments/r39/tdb_model.md",DIR/"tda/summary/done.json")
def paths(s):return tuple(DIR/"tda"/job(s,i)/"done.json"for i in ids(s))
def train(k,s,data,out=None,steps=STEPS):
    seed(s);start=time.perf_counter()
    x=data["feature"]
    mu=x.mean((0,1),dtype=float);sd=x.std((0,1),dtype=float).clip(1.e-6)
    d=[torch.as_tensor(data[j],device="cuda")for j in ("feature","z","level","delta","cross")]
    d.append(torch.as_tensor(targets("fit",len(x)),device="cuda"))
    model=Refiner(k,mu,sd).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00069,weight_decay=.02,fused=True,capturable=True)
    indices=np.random.default_rng([s,95391]).integers(len(x),size=(steps,BATCH))
    batch=torch.as_tensor(indices,device="cuda");j=torch.empty_like(batch[0])
    def update():
        opt.zero_grad(set_to_none=True)
        loss,log=model.objective(*(v[j]for v in d))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.3,foreach=True)
        opt.step()
        return torch.cat([log,grad.detach()[None]])
    queue=torch.cuda.Stream();queue.wait_stream(torch.cuda.current_stream())
    g=torch.cuda.CUDAGraph();history=torch.zeros((steps,7),device="cuda")
    with torch.cuda.stream(queue):
        for t in range(steps):
            j.copy_(batch[t])
            if t<6:history[t].copy_(update());continue
            if t==6:
                with torch.cuda.graph(g,stream=queue):line=update()
            g.replay();history[t].copy_(line)
    torch.cuda.current_stream().wait_stream(queue)
    logs=history.cpu().numpy()
    assert np.isfinite(logs).all()and {int(x["step"].item())for x in opt.state.values()}=={steps}
    if out:
        torch.save(model.cpu().state_dict(),out/"trained.pt");np.savez(out/"trace.npz",train=logs)
    return dict(kind=k,seed=s,parents=len(x),parameters=sum(p.numel()for p in model.parameters()),
        steps=steps,order=hashlib.sha256(indices.tobytes()).hexdigest(),seconds=time.perf_counter()-start,
        **dict(zip(("loss","level","action","interaction","parameters_mse","shrink","gradient"),map(float,logs[-100:].mean(0)))))
def key(k,s):return k+str(s)
def weights(k):
    return [DIR/"tdbfit"/key(k,s)for s in SEEDS]
def models(k):
    result=[]
    for p in weights(k):
        state=torch.load(verify(p)/"trained.pt",map_location="cpu",weights_only=True)
        m=Refiner(k,state["mu"],state["sd"])
        m.load_state_dict(state);result.append(m.eval().requires_grad_(False))
    return result
def plan():
    f=F+paths("fit")
    q={key(k,s):Task("mx_tdbfit.py",(k,s),files=f,gpu=3600)for s in SEEDS for k in KINDS}
    q["summary"]=Task("mx_tdbfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for k in KINDS for s in SEEDS]
        assert len({r["order"]for r in rows})==len(SEEDS)
        export(out/"training.csv",rows)
        result(dict(fits=len(rows),steps=sum(r["steps"]for r in rows)))
    else:result(train(k,int(sys.argv[2]),load("fit"),out))
