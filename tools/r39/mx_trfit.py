"""Train internal-state reconstructions without revealing a true internal parameter to a prediction."""
from tr_model import KINDS,Mechanism,torch,nn,np,scales,seed,dataset
from mx_trdata import FILES,TOP,name,chunks,DIR,verify,dep,result,Task,os,sys,Path,json,export
import time,hashlib
SEEDS=(90111,90112,90113)
BATCH=64;NSTEP=6600
NAMES=("cost","current","next","cross","inner","sign","gradient")
SOURCE=FILES+("mx_trdata.py","tr_model.py","mx_trfit.py","mx_tlfit.py","tl_observer.py","tl_plant.py",
            TOP/"experiments/r39/tr_model.md",DIR/"trdata/summary/done.json")
def key(k,s):return k+str(s)
def inputs(split):return tuple(DIR/"trdata"/name(r,j)/"done.json" for r,j in chunks(split))
def train(k,s,data,normal,out,steps=NSTEP):
    seed(s);start=time.monotonic()
    d={k:v.cuda()for k,v in data.items()}
    m=Mechanism(k,normal).cuda()
    lr=torch.tensor(.0014,device="cuda")
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.0025,capturable=True,fused=True)
    rng=np.random.default_rng([s,90000])
    ix=rng.integers(len(data["x"]),size=(steps,BATCH))
    mode=np.zeros_like(ix) if k=="clean"else rng.integers(2,size=ix.shape)
    idx=torch.as_tensor(ix,device="cuda");v=torch.as_tensor(mode,device="cuda")
    person=torch.empty_like(idx[0]);shift=torch.empty_like(v[0])
    task=torch.arange(BATCH,device="cuda")%4;role=task.repeat_interleave(4)
    def update():
        opt.zero_grad(set_to_none=True)
        x=[d[j][person,task,shift].flatten(0,2) for j in ("x","prior","physics","y","inner")]
        loss,z=m.objective(*x,role)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.5,foreach=True)
        opt.step()
        return torch.cat((z,norm.detach()[None]))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph();trace=torch.empty((steps,7),device="cuda")
    with torch.cuda.stream(stream):
        for j in range(steps):
            rate=.000045+.5*(.00140-.000045)*(1.+np.cos(np.pi*j/steps))
            lr.fill_(float(rate));person.copy_(idx[j]);shift.copy_(v[j])
            if j<6:
                trace[j].copy_(update());continue
            if j==6:
                with torch.cuda.graph(graph,stream=stream):row=update()
            graph.replay();trace[j].copy_(row)
    torch.cuda.current_stream().wait_stream(stream)
    log=trace.cpu().numpy();assert np.isfinite(log).all()
    assert {int(z["step"].item())for z in opt.state.values()}=={steps}
    if out:
        np.savez(out/"history.npz",record=log)
        torch.save(m.cpu().state_dict(),out/"belief.pt")
    return dict(method=k,seed=s,batch=BATCH,steps=steps,source=len(data["x"]),parameters=sum(p.numel()for p in m.parameters()),
         parent_order=hashlib.sha256(ix.tobytes()).hexdigest(),setting_order=hashlib.sha256(mode.tobytes()).hexdigest(),
         seconds=time.monotonic()-start,peak_MB=torch.cuda.max_memory_allocated()/1.e6,
         **dict(zip(NAMES,map(float,log[-100:].mean(0)))))
def normfile(k):return "nominal.npz"if k=="clean"else "mixed.npz"
def model_paths(k):return [DIR/"trfit"/key(k,s)for s in SEEDS]
def model(k,dev="cpu"):
    path=verify(DIR/"trfit/normalize")
    with np.load(path/normfile(k))as f:state=dict(f)
    out=[]
    for p in model_paths(k):
        v=Mechanism(k,state)
        v.load_state_dict(torch.load(verify(p)/"belief.pt",map_location="cpu",weights_only=True))
        out.append(v.eval().requires_grad_(False).to(dev))
    return out
def plan():
    files=SOURCE+inputs("fit")
    q={"normalize":Task("mx_trfit.py",("normalize",),files=files)}
    q.update({key(k,s):Task("mx_trfit.py",(k,s),("normalize",),files=files,gpu=13500)for s in SEEDS for k in KINDS})
    q["summary"]=Task("mx_trfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1];seed(90001)
    if k=="normalize":
        d=dataset("fit")
        for phase in ("clean","junction"):
            norm=scales(d,phase=="clean")
            np.savez(out/normfile(phase),**{k:v.numpy() for k,v in norm.items()})
        result(dict(roots=len(d["x"])))
    elif k=="summary":
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for s in SEEDS for k in KINDS]
        assert len(set(r["parent_order"]for r in rows))==len(SEEDS)
        assert len({r["setting_order"]for r in rows if r["method"]!="clean"})==len(SEEDS)
        export(out/"fit.csv",rows)
        result(dict(runs=len(rows),steps=sum(r["steps"]for r in rows),peak=max(r["peak_MB"]for r in rows)))
    else:
        with np.load(dep("normalize")/normfile(k))as f:norm=dict(f)
        result(train(k,int(sys.argv[2]),dataset("fit"),norm,out))
