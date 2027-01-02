"""Training on the same number of paired rollouts, with or without feedback distributions mixed in."""
from tz_pad import KINDS,PadBelief,dataset,COUNT,tag,GROUP,torch,np
from mx_tufit import norm,seed
from mx_tzdata import F
from mx_trfit import (DIR,TOP,Task,verify,dep,result,export,Path,os,sys,json,inputs,key)
import time,hashlib
SEEDS=(91671,91672,91673)
BATCH=48
STEPS=5100
SRC=F+("mx_tzfit.py","tz_pad.py","mx_tufit.py","mx_trfit.py","tr_model.py","tl_observer.py",
       TOP/"experiments/r39/tz_model.md",DIR/"trfit/normalize/done.json",DIR/"trdata/summary/done.json")
def train(k,s,d,out=None,steps=STEPS):
    seed(s);t0=time.monotonic()
    x={j:q.cuda() for j,q in d.items()}
    m=PadBelief(k,norm()).cuda()
    lr=torch.tensor(.0014,device="cuda")
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.0025,fused=True,capturable=True)
    rng=np.random.default_rng([s,92811])
    idx=rng.integers(len(x["x"]),size=(steps,BATCH))
    shift=rng.integers(2,size=idx.shape)
    extra=rng.integers(2,size=idx.shape)*int(x["x"].shape[1]==2)
    inputs=[torch.as_tensor(t,device="cuda")for t in (idx,shift,extra)]
    l,h,r=[torch.empty_like(z[0])for z in inputs]
    role=torch.full((BATCH*4,),2,dtype=torch.long,device="cuda")
    def step():
        opt.zero_grad(set_to_none=True)
        z=[x[j][l,r,h].flatten(0,2) for j in ("x","prior","physics","y")]
        loss,y=m.objective(*z,x["label"][l].repeat_interleave(4),role)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.5,foreach=True)
        opt.step()
        return torch.cat([y,gn.detach()[None]])
    graph=torch.cuda.CUDAGraph();trace=torch.empty((steps,7),device="cuda")
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(steps):
            lr.fill_(float(.00004+.00068*(1.+np.cos(np.pi*j/steps))))
            for a,b in zip((l,h,r),inputs):a.copy_(b[j])
            if j<6:trace[j].copy_(step());continue
            if j==6:
                with torch.cuda.graph(graph,stream=stream):v=step()
            graph.replay();trace[j].copy_(v)
    torch.cuda.current_stream().wait_stream(stream)
    data=trace.cpu().numpy()
    assert {int(v["step"].item())for v in opt.state.values()}=={steps} and np.isfinite(data).all()
    if out:
        torch.save(m.cpu().state_dict(),out/"state.pt");np.savez(out/"history.npz",trace=data)
    return dict(method=k,seed=s,steps=steps,extra=int(extra.sum()),batch=BATCH,
       order=hashlib.sha256(idx.tobytes()+shift.tobytes()).hexdigest(),seconds=time.monotonic()-t0,
       parameters=sum(p.numel()for p in m.parameters()),peak_mb=torch.cuda.max_memory_allocated()/1.e6,
       **dict(zip(("cost","current","ahead","stiffness","interaction","mix","gradient"),map(float,data[-100:].mean(0)))))
def models(k,mix=False,dev="cpu"):
    a=[]
    for s in SEEDS:
        p=verify(DIR/("tzmix"if mix else "tzfit")/key(k,s))
        m=PadBelief(k,norm());m.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
        a.append(m.eval().requires_grad_(False).to(dev))
    return a
def jobs(mix):
    f=SRC+inputs("fit")
    file="mx_tzfit.py"
    if mix:
        f+=tuple(DIR/"tzdata"/tag(i)/"done.json"for i in range(0,COUNT,GROUP))+(DIR/"tzdata/summary/done.json",)
        file="mx_tzmix.py"
    a={key(k,s):Task(file,(k,s),files=f,gpu=8000)for s in SEEDS for k in KINDS}
    a["summary"]=Task(file,("summary",),tuple(a));return a
def plan():return jobs(False)
def main(mix):
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        a=[json.loads((dep(key(k,s))/"result.json").read_text())for k in KINDS for s in SEEDS]
        assert len({v["order"]for v in a})==len(SEEDS)
        export(out/"training.csv",a)
        result(dict(runs=len(a),steps=sum(v["steps"]for v in a),additional_training_samples=sum(v["extra"]for v in a)))
    else:result(train(k,int(sys.argv[2]),dataset(mix),out))
if __name__=="__main__":main(False)
