"""R36E14. Per-call wall time and full arithmetic path. No device I/O or background synchronization."""
from common import *
import fresh as f, coupled as c, mechanics as m, reliability as g, release as r, retest
import torch as t
import sys
from time import perf_counter_ns

DEST=RUN/"er/clock14"
DEST.mkdir(exist_ok=True,parents=True)
PATHS=("keep1","plain1","release2","release3","plain3","keep3","fixed3","cauchy3")
def modules(device):
    models={}
    for method in ("ordinary","weighted"):
        path=g.ROOT/f"{method}_3601.pt"
        rec=json.loads(path.with_suffix(".json").read_text())
        check(rec["weight"]==sha(path) and rec["sig"]["code"]==g.signature(),"model")
        packet=t.load(path,weights_only=True,map_location=device)
        check(packet["sig"]==rec["sig"],"signature")
        net=g.PortGate(method).to(device)
        net.load_state_dict(packet["model"])
        models[method]=(net.eval(),packet["scale"])
    return models

def solve(name,models,p,hist,obs,plan):
    base,J=f.systems(p,hist,p.new_zeros((len(p),2)))
    w=None
    if name in ("fixed3","cauchy3"):
        e=(obs-base)/p.new_tensor([.001,.025])
        weight=t.ones_like(e) if name=="fixed3" else 1/(1+(e/1.5).square())
        x=g.solve(J,e,weight)
        b=x.new_tensor([.45,.8])
        x=x.clamp(-b,b)
    else:
        token,e,_=g.feature(p,hist,obs,base,J)
        net,(mu,sd)=models["ordinary" if name.startswith("plain") else "weighted"]
        x,gate=net(((token.float()-mu)/sd).clamp(-10,10),J.float(),e.float(),True)
        x=x.double()
        if name=="keep3":w=gate.double()
    if w is None:w=t.ones_like(e)
    for k in range(int(name[-1])-1):x=r.step(p,hist,obs,x,w)
    trace,_=m.branch(p,x,hist,plan)
    out=m.outcome(trace,plan[:,0])
    price=m.price(out)
    return price,price.argmin(1)

@t.inference_mode()
def run(device):
    verify();t.set_num_threads(1)
    if device=="cuda":c.setup(3601)
    cpu=device=="cpu"
    sync=(lambda:None) if cpu else t.cuda.synchronize
    net=modules(device)
    with np.load(retest.ROOT/"load_000.npz") as a:
        args=[t.tensor(a[k],dtype=t.float64,device=device) for k in ("p","hist","burst","plan")]
        y=t.tensor(a["y"],dtype=t.float64,device=device)
    rng=np.random.default_rng(367777)
    summary={}
    row={}
    for batch,reps in ((1,51),(128,25)):
        mat={k:[] for k in PATHS}
        for j in range(-4,reps):
            ix=slice(0,128) if batch==128 else slice((j+4)%128,(j+4)%128+1)
            a=[q[ix] for q in args]
            for name in rng.permutation(PATHS).tolist():
                sync()
                start=perf_counter_ns()
                pred,pick=solve(name,net,*a)
                sync()
                elapsed=(perf_counter_ns()-start)*1.e-6
                if j>=0:mat[name].append(elapsed)
                if batch==128 and j==0:
                    check(t.isfinite(pred).all().item(),"finite")
                    row[name]=pred.cpu().numpy()
                    true=m.price(m.outcome(y,args[-1][:,0]))
                    regret=true.gather(1,pick[:,None]).squeeze(1)-true.amin(1)
                    row[name+"_regret"]=regret.cpu().numpy()
        summary[str(batch)]={k:np.percentile(v,[50,95,100]).tolist() for k,v in mat.items()}
        print(device,batch,summary[str(batch)],flush=True)
    save(DEST/f"{device}.npz",sig=np.array(sha(Path(__file__))),**row)
    write(DEST/f"{device}.json",summary)

def score():
    packs={d:np.load(DEST/f"{d}.npz") for d in ("cpu","cuda")}
    check(all(z["sig"].item()==sha(Path(__file__)) for z in packs.values()),"run")
    comp={}
    with np.load(retest.ROOT/"rows_load_burst.npz") as ref:
        check(np.array_equal(ref["sig"],retest.digest()),"E13")
        for k in PATHS:
            a=packs["cpu"][k];b=packs["cuda"][k]
            comp[k]=dict(max_cost_gap=float(abs(a-b).max()),cpu_gpu_choice_changes=int((a.argmin(1)!=b.argmin(1)).sum()),
                   max_gpu_regret_gap=float(abs(packs["cuda"][k+"_regret"]-ref[k][0,:128,0]).max()))
    report("e14",latency_ms={k:json.loads((DEST/f"{k}.json").read_text()) for k in packs},
           repeats={"1":51,"128":25},warmup=4,percentiles=[50,95,100],consistency=comp,torch=t.__version__,
           cuda=t.version.cuda,gpu=t.cuda.get_device_name(0))
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(sys.argv[1])
