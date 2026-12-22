"""E15. Check E7 source weights without same-family calibration. Rotate the excluded family for a budget-matched control."""
from common import *
import sys
import torch as t
from itertools import product
import tworeads as d, layers, simple, pilot, increment, graft, resample
from evidence import CI
ROOT=RUN/"er/held15"
ROOT.mkdir(parents=True,exist_ok=True)
ARMS=("T5","T6","rotate","random","first","first_shift","except_first")
MODES=("cut","plan")
def sig():return np.array([sha(Path(__file__)),sha(Path(layers.__file__)),*resample.code(),*layers.signature()])

def masks(ft,fv,tr,va,j):
    use=ft[tr[-1].numpy()]!=j
    hold=fv[va[-1].numpy()]==j
    known=fv[va[-1].numpy()]==(j+1)%12
    check(not (hold&known).any() and np.unique(tr[-1][use].numpy()).size==88,"counts")
    check(np.all(ft[tr[-1][use].numpy()]!=j) and np.sum(ft[ft!=j]==(j+1)%12)==8,"families")
    return use,hold,known

def pair(F,y,n,h,start,end):
    idx=t.cat([t.arange(n,device=y.device),t.arange(start,end,device=y.device)])
    value,info=layers.metrics(F[idx],y[idx],n,None if h is None else h[idx])
    return value,info

@t.inference_mode()
def run(s,smoke=False):
    verify();check(s in resample.FRESH,"seed")
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.12)
    src={k:{a:increment.frozen(k,s,a) for a in ARMS[:4]} for k in layers.KINDS}
    nets={k+"_"+a:graft.graft(src[k],a).cuda() for k,a in product(layers.KINDS,ARMS)}
    t.backends.cuda.matmul.allow_tf32=False
    train,tr,va=d.setup()
    ft,fv,_=simple.groups()
    version=sig()
    for j in range(1 if smoke else 12):
        file=ROOT/f"{s}_{j}.npz"
        if not smoke and file.exists():
            check(np.array_equal(np.load(file)["sig"],version),"file")
            continue
        use,hold,known=masks(ft,fv,tr,va,j)
        fit=t.tensor(np.flatnonzero(ft[train[-1].numpy()]!=j))
        sx,su,_=pilot.scales(train,fit)
        x,u,plan,y,ids=[t.cat([a[use],b[hold],b[known]]) for a,b in zip(tr,va)]
        n=int(use.sum());mid=n+int(hold.sum())
        y=y.double().cuda()
        raw={m:t.tensor(d.inputs(x,u,plan,m=="plan"),device="cuda") for m in MODES}
        X=(x/sx[:,None]).clamp(-12,12).cuda()
        U=(u/su).clamp(-12,12).cuda()
        odds=pilot.odds(x)[0].cuda()
        flags=[]
        rows={}
        for key in ("raw",*nets):
            h=None if key=="raw" else t.cat([nets[key](a,b,c) for a,b,c in zip(X.split(1024),U.split(1024),odds.split(1024))])
            for m in MODES:
                for name,a,b in (("held",n,mid),("known",mid,len(y))):
                    v,ok=pair(raw[m],y,n,h,a,b)
                    rows[name+"_"+m+"_"+key]=v;flags.append(ok)
        check(not t.stack(flags).any().item(),"solve")
        rows={k:v.cpu().numpy() for k,v in rows.items()}
        check(all(np.isfinite(v).all() for v in rows.values()),"finite")
        previous=np.load(RUN/"dr/d14"/f"{j}.npz")
        gap=float(np.max(np.abs(rows["held_cut_raw"]-previous["combined"][0])))
        check(gap<.001,"D14 explicit baseline")
        if not smoke:save(file,sig=version,counts=np.array([n,mid-n,len(y)-mid]),gap=np.array(gap),**rows)
        print(s,j,n,mid-n,len(y)-mid,gap,flush=True)

def score():
    verify()
    batches=[[np.load(ROOT/f"{s}_{j}.npz") for j in range(12)] for s in resample.FRESH]
    expected=sig()
    check(all(np.array_equal(a["sig"],expected) for r in batches for a in r),"source")
    check(all(np.array_equal(sum(z["counts"][1:] for z in r),[367,367]) for r in batches),"test blocks")
    def get(key):
        a=np.array([[f[key] for f in row] for row in batches])
        return np.roll(a,1,axis=1) if key.startswith("known_") else a
    results={}
    for m,control in product(MODES,("held","known")):
        tag=control+"_"+m
        data={name:get(tag+"_"+name) for name in ("raw",*[k+"_"+a for k,a in product(layers.KINDS,ARMS)])}
        for v in data.values():check(v.shape==(6,12,10),"seed shape")
        pairs={}
        for kind in layers.KINDS:
            def z(name):return data[kind+"_"+name]
            for a,refs in (("first",("T5","first_shift","random")),("T6",("T5","rotate","random","except_first"))):
                for b in refs:pairs[kind+"_"+a+"_over_"+b]=CI((z(b)-z(a))[:,:,:4])
            pairs[kind+"_first_over_raw"]=CI((data["raw"]-z("first"))[:,:,:4])
        for arm in ("T6","first"):
            pairs["signed_over_plain_"+arm]=CI((data["plain_"+arm]-data["signed_"+arm])[:,:,:4])
            pairs["interaction_"+arm]=CI((data["signed_T5"]-data["signed_"+arm]-data["plain_T5"]+data["plain_"+arm])[:,:,:4])
        results[tag]=dict(means={k:v.mean((0,1)).tolist() for k,v in data.items()},pairs=pairs)
    report("e15",results=results,files=12,blocks=367,unit="mA",seeds=list(resample.FRESH),
           columns=["axis","all","no3","under"]+[f"J{i}" for i in range(1,7)],
           maxgap=max(float(a["gap"]) for row in batches for a in row))
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]),"smoke" in sys.argv)
