"""Post-E1 check across nested budgets. Train the identical D19 cut and plan heads after every transplant."""
from common import *
import torch as t
from itertools import product
import tworeads as d, increment, pilot, simple
from localpeak import LocalPeak
from evidence import CI
from concurrent.futures import ProcessPoolExecutor

ROOT=RUN/"er/grafts"
ROOT.mkdir(exist_ok=True,parents=True)
ARMS=("T5","T6","rotate","random","first","first_shift","except_first","qk","value","ffn","qk_shift","value_shift","ffn_shift")
KINDS=("plain","signed")

def graft(models,name):
    if name in models:return models[name]
    from copy import deepcopy
    if name=="except_first":
        net=deepcopy(models["T6"])
        net.layers[0].load_state_dict(models["T5"].layers[0].state_dict())
        return net
    src=models["rotate" if name.endswith("_shift") else "T6"].layers[0]
    key=name.removesuffix("_shift")
    net=deepcopy(models["T5"])
    layer=net.layers[0]
    if key=="first":layer.load_state_dict(src.state_dict())
    elif key=="ffn":layer.ff.load_state_dict(src.ff.state_dict())
    elif key in ("qk","value"):
        if key=="qk":layer.ln.load_state_dict(src.ln.state_dict())
        else:layer.out.load_state_dict(src.out.state_dict())
        select=slice(None,pilot.WIDTH*2) if key=="qk" else slice(pilot.WIDTH*2,None)
        for k in ("weight","bias"):
            getattr(layer.qkv,k)[select].copy_(getattr(src.qkv,k)[select])
    else:raise ValueError(key)
    return net

def digest():
    return np.array([sha(Path(f)) for f in (__file__,d.__file__,increment.__file__,pilot.__file__,TOP/"tools/r36/localpeak.py")])

@t.inference_mode()
def run(job):
    t.set_num_threads(1)
    n,s=job
    dest=ROOT/f"{n}_{s}.npz"
    if dest.exists():
        check(np.array_equal(np.load(dest)["signature"],digest()),"old score")
        return n,s
    train,tr,va=d.setup()
    fam=np.load(DATA/"families_train.npz")["family"]
    fit,ids=pilot.choose(train[-1],fam,n,s)
    ok=t.isin(tr[-1],t.tensor(ids))
    x,u,plan,y,rec=[t.cat([a[ok],b]) for a,b in zip(tr,va)]
    nfit=int(ok.sum())
    check(len(t.unique(rec[:nfit]))==12*n and len(y)-nfit==367,"budget")
    sx,su,_=pilot.scales(train,fit)
    X=(x/sx[:,None]).clamp(-12,12)
    U=(u/su).clamp(-12,12)
    S=pilot.odds(x)[0]
    rows={};gaps=[]
    ref=np.load(RUN/"dr/d19"/f"{n}_{s}.npz")
    def score(k,h,p):
        a=x.numpy();b=u[...,1].numpy()
        mdl=LocalPeak.fit(a[:nfit],b[:nfit],y[:nfit].numpy(),h[:nfit],None if p is None else p[:nfit])
        pred=mdl.predict(a[nfit:],b[nfit:],h[nfit:],None if p is None else p[nfit:])
        parts=[]
        for j in range(12):
            m=rec[nfit:].numpy()==j
            parts.append(simple.metrics(pred[m],y[nfit:].numpy().astype(float)[m]))
        rows[k]=np.array(parts)
        if k in ref:gaps.append(float(np.max(abs(rows[k][:,:4]-ref[k]))))
    for kind in KINDS:
        sources={a:increment.frozen(kind,s,a) for a in ARMS[:4]}
        for name in ARMS:
            net=graft(sources,name)
            z=t.cat([net(a,b,c) for a,b,c in zip(X.split(128),U.split(128),S.split(128))]).numpy()
            for mode,sequence in (("cut",None),("plan",plan.numpy())):
                score(kind+"_"+name+"_"+mode,z,sequence)
    check(len(gaps)==16 and max(gaps)<.001,"D19 endpoints "+str(max(gaps)))
    save(dest,signature=digest(),gaps=np.array(gaps),**rows)
    print(n,s,nfit,"max",max(gaps),flush=True)
    return n,s

def main():
    verify()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",12))) as p:
        print(list(p.map(run,product((1,2,4,8),SEEDS))))
    results={}
    for n in (1,2,4,8):
        files=[np.load(ROOT/f"{n}_{s}.npz") for s in SEEDS]
        table={k:np.stack([f[k] for f in files]) for k in files[0].files if k not in ("signature","gaps")}
        pairs={}
        for kind,mode in product(KINDS,("cut","plan")):
            def get(k):return table[kind+"_"+k+"_"+mode]
            for a in ("first","qk","value","ffn"):
                for ref in ("T5",a+"_shift","random"):
                    pairs["_".join([kind,mode,a,"over",ref])]=CI((get(ref)-get(a))[...,:4])
            pairs[kind+"_"+mode+"_withdraw"]=CI((get("except_first")-get("T6"))[...,:4])
        results[str(12*n)]=dict(means={k:a.mean((0,1)).tolist() for k,a in table.items()},pairs=pairs,
                    max_D19_diff=max(float(f["gaps"].max()) for f in files))
    report("e6",results=results,blocks=367,files=12,unit="mA",columns=["joint","all","no3","under"]+list(range(1,7)))
if __name__=="__main__":main()
