"""E7. Fresh S/P initializations and AK replacement, 12 and 96 H records using old target subsets."""
from common import *
import torch as t
import decorrelate as dc, pilot, increment, graft, tworeads, simple
from localpeak import LocalPeak
from copy import deepcopy
from evidence import CI
from itertools import product
import sys

ROOT=RUN/"er/repeat"
ROOT.mkdir(exist_ok=True,parents=True)
FRESH=tuple(range(3671,3677))
EXTRA=("v","out","v_shift","out_shift","remove_vo")
ARMS=("random","T5","T6","rotate","first","first_shift","except_first","value","value_shift")+EXTRA

def pretrain(kind,s,group):
    check(kind in graft.KINDS and s in FRESH,"source")
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.14)
    if group=="clean":
        tags=("S","P")
        sets={k:(pilot.panel(k)[0],None) for k in tags}
        pilot.source(kind,s,"P",sets,{k:sha(DATA/(k+".npz")) for k in tags})
    elif group=="withK":
        tags=("S","P","K")
        f=RUN/"models"/f"{kind}_{s}_root.pt"
        check(f.exists(),"common root")
        sets={k:(pilot.panel(k)[0],None) for k in ("S","K")}
        pilot.source(kind,s,"Kplus",sets,{k:sha(DATA/(k+".npz")) for k in tags})
        del sets
        dc.swapped(kind,s,"rotate",False)
    else:raise ValueError(group)

def build(src,a):
    if a not in EXTRA:return graft.graft(src,a)
    reverse=a=="remove_vo"
    net=deepcopy(src["T6" if reverse else "T5"])
    donor=src["T5" if reverse else ("rotate" if a.endswith("_shift") else "T6")].layers[0]
    target=net.layers[0]
    if a.startswith("v") or reverse:
        for k in ("weight","bias"):
            getattr(target.qkv,k)[2*pilot.WIDTH:].copy_(getattr(donor.qkv,k)[2*pilot.WIDTH:])
    if a.startswith("out") or reverse:target.out.load_state_dict(donor.out.state_dict())
    return net

def code():
    return np.array([sha(Path(p)) for p in (__file__,pilot.__file__,dc.__file__,graft.__file__,tworeads.__file__,
              increment.__file__,TOP/"tools/r36/localpeak.py")])

@t.inference_mode()
def test(kind,s):
    t.set_num_threads(1)
    path=ROOT/f"{kind}_{s}.npz"
    if path.exists():
        check(np.array_equal(np.load(path)["signature"],code()),"stale")
        return
    train,tr,va=tworeads.setup()
    family=np.load(DATA/"families_train.npz")["family"]
    fixed=SEEDS[(s-FRESH[0])%3]
    models={k:increment.frozen(kind,s,k) for k in ARMS[:4]}
    rows={}
    for n in (1,8):
        idx,files=pilot.choose(train[-1],family,n,fixed)
        ok=t.isin(tr[-1],t.tensor(files))
        x,u,d,y,rec=[t.cat([a[ok],b]) for a,b in zip(tr,va)]
        sx,su,_=pilot.scales(train,idx)
        tx=(x/sx[:,None]).clamp(-12,12)
        tu=(u/su).clamp(-12,12)
        odds=pilot.odds(x)[0]
        a=x.numpy();b=u[...,1].numpy();target=y.numpy().astype(float)
        count=int(ok.sum())
        check(len(y)-count==367 and len(files)==12*n,"H cuts")
        for arm in ARMS:
            net=build(models,arm)
            h=t.cat([net(v,w,z) for v,w,z in zip(tx.split(128),tu.split(128),odds.split(128))]).numpy()
            for mode,seq in (("cut",None),("plan",d.numpy())):
                est=LocalPeak.fit(a[:count],b[:count],target[:count],h[:count],None if seq is None else seq[:count])
                pred=est.predict(a[count:],b[count:],h[count:],None if seq is None else seq[count:])
                parts=[]
                for j in range(12):
                    mark=rec[count:].numpy()==j
                    parts.append(simple.metrics(pred[mark],target[count:][mark]))
                rows[f"{12*n}_{mode}_{arm}"]=np.array(parts)
        print("target",kind,s,n*12,count,flush=True)
    save(path,signature=code(),**rows)

def score():
    results={}
    for kind in graft.KINDS:
        records=[np.load(ROOT/f"{kind}_{s}.npz") for s in FRESH]
        check(all(np.array_equal(a["signature"],code()) for a in records),"code")
        for n,mode in product((12,96),("cut","plan")):
            x={k:np.stack([r[f"{n}_{mode}_{k}"] for r in records]) for k in ARMS}
            check(all(z.shape==(6,12,10) and np.isfinite(z).all() for z in x.values()),"H scores")
            pairs={}
            for a in ("value","v","out","first"):
                for ref in ["T5",a+"_shift","random"]:
                    pairs[a+"_over_"+ref]=CI((x[ref]-x[a])[...,:4])
            for a in ("except_first","remove_vo","rotate","T5","random"):
                pairs["T6_over_"+a]=CI((x[a]-x["T6"])[...,:4])
            results[f"{kind}_{n}_{mode}"]=dict(means={k:a.mean((0,1)).tolist() for k,a in x.items()},pairs=pairs)
    report("e7",results=results,seeds=list(FRESH),training_subsets=SEEDS*2,blocks=367,files=12,
           columns=["axis","all","no3","under"]+[f"J{i}" for i in range(1,7)],units="mA")

if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":score()
    elif sys.argv[1]=="test":test(sys.argv[2],int(sys.argv[3]))
    else:pretrain(sys.argv[2],int(sys.argv[3]),sys.argv[1])
