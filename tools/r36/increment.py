"""D14. Fair frozen-trunk increments above local current features, no lookahead."""
import torch as t
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import pilot, simple as b, longrun as lr, decorrelate as dc
from evidence import CI
from common import *

ROOT=RUN/"dr/d14"
ROOT.mkdir(exist_ok=True,parents=True)
ARMS=("random","T5","T6","rotate")
MODES=("direct","history","combined","history_oof","combined_oof")

def local(z,y,mask):
    return np.column_stack([b.ridge(z[:,j],y[:,j],mask,.1) for j in range(6)])

def norm(z,mask):
    return b.scale(z,mask).clip(-4,4)

def signature():
    return np.array([sha(Path(i)) for i in (__file__,b.__file__,pilot.__file__,lr.__file__,dc.__file__)])

def frozen(kind,s,arm):
    pilot.seed_all(s)
    model=pilot.Shared(kind)
    if arm=="rotate":
        f=RUN/"dr/d3"/f"source_{kind}_{s}_{arm}.pt"
        obj=t.load(f,weights_only=True,map_location="cpu")
        check(obj["meta"]["code"]==dc.sig() and obj["meta"]["K"]==sha(DATA/"K.npz"),"rotate")
        check(obj["meta"]["variant"]==kind and obj["meta"]["seed"]==s and obj["meta"]["arm"]==arm,"source")
        model.load_state_dict(obj["state"])
    elif arm!="random":
        model.load_state_dict(lr.source(kind,s,arm,False)[0])
    return model.eval()

@t.inference_mode()
def run(j):
    t.set_num_threads(1)
    path=ROOT/f"{j}.npz"
    if path.exists():
        check(np.array_equal(np.load(path)["signature"],signature()),"stale")
        return j
    ft,fv,fold=b.groups()
    tr=b.load("train");va=b.load("validation")
    train=ft[tr[-1]]!=j
    test=fv[va[-1]]==j
    x,u,y,ids=[np.concatenate([a[train],v[test]]) for a,v in zip(tr,va)]
    keep=np.arange(len(y))<train.sum()
    z=b.make(x,u)
    ref=np.load(DATA/"H_train.npz")
    group=np.where(ft[ref["rec"]]!=j)[0]
    tx,tu=(t.from_numpy(ref[p][group]) for p in ("x","u"))
    sx=tx.square().mean((0,2)).sqrt().clamp_min(1e-5)
    su=tu.square().mean(0).sqrt().clamp_min(1e-5)
    X=t.from_numpy(x).float()
    U=t.from_numpy(np.stack([u+x[:,:,-1,1],u,x[:,:,-1,3],np.full_like(u,.05)],-1)).float()
    sig=pilot.odds(X)[0]
    X=(X/sx[:,None]).clamp(-12,12)
    U=(U/su).clamp(-12,12)
    bases={};results={}
    def add(k,v):
        results.setdefault(k,[]).append(b.metrics(v[~keep],y[~keep]))
    for key in ("history","combined"):
        v=z[key]
        a=norm(v,keep)
        base=local(a,y,keep)
        add(key,base)
        cross=base.copy()
        for f in range(4):
            idx=keep&(fold[ids]==f)
            mask=keep&~idx
            check(len(np.unique(ids[mask]))==66 and not np.intersect1d(ids[mask],ids[idx]).size,"OOF")
            cross[idx]=local(norm(v,mask),y,mask)[idx]
        bases[key]=(a,base,cross)
    for kind,arm,s in product(("signed","plain"),ARMS,SEEDS):
        model=frozen(kind,s,arm)
        feat=t.cat([model(X[g:g+128],U[g:g+128],sig[g:g+128]) for g in range(0,len(x),128)])
        f=norm(feat.numpy().astype(float),keep)
        def record(tag,v):add(kind+"_"+arm+"_"+tag,v)
        record("direct",local(f,y,keep))
        for name,(a,base,cross) in bases.items():
            record(name,local(np.concatenate([a,f],2),y,keep))
            record(name+"_oof",base+local(f,y-cross,keep))
        print("finished",j,kind,arm,s,flush=True)
    save(path,signature=signature(),**{k:np.array(v) for k,v in results.items()})
    return j

def score():
    files=[np.load(ROOT/f"{j}.npz") for j in range(12)]
    check(all(np.array_equal(f["signature"],signature()) for f in files),"lineage")
    d={k:np.stack([f[k] for f in files],1) for k in files[0].files if k!="signature"}
    prev=json.loads((OUT/"d12.json").read_text())
    for name in ("history","combined"):
        np.testing.assert_allclose(d[name].mean((0,1)),prev["means"]["direct_"+name],atol=1e-7)
    check(all(np.isfinite(a).all() and a.shape[1:]==(12,10) for a in d.values()),"shape")
    pairs={}
    for kind,mode in product(("signed","plain"),MODES):
        k=kind+"_T6_"+mode
        check(d[k].shape[0]==3,"seeds")
        for ref in ["history","combined",*(kind+"_"+a+"_"+mode for a in ("T5","random","rotate"))]:
            pairs[k+"_over_"+ref]=CI((d[ref]-d[k])[:,:,:4])
        if kind=="signed":
            pairs[k+"_over_plain"]=CI((d["plain_T6_"+mode]-d[k])[:,:,:4])
    report("d14",folds=12,blocks=367,features=288,means={k:a.mean((0,1)).tolist() for k,a in d.items()},
      pairs=pairs,columns=prev["units"],paired_columns=prev["units"][:4])

if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",12))) as p:
        print(list(p.map(run,range(12))))
    score()
