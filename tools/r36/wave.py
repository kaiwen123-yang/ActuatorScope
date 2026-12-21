"""D16. Hold out the entire AK waveform from all K training including scales."""
import torch as t
from common import *
from itertools import product
import pilot, longrun as lr, decorrelate as dc, simple
import sys

ROOT=RUN/"dr/d16"
ROOT.mkdir(exist_ok=True,parents=True)
ARMS=("random","T5","aligned","rotate")
WAVES=("to_chirp","to_multisine")
def code():
    return np.array([sha(Path(k)) for k in (__file__,pilot.__file__,dc.__file__,simple.__file__,lr.__file__)])

def trunk(m,s,wave,arm,K,fit,S):
    pilot.seed_all(s)
    model=pilot.Shared(m).cuda()
    if arm=="random":return model.eval()
    if arm=="T5":
        model.load_state_dict(lr.source(m,s,arm,False)[0])
        return model.eval()
    path=ROOT/f"{m}_{s}_{wave}_{arm}.pt"
    base=RUN/"models"/f"{m}_{s}_root.pt"
    sig=dict(code=code().tolist(),root=sha(base),K=sha(DATA/"K.npz"),S=sha(DATA/"S.npz"),
             records=K[-1][fit].unique().tolist(),arm=arm,variant=m,seed=s)
    if path.exists():
        obj=t.load(path,map_location="cpu",weights_only=True)
        check(obj["sig"]==sig,"cached")
        model.load_state_dict(obj["net"])
        return model.eval()
    orig=t.load(base,map_location="cpu",weights_only=True)
    check(orig["sig"]["code"]==sha(Path(pilot.__file__)) and set(orig["sig"]["sources"])=={"S","P"},"no prior K")
    model.load_state_dict(orig["state"])
    train=[a[fit] for a in K]
    z,_,r=pilot.panel("K",base=train)
    check(len(r.unique())==3 and set(r.tolist())==set(sig["records"]),"three traces only")
    aug=dc.altered(z,r,arm)
    pilot.seed_all(s+100)
    head=pilot.Head(1).cuda()
    sequence=["S" if j%2 else "K" for j in range(pilot.ADD)]
    pilot.fit(model,head,{"K":(aug,None),"S":(S,None)},sequence,pilot.SRC_BATCH,s+200)
    tmp=path.with_suffix(".part")
    t.save(dict(sig=sig,net=pilot.cpu_state(model)),tmp);tmp.replace(path)
    return model.eval()

@t.inference_mode()
def features(model,inputs):
    x,u,k=inputs
    return t.cat([model(x[i:i+1024],u[i:i+1024],k[i:i+1024]) for i in range(0,len(x),1024)])[:,0].cpu().numpy().astype(float)

def run(s):
    verify()
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.12)
    K=pilot.sample("K")
    S=pilot.panel("S")[0]
    ids=K[-1].cpu().numpy()
    check(np.array_equal(np.bincount(ids),[2714]*3+[1714]*3),"continuous K")
    y=(K[2][:,0,1]+K[1][:,0,2]).cpu().numpy().astype(float)
    x=K[0][:,0].cpu().numpy().astype(float)
    delta=K[1][:,0,1].cpu().numpy().astype(float)
    v=x[:,[-1,-6,-11]]
    C=v[:,:,3]
    M=np.column_stack([v[:,:,1],-np.diff(v[:,:,5],axis=1),delta])
    raw=np.column_stack([C,M])
    output={}
    for wave in WAVES:
        use=(ids>=3) if wave=="to_chirp" else (ids<3)
        fit=t.from_numpy(np.flatnonzero(use)).cuda()
        pack=pilot.panel("K",fit=fit,base=K)[0][:3]
        def probe(add):
            rows=[]
            for horizon in (1,5,10):
                k=np.arange(len(y)-horizon+1)
                k=k[ids[k]==ids[k+horizon-1]]
                mask=use[k]
                goal=y[k+horizon-1]-C[k,0]
                inp=np.column_stack([simple.scale(f[k],mask).clip(-5,5) for f in add])
                pred=simple.ridge(inp,goal,mask,.1)
                err=1000*np.abs(goal-pred)
                rows.append([err[ids[k]==j].mean() for j in np.unique(ids[k][~mask])])
            return np.array(rows)
        output[wave+"_current"]=probe([C])
        output[wave+"_raw"]=probe([raw])
        for m,arm in product(("plain","signed"),ARMS):
            net=trunk(m,s,wave,arm,K,fit,S)
            z=features(net,pack)
            output[wave+"_"+m+"_"+arm]=probe([raw,z])
            print(wave,m,arm,s,output[wave+"_"+m+"_"+arm].mean(1),flush=True)
    save(ROOT/f"{s}.npz",**output,signature=code())

def score():
    verify()
    packs=[np.load(ROOT/f"{s}.npz") for s in SEEDS]
    check(all(np.array_equal(a["signature"],code()) for a in packs),"signatures")
    table={}
    for wave in WAVES:
        data={k[len(wave)+1:]:np.stack([a[k] for a in packs]) for k in packs[0].files if k.startswith(wave+"_")}
        check(len(data)==10 and all(a.shape==(3,3,3) and np.isfinite(a).all() for a in data.values()),"shape")
        pairs={}
        for m in ("plain","signed"):
            for k in ("raw",m+"_rotate",m+"_T5",m+"_random"):
                change=data[k]-data[m+"_aligned"]
                pairs[m+"_over_"+k]={"gain":change.mean((0,2)).tolist(),"seeds":change.mean(2).tolist(),
                    "traces":change.mean(0).tolist()}
        table[wave]=dict(means={k:v.mean((0,2)).tolist() for k,v in data.items()},pairs=pairs)
    report("d16",units="mA",results=table,models=24,horizons_ms=[20,100,200],test_traces_each=3)
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
