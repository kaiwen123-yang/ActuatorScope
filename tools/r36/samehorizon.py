"""D17. D16 readout on H at the same nominal 100 and 200 ms horizons. Whole motion family excluded."""
import torch as t
import pilot, probe
from common import *
from itertools import product
from evidence import CI
import sys

ROOT=RUN/"dr/d17v2"
ROOT.mkdir(exist_ok=True,parents=True)
ARMS=("random","T5","T6","rotate")
def shapes(part,span):
    keep=[];off=0
    for f in sorted((DATA/"h/dev108"/part).glob("*/command.npz")):
        with np.load(f) as a:
            ix=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                      a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)[3]
        keep.extend(off+np.flatnonzero(ix[span-1:]-ix[:1-span]==span-1))
        off+=len(ix)
    return t.tensor(keep,device="cuda")

def ridge(x,y,n):
    # six independent fits in parallel
    z=x.transpose(0,1).double()
    a=z[:,:n]
    z=((z-a.mean(1,keepdim=True))/a.std(1,keepdim=True).clamp_min(1e-6)).clamp(-5,5)
    a=z[:,:n]
    b=y[:n].T.unsqueeze(2)
    g=a.transpose(1,2)@a
    g.diagonal(dim1=1,dim2=2).add_(n*.1)
    mu=b.mean(1,keepdim=True)
    w=t.linalg.solve(g,a.transpose(1,2)@(b-mu))
    pred=(z[:,n:]@w+mu).squeeze(2).T
    err=1000*(pred-y[n:]).abs()
    return t.cat([err.mean().view(1),err.mean(0)]).cpu().numpy()

@t.inference_mode()
def run(seed):
    verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.23)
    train=pilot.sample("H_train")
    val=pilot.sample("H_validation")
    tf=t.tensor(np.load(DATA/"families_train.npz")["family"],device="cuda")[train[-1]]
    vf=t.tensor(np.load(DATA/"families_validation.npz")["family"],device="cuda")[val[-1]]
    idx={h:(shapes("train",h),shapes("validation",h)) for h in (2,4)}
    for h,(a,b) in idx.items():
        for data,ids in ((train,a),(val,b)):
            check((data[-1][ids]==data[-1][ids+h-1]).all().item(),"continuity")
    nets={m+"_"+a:probe.frozen(m,seed,a) for m,a in product(("plain","signed"),ARMS)}
    for j in range(12):
        path=ROOT/f"{seed}_{j}.npz"
        if path.exists():
            check(np.load(path)["digest"].item()==sha(Path(__file__)),"version")
            continue
        fit=t.nonzero(tf!=j).flatten();test=t.nonzero(vf==j).flatten()
        check(len(t.unique(train[-1][fit]))==88 and len(t.unique(val[-1][test]))==1,"split")
        sx,su,_=pilot.scales(train,fit)
        x,u,y=[t.cat((a,b)) for a,b in zip(train[:3],val[:3])]
        X=(x/sx[:,None]).clamp(-12,12);U=(u/su).clamp(-12,12)
        m=pilot.odds(x)[0]
        v=x[:,:,[-1,-3,-5]].double()
        C=v[...,3]
        raw=t.cat([C,v[...,1],-t.diff(v[...,5],dim=-1),u[:,:,1:2].double()],2)
        values={};counts=[]
        cuts={}
        for h,(a,b) in idx.items():
            tr=a[tf[a]!=j];va=b[vf[b]==j]+len(train[-1])
            keep=t.cat([tr,va])
            end=keep+h-1
            goal=(y[end,:,1]+u[end,:,2]).double()-C[keep,:,0]
            counts.append([len(tr),len(va)])
            cuts[h]=(keep,goal,len(tr))
            values[str(h)+"_current"]=ridge(C[keep],goal,len(tr))
            values[str(h)+"_raw"]=ridge(raw[keep],goal,len(tr))
        rows=t.cat([fit,test+len(train[-1])])
        check(rows.unique().numel()==len(rows),"combined offsets")
        for keep,_,n in cuts.values():
            check(t.isin(keep[:n],fit).all() and t.isin(keep[n:]-len(train[-1]),test).all(),"feature indices")
        for key,net in nets.items():
            z=t.full((len(x),6,pilot.WIDTH),float("nan"),device="cuda")
            for batch in rows.split(2048):
                z[batch]=net(X[batch],U[batch],m[batch])
            for h,(keep,g,n) in cuts.items():
                check(t.isfinite(z[keep]).all().item(),"unwritten feature")
                values[str(h)+"_"+key]=ridge(t.cat([raw[keep],z[keep].double()],2),g,n)
        if j==0 and key=="signed_rotate":
            # Rescore one held trajectory on a separate forward pass without combined indexing.
            direct=net(X[test+len(train[-1])],U[test+len(train[-1])],m[test+len(train[-1])])
            t.testing.assert_close(z[test+len(train[-1])],direct,atol=2e-5,rtol=2e-4)
        save(path,digest=np.array(sha(Path(__file__))),counts=np.array(counts),**values)
        print("complete",seed,j,counts,flush=True)

def score():
    verify()
    results={}
    for h,i in ((2,0),(4,1)):
        packs=[[np.load(ROOT/f"{s}_{j}.npz") for j in range(12)] for s in SEEDS]
        check(all(f["digest"].item()==sha(Path(__file__)) for group in packs for f in group),"source")
        total=sum(int(x["counts"][i,1]) for x in packs[0])
        check(total==(5933 if h==2 else 5907),"D13 cuts")
        key=str(h)+"_"
        v={k[2:]:np.array([[f[k] for f in group] for group in packs]) for k in packs[0][0].files if k.startswith(key)}
        check(len(v)==10 and all(a.shape==(3,12,7) and np.isfinite(a).all() for a in v.values()),"complete")
        pairs={}
        for m in ("plain","signed"):
            for a in ("current","raw",m+"_random",m+"_T5",m+"_rotate"):
                pairs[m+"_over_"+a]=CI(v[a]-v[m+"_T6"])
        pairs["signed_over_plain"]=CI(v["plain_T6"]-v["signed_T6"])
        pairs["interaction"]=CI(v["signed_T5"]-v["signed_T6"]-v["plain_T5"]+v["plain_T6"])
        results[str(h*50)]=dict(means={k:z.mean((0,1)).tolist() for k,z in v.items()},pairs=pairs,windows=total)
    report("d17",results=results,files=12,units="mA",columns=["all"]+[f"J{j}" for j in range(1,7)])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
