"""Post-hoc safeguards for OOD fixed-feature regressors. Same 12 folds as D9."""
import torch as t
from probe import segments,stream,ridge,features,frozen,metrics
import pilot,roll
from common import *
from evidence import CI
from itertools import product
import sys
OUTD=RUN/"dr/d10"
OUTD.mkdir(exist_ok=True)
SOURCES=("random","T5","T6","rotate","Ktime","lag")
MODES=("concat","clip","reridge","residual","local","trust","pool")

def solve(z,y,mask,rho=.01):
    f=z[mask];a=y[mask];m=a.mean(0);b=f.T@f
    b.diagonal().add_(rho*len(f))
    return z@t.linalg.solve(b,f.T@(a-m))+m

@t.inference_mode()
def run(seed):
    verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.21)
    train=pilot.sample("H_train");val=pilot.sample("H_validation")
    tf=t.tensor(np.load(DATA/"families_train.npz")["family"],device="cuda")
    vf=t.tensor(np.load(DATA/"families_validation.npz")["family"],device="cuda")
    tr=segments(train);va=t.tensor(roll.select(),device="cuda")
    models={m+"_"+a:frozen(m,seed,a) for m,a in product(("plain","signed"),SOURCES)}
    orig=np.load(RUN/"dr/d9"/f"{seed}.npz")
    out={};srcs=[];authority=[]
    for label in range(12):
        fit=t.nonzero(tf[train[-1]]!=label).flatten()
        sub=tr[tf[train[-1][tr[:,0]]]!=label]
        hold=va[vf[val[-1][va[:,0]]]==label]
        x,u,d,y=[t.cat([a,b]) for a,b in zip(stream(train,sub),stream(val,hold))]
        check((tf[train[-1][sub]]!=label).all().item(),"family")
        y=y.double()
        keep=t.arange(len(y),device="cuda")<len(sub)
        sx,su,_=pilot.scales(train,fit)
        X=(x/sx[:,None]).clamp(-12,12);U=(u/su).clamp(-12,12)
        sig=pilot.odds(x)[0]
        raw=features(t.cat([x.flatten(1),d[:,:6]],1),keep)
        base=solve(raw,y,keep)
        res=y-base
        test=y[~keep]
        o=metrics(base[~keep].clamp_min(0),test)
        np.testing.assert_allclose(o,orig["at_cut_raw"][label],rtol=1.e-6,atol=1.e-5)
        out.setdefault("raw",[]).append(o)
        # Only measured history and the submitted first goal define departure from the fit range.
        axis_speed=t.maximum(x[...,2].abs().amax(2),u[...,1].abs())
        axis_train=axis_speed[keep].amax(0)
        novelty=(axis_speed/(axis_train+1e-5)).amax(1)>1.25
        authority.append([int(novelty[~keep].sum()),len(hold),int((axis_train<1.e-6).sum())])
        lev=[]
        for k,v in models.items():
            feat=t.cat([v(X[j:j+512],U[j:j+512],sig[j:j+512]) for j in range(0,len(y),512)])
            h=features(feat.flatten(1),keep)
            cat=t.cat([raw,h],1)
            clip=h.clamp(-4,4)
            pred=solve(cat,y,keep)
            bounded=solve(t.cat([raw,clip],1),y,keep)
            strong=solve(cat,y,keep,.1)
            corr=solve(clip,res,keep,.1)
            local=t.cat([solve(clip[:,j*128:(j+1)*128],res[:,j:j+1],keep,.1) for j in range(6)],1)
            trust=t.where(novelty[:,None],t.zeros_like(corr),corr)
            pool=solve(clip.view(-1,128),res.flatten()[:,None],keep.repeat_interleave(6),.1).view(-1,6)
            choices=(pred,bounded,strong,base+corr,base+local,base+trust,base+pool)
            for mode,z in zip(MODES,choices):
                s=metrics(z[~keep].clamp_min(0),test)
                if mode=="concat":
                    np.testing.assert_allclose(s,orig["at_cut_"+k][label],rtol=5e-5,atol=5e-4)
                out.setdefault(k+"_"+mode,[]).append(s)
            lev.append([float(h[~keep].abs().max()),float((h[~keep].abs()>4).double().mean()),float(h[~keep].abs().mean())])
        srcs.append(lev)
        print("checked",seed,label,len(hold),flush=True)
    save(OUTD/f"{seed}.npz",signature=np.array(sha(Path(__file__))),lev=np.asarray(srcs),names=np.array(list(models)),
          flags=np.asarray(authority),**{k:np.array(v) for k,v in out.items()})

def score():
    files=[np.load(OUTD/f"{s}.npz") for s in SEEDS]
    check(all(f["signature"].item()==sha(Path(__file__)) for f in files),"code")
    keys=files[0]["names"]
    data={k:np.stack([a[k] for a in files])[:,:,:3] for k in files[0].files if k=="raw" or k.startswith(("signed_","plain_"))}
    check(all(a.shape==(3,12,3) and np.isfinite(a).all() for a in data.values()),"size")
    means={k:a.mean((0,1)).tolist() for k,a in data.items()}
    blocks={k:a.mean(0)[:,1].tolist() for k,a in data.items() if k.startswith("signed_T6") or k=="raw"}
    pairs={}
    for kind,mode in product(("signed","plain"),MODES):
        target=data[kind+"_T6_"+mode]
        for ref in ("raw","T5","rotate","random","lag","Ktime"):
            pairs[kind+"_"+mode+"_over_"+ref]=CI((data["raw" if ref=="raw" else kind+"_"+ref+"_"+mode]-target))
    lev=np.stack([a["lev"] for a in files]).mean(0)
    report("d10",folds=12,blocks=367,comparisons=pairs,means=means,all_peak_by_task=blocks,
           flags=files[0]["flags"].tolist(),max_abs_z={k:lev[:,j,0].tolist() for j,k in enumerate(keys)},
           columns=["axis_mean_mA","all_mA","noJ3_mA"])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
