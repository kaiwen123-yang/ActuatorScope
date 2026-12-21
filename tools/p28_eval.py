"""Paired evaluation and causal value features. Reveal simulated responses after predictions."""
from pathlib import Path
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p26_train import configure
from p26_model import plain_integrate,altered,tensor,slice_data
from p26_core import labels
from p26_predict import fitted
from p27_eval import load as oldmodel,mean
from p27_model import history
from p27_features import simulate
from p19_bench import digest,store_json
from p28_bank import ROOTS,VIEWS,get
from p28_fit import MODES,SEEDS,load,SIG

NAMES=["grid","longvote","oldvote","oldjoint","fitvote","pairvote","stage","joint","alternate",
       "stage_nominal","paired_update","stage_wrong"]
FIELDS=["dq","q","iq","shaft","regret"]
PANELS=[k+"_"+v for k in ROOTS for v in VIEWS]
HERE=Path(__file__).resolve()
RES=HERE.parents[1]/"results"
CODE={**SIG,HERE.name:digest(HERE)}


def setup(x,d,b):
    out=[];records=[]
    for s in SEEDS:
        nets={}
        for k in MODES:
            nets[k],r=load(b,k,s)
            records.append(r)
        assert next(t["trace"] for t in records if t["cfg"]["task"]=="stage" and t["cfg"]["seed"]==s)[:12]==next(
           t["trace"] for t in records if t["cfg"]["task"]=="pairvote" and t["cfg"]["seed"]==s)[:12]
        for k in ("vote","joint"):
            nets["old"+k]=oldmodel(x,d,s,k)[0]
        nets["longvote"]=fitted(x,"longvote",s)
        out.append(nets)
    return out,records


def norm(w):
    w=w.double().numpy()
    return w/w.sum(1,keepdims=True)


def cost(y,ref):
    return 1000.*np.sqrt(np.mean((y[...,0]-ref[:,None])**2,axis=-1))


def value_inputs(q,costs,paths,w,act,h,g):
    # Candidate cost comparisons may use the complete *predicted* horizon. The
    # physical forecasts themselves do not see other actions or future feedback.
    n=len(q)
    i=q.argmin(1)
    p=paths[...,0]
    d=costs-costs[np.arange(n),:,i][:,:,None]
    pos=q-q[np.arange(n),i,None]
    mu=np.einsum("bw,bwk->bk",w,d)
    sd=np.sqrt(np.einsum("bw,bwk->bk",w,(d-mu[:,None])**2))
    nominal=np.einsum("bw,bwkt->bkt",w,p)
    spread=(np.einsum("bw,bwkt->bkt",w,(p-nominal[:,None])**2).mean(-1)**.5)*1000.
    old=nominal[np.arange(n),i][:,None]
    opp=np.einsum("bw,bwk->bk",w,(d<0).astype(float))
    a=np.stack([q,pos,mu,sd,opp,d.min(1),d.max(1),spread,
               np.sqrt(np.mean((nominal-old)**2,-1))*1000.,g.mean(-1),
               np.einsum("bw,bwk->bk",w,np.abs(paths[...,1]).max(-1)),
               np.einsum("bw,bwk->bk",w,np.abs(paths[...,2]).max(-1))],2)
    summary=np.column_stack([-(w*np.log(w.clip(1.e-20))).sum(1),w.max(1),w[:,4:].sum(1),
                             h["confidence"].numpy()])
    return np.concatenate([a,act[:,:,:,:10].mean(2),act[:,:,:,:6].max(2),
                           np.repeat(summary[:,None],7,1)],axis=2)


@torch.inference_mode()
def predict(d,root,a,bank,models,main):
    cache={}
    for key in ("old","fit","pair") if main else ("pair",):
        inputs=dict(a,extra=bank[key+"_extra"],errors=bank[key+"_errors"])
        raw=simulate(d,inputs,1)
        h=history(dict(inputs,hist=raw["hist"]))
        base=raw["pilot"]
        cache[key]=(inputs,raw,h,base,mean(norm(h["prior"]),base))
    out=[]
    for nets in models:
        preds={};parts={}
        if main:
            base=cache["old"][3]
            preds["grid"]=mean(a["w"],base[:,:4])
            preds["longvote"]=mean(norm(nets["longvote"](cache["old"][2])[0]),base)
        for mode in (["oldvote","oldjoint","fitvote","pairvote","stage","joint","alternate"] if main else ["pairvote"]):
            key="old" if mode.startswith("old") else ("fit" if mode=="fitvote" else "pair")
            u,z,h,base,nom=cache[key]
            w,theta,g=nets[mode](h,tensor(z["action"]))
            w=norm(w);g=g.double().numpy()
            if mode.endswith("vote"):paths=base
            else:
                new=plain_integrate(root,u,altered(u["extra"],theta.numpy()))
                paths=np.concatenate([base[:,:4],new],1)
            amended=mean(w,paths)
            preds[mode]=nom+g[...,None]*(amended-nom)
            if mode=="pairvote":
                q=cost(preds[mode],a["ref"])
                wc=1000*np.sqrt(((base[...,0]-a["ref"][:,None,None])**2).mean(-1))
                feat=value_inputs(q,wc,base,w,z["action"],h,g)
                parts=(w,g)
            if mode=="stage":
                preds["stage_nominal"]=nom+g[...,None]*(mean(w,base)-nom)
                preds["stage_wrong"]=nom+np.roll(g,1,axis=1)[...,None]*(amended-nom)
                w0,g0=parts
                preds["paired_update"]=nom+g0[...,None]*(mean(w0,paths)-nom)
        if main:assert set(preds)==set(NAMES)
        vals={k:(v,cost(v,a["ref"]).argmin(1)) for k,v in preds.items()}
        out.append((vals,feat))
    choices={k:v[3] for k,v in cache.items()}
    return out,choices


def measure(est,truth,main):
    out,choices=est
    x=truth["y"]
    ref=truth["score"]
    n=len(ref)
    val=[];ids=[];pred=[]
    for results,feat in out:
        pred.append(feat)
        v=[];p=[]
        for k in (NAMES if main else ["pairvote"]):
            y,j=results[k]
            e=y-x
            dq=np.sqrt(np.mean((1000*(e[:,1:,:,0]-e[:,:1,:,0]))**2,(1,2)))
            q,i,t=np.sqrt((e**2).mean((1,2))).T
            v.append(np.column_stack([dq,q*1000,i,t,ref[np.arange(n),j]-ref.min(1)]));p.append(j)
        val.append(np.stack(v));ids.append(np.stack(p))
    # Hindsight coverage is reported separately and never enters the model.
    cov=[]
    for worlds in choices.values():
        e=1000.*(worlds[...,0]-x[:,None,:,:,0])
        dx=e[:,:,1:]-e[:,:,:1]
        per=np.sqrt((dx**2).mean((2,3)))
        separate=np.sqrt((dx**2).mean(3).min(1).mean(1))
        cov.append(np.column_stack([per.min(1),separate,per.mean(1)]))
    return dict(values=np.stack(val),picks=np.stack(ids),features=np.stack(pred),cover=np.stack(cov),actual=ref)


def worker(job):
    x,d,b,panel,lo=job
    configure(5101)
    nets,rec=setup(x,d,b)
    rows=[]
    main=panel.split("_")[0] in ("first","repeat")
    for j in range(lo,lo+128,32):
        root,k,a,bank=get(x,d,b,panel,j)
        keys=[name for name in bank if name.endswith(("_extra","_errors"))]
        forecasts=[]
        for l in range(0,256,16):
            sl=slice(l,l+16)
            forecasts.append(predict(d,root,slice_data(a,sl),{n:bank[n][sl] for n in keys},nets,main))
        y=labels(root,k,j)
        rows.extend(measure(z,slice_data(y,slice(l*16,l*16+16)),main) for l,z in enumerate(forecasts))
        print(panel,j,flush=True)
    p=b/"cache"/f"score_{panel}_{lo}.npz"
    dims=dict(values=2,picks=2,cover=1,features=1,actual=0)
    np.savez_compressed(p,**{k:np.concatenate([row[k] for row in rows],i).astype("u1" if k=="picks" else ("d" if k in ("features","actual") else "f"))
                             for k,i in dims.items()})
    return p,rec


def collect(b,paths,rec):
    for idx,panel in enumerate(PANELS):
        data=[np.load(p,allow_pickle=False) for p in paths[2*idx:2*idx+2]]
        out=b/"cache"/f"risk_{panel}.npz"
        feat=np.concatenate([v["features"] for v in data],1)
        actual=np.concatenate([v["actual"] for v in data],0)
        picks=np.concatenate([v["picks"] for v in data],2)
        assert np.isfinite(feat).all() and np.isfinite(actual).all()
        assert np.array_equal(feat[:,:,:,0].argmin(2),picks[:,NAMES.index("pairvote") if idx>=4 else 0])
        np.savez_compressed(out,feat=feat,actual=actual)
    values=[];cover=[];ids=[];diags=[]
    for i,panel in enumerate(PANELS[4:]):
        raw=[np.load(p,allow_pickle=False) for p in paths[8+2*i:10+2*i]]
        z=np.concatenate([v["values"] for v in raw],2)
        values.append(z);ids.append(np.concatenate([v["picks"] for v in raw],2))
        cover.append(np.concatenate([v["cover"] for v in raw],1))
        aux=[]
        for j in range(0,256,32):
            with np.load(b/"cache"/f"{panel}_{j:04d}.npz",allow_pickle=False) as t:
                aux.append(np.stack([t[k+"_diag"] for k in ("old","fit","pair")]))
        diags.append(np.concatenate(aux,1))
    v=np.stack(values)
    path=b/"export/p28_world.npz"
    assert not path.exists()
    np.savez_compressed(path,metrics=v.mean(1,dtype=float).astype("f"),picks=np.stack(ids),
          seed_means=v.mean(3,dtype=float),cover=np.stack(cover),diag=np.stack(diags).astype("f"),
          individual=v[:,:,:,:,[0,4]])
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,training=19122001,
        panels=PANELS[4:],roots=ROOTS,fields=FIELDS,methods=NAMES,seeds=list(SEEDS),models=rec,
        bank=[digest(b/"cache"/f"{k}_{j:04d}.json") for k in PANELS for j in range(0,256,32)],
        risk={k:digest(b/"cache"/f"risk_{k}.npz") for k in PANELS},hardware=False))
    print("PASS paired P28 worlds",v.shape)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=12)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:
        configure(5101)
        roots,n,obs,bank=get(a.x,a.d,a.b,"train",0)
        nets,_=setup(a.x,a.d,a.b)
        sl=slice(0,8)
        inp=slice_data(obs,sl)
        par={k:v[sl] for k,v in bank.items()}
        old=predict(a.d,roots,inp,par,nets,True)
        inp["plan"][:,2,110:]+=.06
        inp["plan"][:,3]+=.01
        inp["ref"][:]=.123
        alt=predict(a.d,roots,inp,par,nets,True)
        for (before,_),(after,_) in zip(old[0],alt[0]):
            # The deliberately shifted negative control must violate candidate isolation.
            assert np.max(np.abs(before["stage_wrong"][0][:,4,:110]-after["stage_wrong"][0][:,4,:110]))>1.e-7
            for name in NAMES:
                if name=="stage_wrong":continue
                for j in (0,1,2,4,5,6):
                    np.testing.assert_allclose(before[name][0][:,j,:110],after[name][0][:,j,:110],atol=1.e-7,err_msg=f"{name} plan {j}")
        print("PASS unaffected candidate prefixes, all usable methods and seeds, shifted control detected")
    else:
        tasks=[(a.x,a.d,a.b,panel,lo) for panel in PANELS for lo in (0,128)]
        with ProcessPoolExecutor(a.jobs) as pool:r=list(pool.map(worker,tasks))
        assert all(t[1]==r[0][1] for t in r)
        collect(a.b,[z[0] for z in r],r[0][1])
