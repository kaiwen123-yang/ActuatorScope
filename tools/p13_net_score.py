"""CPU/NumPy audit of released simulation statistics. Seeds are repeats, not subjects."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[1]/"results"


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name,rows,write):
    path=OUT/f"p13_{name}.csv"
    if write:
        with path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k:f"{v:.10g}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    with path.open(encoding="utf-8") as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(rows)
    for a,b in zip(saved,rows):
        assert set(a)==set(b)
        for k,v in b.items():
            if isinstance(v,(float,np.floating)):
                assert abs(float(a[k])-v)<2.e-8*max(1,abs(v)),(name,k,a[k],v)
            else:
                assert a[k]==str(v),(name,k,a[k],v)
    print("PASS",name,len(saved))


def intervals(values):
    # Last dimensions are channels. Each row is ONE independent parent.
    n=len(values)
    x=values.reshape(n,-1)
    rng=np.random.default_rng(111217)
    out=[]
    for _ in range(40):
        draws=rng.integers(n,size=(250,n))
        counts=np.bincount((draws+np.arange(250)[:,None]*n).ravel(),minlength=250*n)
        out.append((counts.reshape(250,n)@x)/n)
    return np.quantile(np.concatenate(out),[.025,.975],axis=0).reshape((2,)+values.shape[1:])


def load(name):
    cfg=json.loads((OUT/f"p13_{name}_receipt.json").read_text())
    path=OUT/f"p13_{name}_stats.npz"
    logs=OUT/f"p13_{name}_curves.csv"
    assert hash_file(path)==cfg["stats"] and hash_file(logs)==cfg["curves"]
    assert cfg["seeds"]==[5101,5102,5103] and not cfg["hardware"]
    with np.load(path,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    labels=data.pop("labels").tolist()
    assert labels[:2]==["gn","signed"] and set(labels[2:])==set(cfg["models"])
    with logs.open() as f:
        curves=list(csv.DictReader(f))
    assert len(curves)==10*(len(labels)-2)
    runs={}
    for key in labels[2:]:
        c=cfg["models"][key]["config"]
        assert c["steps"]==1280 and c["batch"]==32 and not c["hardware"]
        assert key==c["kind"]+"_"+str(c["seed"])
        assert runs.setdefault(c["seed"],c["sample"])==c["sample"]
        rows=[r for r in curves if r["kind"]+"_"+r["seed"]==key]
        assert [int(r["step"]) for r in rows]==list(range(128,1281,128))
        for r in rows:
            assert all(np.isfinite(float(r[k])) for k in ("gradient","train","position","regret","effect"))
    return labels,data


def metrics(z,panel,labels):
    n={"V":1024,"H":4096}[panel]
    y,p,m,votes=[z[panel+"_"+s] for s in ("actual","pick","metrics","votes")]
    assert y.shape==(n,49) and p.shape==(n,len(labels)) and m.shape==(n,len(labels),4)
    assert votes.shape==(n,2,4) and p.max()<49 and votes.max()<49
    assert np.isfinite(y).all() and np.isfinite(m).all() and m.min()>=0
    assert m[:,:,3].max()<=1.000001 and np.all(m[:,:2,3]==0)
    cost=np.take_along_axis(y,p,axis=1)
    regret=cost-y.min(1,keepdims=True)
    return y,p,votes,np.concatenate((m.astype(float),regret[:,:,None],cost[:,:,None]),2)


def evaluate(add,write,mismatch=False,secant=False):
    assert sum((add,mismatch,secant))<=1
    labels,data=load("secant" if secant else "mismatch" if mismatch else "net")
    if add:
        extra,x=load("posterior")
        for panel in ("V","H"):
            for key in ("actual","votes"):
                np.testing.assert_array_equal(x[panel+"_"+key],data[panel+"_"+key])
            for key in ("pick","metrics"):
                k=panel+"_"+key
                np.testing.assert_allclose(data[k][:,:2],x[k][:,:2],atol=2.e-5)
                data[k]=np.concatenate([data[k],x[k][:,2:]],1)
        labels.extend(extra[2:])
    assert len(labels)==(47 if add else 17 if secant else 23 if mismatch else 29)
    groups={k:[j] for j,k in enumerate(labels)}
    for i in range(2,len(labels),3):
        key=labels[i].rsplit("_",1)[0]
        assert labels[i:i+3]==[key+"_"+str(s) for s in range(5101,5104)]
        groups[key]=[i,i+1,i+2]
    primary="evidence" if add else "bridge" if (mismatch or secant) else "projected"
    rows,pairs,strata=[],[],[]
    for panel in ("V","H"):
        y,p,votes,values=metrics(data,panel,labels)
        voted=np.take_along_axis(y[:,None,:],votes,axis=-1)
        for task in range(5):
            idx=np.arange(len(y))
            idx=idx[(idx//8)%4==task-1] if task else idx
            parent_n=len(idx)//8
            bygroup={key:values[idx][:,ii].mean(1) for key,ii in groups.items()}
            for key,ii in groups.items():
                q=bygroup[key]
                pos,eff,center,tv,r,track=q.mean(0)
                moves=p[idx][:,ii]!=p[idx,1:2]
                change=values[idx][:,ii,4]-values[idx,1:2,4]
                rows.append(dict(panel=panel,task=task,model=key,parents=parent_n,segments=len(idx),
                      seeds=len(ii),position=pos,effect=eff,centered=center,tv=tv,regret=r,tracking=track,
                      mean_top1pct=np.sort(q[:,4])[-int(np.ceil(len(q)*.01)):].mean(),
                      pair_switches_vs_signed=int(moves.sum()),first_switches_vs_signed=int(
                          (p[idx][:,ii]//7!=p[idx,1:2]//7).sum()),wins=int((change< -1.e-8).sum()),
                      harms=int((change>1.e-8).sum()),benefit=float(-change.clip(max=0).sum()/len(ii)),
                      harm=float(change.clip(min=0).sum()/len(ii))))
            comparisons=[(primary,k) for k,ii in groups.items() if (len(ii)==3 or k in ("gn","signed")) and k!=primary]
            comparisons+= [("signed","gn")]
            delta=np.stack([(bygroup[a]-bygroup[b])[:,[0,1,2,4]] for a,b in comparisons],1)
            delta=delta.reshape(parent_n,8,len(comparisons),4).mean(1)
            ci=intervals(delta)
            for j,(a,b) in enumerate(comparisons):
                for k,metric in enumerate(("position","effect","centered","regret")):
                    diff=delta[:,j,k]
                    loo=(diff.sum()-diff)/(parent_n-1)
                    pairs.append(dict(panel=panel,task=task,method=a,comparison=b,metric=metric,parents=parent_n,
                         mean=diff.mean(),low=ci[0,j,k],high=ci[1,j,k],loo_min=loo.min(),loo_max=loo.max(),
                         win=int((diff< -1.e-8).sum()),loss=int((diff>1.e-8).sum())))
            for j,baseline in enumerate(("gn","signed")):
                miss=voted[idx,j].min(1)-y[idx].min(1)>1.e-8
                same=np.ptp(votes[idx,j].astype(int),axis=1)==0
                for group,mask in (("miss",miss),("hit",~miss),("agree_miss",miss&same)):
                    if not mask.any():
                        continue
                    for k in (baseline,primary):
                        ii=groups[k]
                        r=values[idx[mask]][:,ii,4]
                        strata.append(dict(panel=panel,task=task,voters=baseline,group=group,model=k,
                             segments=int(mask.sum()),parents=len(np.unique(idx[mask]//8)),seeds=len(ii),
                             oracle_hits=int((r<=1.e-8).sum()),regret=r.mean(),worst=r.max()))
    name="posterior" if add else "secant" if secant else "mismatch" if mismatch else "net"
    if mismatch or secant:
        for row in rows+pairs+strata:
            if row["panel"]=="H":
                row["panel"]="HM"
    table(name+"_summary",rows,write)
    table(name+"_pairs",pairs,write)
    table(name+"_support",strata,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--posterior",action="store_true")
    cli.add_argument("--mismatch",action="store_true")
    cli.add_argument("--secant",action="store_true")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    evaluate(args.posterior,args.write,args.mismatch,args.secant)
