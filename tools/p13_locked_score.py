"""NumPy verification of the frozen shared-offset experiment, no raw labels required."""
import argparse
import json
import numpy as np
from p13_net_score import OUT,table,hash_file,intervals


def read():
    cfg=json.loads((OUT/"p13_locked_receipt.json").read_text())
    source=OUT/"p13_locked_stats.npz"
    assert hash_file(source)==cfg["output"]
    lock=cfg["lock"]
    assert lock["parents"]==[128,1024] and lock["rank"]==117
    assert (lock["calibration_root"],lock["evaluation_root"])==(13121693,13121692)
    previous=json.loads((OUT/"p13_mismatch_receipt.json").read_text())["models"]
    assert lock["sha"]=={k:v["hashes"]["last.pt"] for k,v in previous.items()}
    with np.load(source,allow_pickle=False) as z:
        labels=z["labels"].tolist()
        assert labels[:3]==["gn","signed","bridge_5101"] and len(labels)==23
        parts=[]
        for name,n in (("C",1024),("R",8192)):
            y,p,m,v,j=[z[f"{name}_{x}"] for x in ("actual","pick","metrics","votes","bridge")]
            assert p.shape==(n,len(labels)) and y.shape==j.shape==(n,49) and m.shape==(n,len(labels),4)
            assert v.shape==(n,2,4) and v.max()<49 and p.max()<49
            assert np.isfinite(y).all() and np.isfinite(m).all() and np.isfinite(j).all()
            assert np.array_equal(j.argmin(1),p[:,2])
            d=j[np.arange(n),p[:,0]].astype(float)-j.min(1)
            costs=np.take_along_axis(y,p,1)
            regret=costs-y.min(1,keepdims=True)
            gap=d-(costs[:,0]-costs[:,2])
            parts.append((regret,m,d,gap,v,y,p))
    fitted=max(0.,float(np.sort(parts[0][3].reshape(-1,8).max(1))[116]))
    assert abs(fitted-lock["threshold"])<1.e-10
    return labels,parts,fitted


def score(write):
    labels,parts,q=read()
    sets={"gn":[0],"signed":[1],"bridge_5101":[2]}
    for i in range(2,len(labels),3):
        key=labels[i].split("_")[0]
        assert labels[i:i+3]==[f"{key}_{s}" for s in (5101,5102,5103)]
        sets[key]=list(range(i,i+3))
    summary,pairs,risks,rare=[],[],[],[]
    for split,(r,m,d,gap,v,y,p) in zip(("cal","repeat"),parts):
        chosen=np.where(d>q,r[:,2],r[:,0])
        for task in range(5):
            ix=np.arange(len(r))
            if task:
                ix=ix[ix//8%4==task-1]
            n=len(ix)//8
            always=r[ix,2]-r[ix,0]
            take=d[ix]>q
            switched=chosen[ix]-r[ix,0]
            cov=(gap[ix].reshape(n,8).max(1)<=q)
            flag=np.flatnonzero(take)
            damage=int((switched>1.e-8).sum())
            risks.append(dict(panel=split,task=task,parents=n,segments=len(ix),threshold=q,
                        covered=int(cov.sum()),approved=len(flag),improved=int((switched< -1.e-8).sum()),
                        harmed=damage,unchanged=int((abs(switched[flag])<=1.e-8).sum()),
                        harmful_parents=int((switched.reshape(n,8)>1.e-8).any(1).sum()),
                        candidate_harms=int((always>1.e-8).sum()),raw=r[ix,2].mean(),
                        filtered=chosen[ix].mean(),reference=r[ix,0].mean(),
                        approved_over5=int((chosen[ix][take]>5).sum()),other_over5=int((chosen[ix][~take]>5).sum())))
            if split=="cal":
                continue
            data={}
            for key,ids in sets.items():
                data[key]=np.column_stack([r[ix][:,ids].mean(1),m[ix][:,ids,:3].astype(float).mean(1)])
                value=data[key][:,0]
                top=int(np.ceil(len(ix)*.01))
                summary.append(dict(task=task,model=key,parents=n,segments=len(ix),seeds=len(ids),
                         regret=value.mean(),worst1=np.sort(value)[-top:].mean(),worst=value.max(),
                         position=data[key][:,1].mean(),effect=data[key][:,2].mean(),centered=data[key][:,3].mean(),
                         top_count=top,over5=int((r[ix][:,ids]>5).sum())))
                voted=v[ix,1]
                miss=np.take_along_axis(y[ix],voted,1).min(1)>y[ix].min(1)+1.e-8
                same=np.ptp(voted.astype(int),axis=1)==0
                for group,mask in (("miss",miss),("agree_miss",same&miss)):
                    if not mask.any():
                        continue
                    sub=r[ix[mask]][:,ids]
                    rare.append(dict(task=task,model=key,seeds=len(ids),group=group,parents=len(np.unique(ix[mask]//8)),
                             segments=int(mask.sum()),hits=int((sub<=1.e-8).sum()),regret=sub.mean(),max_mrad=sub.max()))
            comparisons=[("bridge",k) for k in sets if k!="bridge"]+[("filtered","gn"),("filtered","bridge_5101")]
            delta=[]
            for a,b in comparisons:
                delta.append((data[a][:,0] if a in data else chosen[ix])-data[b][:,0])
            parent=np.array(delta).T.reshape(n,8,-1).mean(1)
            conf=intervals(parent)
            effect_names=[k for k in sets if k!="bridge"]
            values=np.stack([data["bridge"][:,2]-data[k][:,2] for k in effect_names],1).reshape(n,8,-1).mean(1)
            ci=intervals(values)
            for metric,comp,px,bounds in (("regret",comparisons,parent,conf),
                       ("effect",[("bridge",k) for k in effect_names],values,ci)):
                for j,(a,b) in enumerate(comp):
                    x=px[:,j]
                    loo=(x.sum()-x)/(n-1)
                    pairs.append(dict(task=task,metric=metric,method=a,comparison=b,parents=n,mean=x.mean(),
                              low=bounds[0,j],high=bounds[1,j],loo_low=loo.min(),loo_high=loo.max(),
                              win=int((x< -1.e-8).sum()),loss=int((x>1.e-8).sum())))
    for suffix,rows in [("summary",summary),("pairs",pairs),("risk",risks),("support",rare)]:
        table("locked_"+suffix,rows,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
