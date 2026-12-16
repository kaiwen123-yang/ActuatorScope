"""Rebuild the additional switch predictor using only the published development statistics."""
import argparse
import json
import numpy as np
from p13_switch import OUT,freeze,actions,fit,rank,cutoff,TOL
from p13_net_score import hash_file,intervals,table


def score(write=False):
    path=OUT/"p13_switch_stats.npz"
    cfg=json.loads((OUT/"p13_switch_receipt.json").read_text())
    assert hash_file(path)==cfg["output"]
    assert all(cfg[k]==v for k,v in freeze().items())
    old=json.loads((OUT/"p13_locked_receipt.json").read_text())
    assert cfg["checkpoint"]==old["lock"]["sha"]["bridge_5101"]
    with np.load(OUT/"p13_locked_stats.npz",allow_pickle=False) as training:
        model=fit(training)
    with np.load(path,allow_pickle=False) as file:
        z={k:file[k] for k in file.files}
    threshold=cutoff(z,rank(z,"C",model))
    assert abs(threshold-cfg["threshold"])<1.e-9
    rows,pairs,detail=[],[],[]
    strict=None
    for key,n in (("C",128),("R",1024)):
        a,b,j=actions(z,key)
        i=np.arange(len(a))
        assert len(i)==8*n
        strength=rank(z,key,model)
        y=z[key+"_actual"]
        d=j[i,a]-j[i,b]
        cost=y[i,a]-y[i,b]
        if key=="C":
            strict=max(0.,float(np.sort((d-cost).reshape(n,8).max(1))[116]))
        assert strict is not None
        policies=dict(gn=a,signed=z[key+"_pick"][:,1].astype(int),bridge=b,
            old_cut=np.where(d>old["lock"]["threshold"],b,a),
            recalibrated=np.where(d>strict,b,a),
            positive=np.where(strength>0,b,a),guard=np.where(strength>threshold,b,a))
        if key=="R":
            harm=y[i,policies["guard"]]-y[i,a]
            for k in np.flatnonzero(policies["guard"]!=a):
                detail.append(dict(parent=int(k//8),row=int(k%8),task=1+int(k//8%4),gn=int(a[k]),
                       proposal=int(b[k]),score=strength[k],harm=harm[k],regret=y[k,b[k]]-y[k].min()))
        for task in range(5):
            idx=i[i//8%4==task-1] if task else i
            size=len(idx)//8
            losses={}
            for name,pick in policies.items():
                regret=y[idx,pick[idx]]-y[idx].min(1)
                diff=y[idx,pick[idx]]-y[idx,a[idx]]
                act=pick[idx]!=a[idx]
                worse=diff>1.e-8
                events=diff>TOL
                top=int(np.ceil(len(idx)*.01))
                losses[name]=regret.reshape(-1,8).mean(1)
                rows.append(dict(panel=key,task=task,policy=name,parents=size,segments=len(idx),
                    threshold=threshold if name=="guard" else strict if name=="recalibrated" else
                              old["lock"]["threshold"] if name=="old_cut" else 0 if name=="positive" else "NA",
                    switches=int(act.sum()),better=int((diff< -1.e-8).sum()),worse=int(worse.sum()),
                    increase_over1=int(events.sum()),affected_parents=int(events.reshape(-1,8).any(1).sum()),
                    unaffected_parents=int((~events.reshape(-1,8).any(1)).sum()),
                    over5=int((regret>5).sum()),switch_over5=int((act&(regret>5)).sum()),
                    fallback_over5=int((~act&(regret>5)).sum()),regret=regret.mean(),worst1=np.sort(regret)[-top:].mean(),
                    worst=regret.max(),max_harm=diff.max()))
            if key=="R":
                contrasts=[("guard",k) for k in losses if k!="guard"]+[("bridge","gn"),("positive","gn")]
                dx=np.stack([losses[x]-losses[y] for x,y in contrasts],1)
                bounds=intervals(dx)
                for h,(x,yname) in enumerate(contrasts):
                    change=dx[:,h]
                    pairs.append(dict(task=task,policy=x,reference=yname,parents=size,
                                   mean=change.mean(),low=bounds[0,h],high=bounds[1,h],
                                   better=int((change< -1.e-8).sum()),worse=int((change>1.e-8).sum())))
    table("switch_summary",rows,write)
    table("switch_pairs",pairs,write)
    if detail:
        table("switch_cases",detail,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
