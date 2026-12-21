"""Public replay of the one-step and multi-step decision diagnostics."""
import argparse,json
import numpy as np
from p26_score import sha,RES,ROOT
from p21_score import compare,check_code
from p31_tables import put


def receipt(key):
    path=RES/f"p31_{key}.npz"
    m=json.loads(path.with_suffix(".json").read_text())
    assert sha(path)==m["sha"] and not m["hardware"]
    for k,h in m.get("code",{}).items():
        if (ROOT/"tools"/k).exists():assert sha(ROOT/"tools"/k)==h,k
        else:check_code(k,h)
    return m,np.load(path,allow_pickle=False)


def score(write=False):
    m,z=receipt("forks")
    assert m["scorer"]==sha(ROOT/"tools/p31_forks.py")
    assert m["train"]==[30122105,30122106] and m["cal"]==30122107 and m["diagnostics"]==30122108
    assert len(set(m["inputs"]))==32 and len({r["sha"] for r in m["models"] if r["curve"][-1][0]==1024})==9
    names=m["rules"]
    assert names==["base","one","value","risk","raw","blind","fixed","same_value","same_gap","same_one","same_blind"]
    p=z["picks"];t=z["targets"];e=z["estimates"];g=z["gap"]
    assert t.shape==(6144,7,2) and p.shape==(3,11,6144) and p.max()<7 and p.min()>=0
    assert np.isfinite(t).all() and np.isfinite(e).all() and g.shape==(6144,)
    assert (p[0,0]==p[:,0]).all()
    assert ((p[:,7:]!=p[:,:1]).sum(2)==(p[:,3:4]!=p[:,:1]).sum(2)).all()
    cuts=[];summ=[];pairs=[];groups=[];seeds=[]
    for j,s in enumerate(m["seeds"]):
        for mode in ("three","one","blind"):
            rec=next(v for v in m["models"] if (v["mode"],v["seed"])==(mode,s))
            chosen=min(rec["cal"]["grid"],key=lambda a:a["objective"])
            assert rec["cal"]["cut"]==chosen["cut"]
            cuts.append(dict(seed=s,mode=mode,parameters=rec["parameters"],steps=rec["steps"],
                             end_loss=rec["curve"][-1][1],**chosen))
            idx,col={"three":(3,1),"one":(1,2),"blind":(5,3)}[mode]
            away=np.abs(e[j,col]-chosen["cut"])>1.e-5
            assert ((p[j,idx,away]!=p[j,0,away])==(e[j,col,away]<chosen["cut"])).all()
    for col,metric in enumerate(("one","three")):
        actual=t[:,:,col]-t[:,:,col].min(1,keepdims=True)
        y=actual[np.arange(len(t)),p]
        for j,k in enumerate(names):
            d=y[:,j]-y[:,0]
            on=p[:,j]!=p[:,0]
            parent=d.mean(0).reshape(256,24).mean(1)
            v=y[:,j].mean(0).reshape(256,24).mean(1)
            summ.append(dict(target=metric,rule=k,parents=256,states=6144,regret=y[:,j].mean(),
                   gap=d.mean(),changes=int(on.sum()),rate=on.mean(),harm=int((d>1.e-6).sum()),
                   help=int((d< -1.e-6).sum()),harm1=int((d>1.).sum()),help1=int((d< -1.).sum()),
                   tail13=np.sort(v)[-13:].mean(),max_parent=v.max(),worst_increase=parent.max(),worst_case=d.max()))
            for b,s in enumerate(m["seeds"]):
                seeds.append(dict(target=metric,seed=s,rule=k,regret=y[b,j].mean(),gap=d[b].mean(),
                      changes=int(on[b].sum()),harm1=int((d[b]>1.).sum())))
            for name,mask in [("close",g<=1.),("far",g>1.)]+[(str(q*68)+"ms",np.arange(6144)%3==q) for q in range(3)]:
                if mask.any():
                    tmp=d[:,mask];sw=on[:,mask]
                    groups.append(dict(target=metric,rule=k,group=name,n=int(mask.sum()),
                            changes=int(sw.sum()),gap=tmp.mean(),harm1=int((tmp>1.).sum()),
                            help1=int((tmp< -1.).sum()),regret=y[:,j][:,mask].mean()))
        for j,k in ([(j,0) for j in range(1,len(names))]+[(3,k) for k in range(1,len(names)) if k!=3]):
            pairs.append(compare(metric,names[j],names[k],"regret",y[:,j].mean(0).reshape(256,24),
                            y[:,k].mean(0).reshape(256,24)))
    for key,rows in (("cuts",cuts),("fork_summary",summ),("fork_pairs",pairs),("fork_groups",groups),("fork_seeds",seeds)):
        put(key,rows,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
