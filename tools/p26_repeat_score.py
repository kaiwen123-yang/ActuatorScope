"""Public check of the two correlated P26 development views."""
import argparse,json
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha,table,validate


def main(write):
    validate()
    path=RES/"p26_repeat.npz"
    rec=json.loads(path.with_suffix(".json").read_text())
    assert rec["sha"]==sha(path) and rec["seed"]==26122002 and not rec["hardware"]
    assert rec["views"]==["dense","coarse"] and len(set(rec["inputs"]))==16
    for k,v in rec["code"].items():assert sha(ROOT/"tools"/k)==v
    names=rec["labels"]
    assert names==["grid","physical8","guided","vote","bounded","longvote","longjoint","interaction"]
    assert len(set(m["sha"] for m in rec["models"]))==9 and len(set(m["inputs"] for m in rec["models"]))==1
    for s in (5101,5102,5103):
        group=[m for m in rec["models"] if m["seed"]==s]
        assert len(group)==3 and len({m["order"] for m in group})==1
        assert all(m["history"][-1][0]==1024 for m in group)
    with np.load(path,allow_pickle=False) as z:
        a=z["metrics"].astype(float);b=z["interaction"].astype(float);p=z["picks"]
    assert a.shape==(3,2,8,2048,14) and b.shape==(3,2,8,256,2) and p.shape==(3,2,8,2048)
    assert np.isfinite(a).all() and np.isfinite(b).all() and p.max()<7 and a[...,:13].min()>=0
    for block in a,b,p:
        for i in [1,2]:np.testing.assert_array_equal(block[0,:,:2],block[i,:,:2])
    gain=a[...,4]+a[...,13]
    np.testing.assert_allclose(gain,np.broadcast_to(gain[0,0,0],gain.shape),atol=2e-5,rtol=2e-6)
    rows=[];pairs=[];seeds=[]
    for i,view in enumerate(rec["views"]):
        x=a[:,i].mean(0);d=b[:,i].mean(0)
        for j,k in enumerate(names):
            for seed in range(3):
                seeds.append(dict(view=view,model=k,seed=5101+seed,dq_mrad=a[seed,i,j,:,0].mean(),
                                  regret_mrad=a[seed,i,j,:,4].mean(),interaction=b[seed,i,j].mean()))
        for task in range(5):
            panel=view if task==0 else view+"_T"+str(task)
            ids=np.ones(256,bool) if task==0 else np.arange(256)%4==task-1
            n=int(ids.sum()); mask=ids.repeat(8)
            for j,k in enumerate(names):
                f=x[j,mask]
                gap=(f[:,0]-x[0,mask,0]).reshape(n,8).mean(1)
                rows.append(dict(panel=panel,model=k,parents=n,n=8*n,**dict(zip(rec["fields"],f.mean(0))),
                          q95_mrad=np.quantile(f[:,1],.95),interaction_mrad=d[j,ids].mean(),
                          worse_gt1=int((gap>1).sum()),better_gt1=int((gap< -1).sum()),
                          switch_rate=(p[:,i,j,:][:,mask]!=0).mean(),
                          harmed_anchor_gt1=int((f[:,13]<-1).reshape(n,8).any(1).sum())))
                refs=[0] if j else []
                if j>1:refs.append(1)
                if j==4:refs.append(3)
                if j in [6,7]:refs+=[5,4]
                if j==7:refs.append(6)
                for ref in refs:
                    for v in (range(12) if task==0 else (0,4)):
                        pairs.append(compare(panel,k,names[ref],rec["fields"][v],
                                 f[:,v].reshape(n,8),x[ref,mask,v].reshape(n,8)))
                    pairs.append(compare(panel,k,names[ref],"interaction",d[j,ids],d[ref,ids]))
    for k,v in (("repeat_summary",rows),("repeat_pairs",pairs),("repeat_seeds",seeds)):
        table(k,v,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
