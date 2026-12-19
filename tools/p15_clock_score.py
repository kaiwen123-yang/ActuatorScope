"""How much of the privileged clock gain survives a causal plug-in estimator?"""
import argparse
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT,hash_file,intervals,table
from p15_clock_probe import DIR,N,READERS,ROOTS,SEL

DEST=OUT/"p15_clock_stats.npz"
RECEIPT=OUT/"p15_clock_receipt.json"


def extract():
    lock=DIR/"frozen.json"
    cfg=json.loads(lock.read_text())
    assert cfg["sha"]==hash_file(DIR/"fit.npz")
    data={}
    for panel in ROOTS:
        base=DIR/panel
        for i in range(2):
            assert json.loads((base/f"compute_{i}/final.done").read_text())["exit"]==0
        data[panel+"_pred"]=np.load(base/"proposal.npy")
        sha=hash_file(base/"proposal.npy")
        blocks=[]
        for i in range(0,N,8):
            path=base/f"eval_{i}.npz"
            assert json.loads(path.with_suffix(".done").read_text())==dict(
                   config=cfg,part=i,proposal=sha,exit=0,sha=hash_file(path))
            with np.load(path,allow_pickle=False) as f:
                blocks.append({k:f[k] for k in f.files})
        for key in blocks[0]:
            data[panel+"_"+key]=np.concatenate([b[key] for b in blocks])
    np.savez_compressed(DEST,**data)
    RECEIPT.write_text(json.dumps(dict(cfg=cfg,trained=hash_file(lock),stats=hash_file(DEST)),
                                  indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads(RECEIPT.read_text())
    assert meta["cfg"]["code"]==hash_file(Path(__file__).with_name("p15_clock_probe.py"))
    assert meta["cfg"]["weights"]==hash_file(OUT/"p15_model_receipt.json")
    assert meta["trained"]=="2b21768dbe361d45a02e071616e4352fa80f7744ee3e308ef5081795ccf66c75"
    assert meta["cfg"]["roots"]==ROOTS and meta["stats"]==hash_file(DEST)
    rows,pairs,mech=[],[],[]
    for panel in ROOTS:
        with np.load(DEST,allow_pickle=False) as f:
            y,pick,labels,pred,bank,counts=[f[panel+"_"+key] for key in ("actual","pick","labels","pred","teacher","counts")]
        names=["gn4"]+[key+"_"+m for key in READERS for m in ("all","accept")]
        assert y.shape==(1024,49) and np.isfinite(y).all() and pick.shape==(1024,17)
        assert pick.min()>=0 and pick.max()<49 and labels.shape==(1024,4)
        assert pred.shape==(1024,len(READERS),4) and counts.max()<=4 and counts.min()>=0
        assert np.all((counts>0)|(pick[:,2::2]==pick[:,:1]))
        value=np.take_along_axis(y,pick,1)-y.min(1,keepdims=True)
        # Reader predictions use one shared discrete tuple; the history
        # screen subsequently accepts that tuple separately for each world.
        for i,k in enumerate(("vote",*READERS)):
            right=(bank if i==0 else pred[:,i-1])==labels
            exact=right.all(1)
            mech.append(dict(panel=panel,model=k,parents=128,histories=len(y),
                   delay=right[:,0].mean(),filter=right[:,1].mean(),speed=right[:,2].mean(),
                   acceleration=right[:,3].mean(),joint=exact.mean(),hits=int(exact.sum())))
        comp=[(i,0) for i in range(1,len(names))]+[(i,i-1) for i in range(2,len(names),2)]
        comp.extend((i,4) for i in range(6,len(names),2))
        comp.extend((i,3) for i in range(5,len(names),2))
        for j in (5,11):
            comp.extend((j+shift,j+shift+offset) for shift in (0,1) for offset in (2,4))
        for task in range(5):
            idx=np.arange(1024)
            if task: idx=idx[idx//8%4==task-1]
            n=len(idx)//8
            for j,k in enumerate(names):
                v=value[idx,j]
                diff=v-value[idx,0]
                count=int(np.ceil(len(v)*.01))
                rows.append(dict(panel=panel,task=task,policy=k,parents=n,histories=len(v),
                     regret=v.mean(),worst1=np.sort(v)[-count:].mean(),worst=v.max(),
                     switched=int((pick[idx,j]!=pick[idx,0]).sum()),improved=int((diff< -1.e-8).sum()),
                     harmed=int((diff>1.e-8).sum()),over5=int((v>5.).sum()),
                     accepted_worlds=int(counts[idx,(j-1)//2].sum()) if j>0 and j%2==0 else "NA"))
            parent=value[idx].reshape(n,8,-1).mean(1)
            delta=np.stack([parent[:,j]-parent[:,k] for j,k in comp],1)
            ci=intervals(delta)
            for i,(j,k) in enumerate(comp):
                x=delta[:,i]
                loo=(x.sum()-x)/(n-1)
                pairs.append(dict(panel=panel,task=task,policy=names[j],control=names[k],parents=n,
                     mean=x.mean(),low=ci[0,i],high=ci[1,i],loo_min=loo.min(),loo_max=loo.max(),
                     better=int((x< -1.e-8).sum()),worse=int((x>1.e-8).sum())))
    table("clock_identification",mech,write)
    table("clock_policy",rows,write)
    table("clock_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
