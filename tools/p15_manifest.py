"""Compact receipt for fitting roots and physical controls. No model weights."""
import argparse
import json
import numpy as np
from p15_data import OUT,WORK,read,block,config,record,now,fam

def summarize(split):
    cfg=config(split)
    parts=[]
    for k,d in enumerate(read(split)):
        price=np.sqrt(((d["truth"].astype(float)-d["ref"][:,None])**2).mean(-1))
        pick=np.take_along_axis(price,d["physical"],axis=1)
        y=d["base"].astype(float)
        w=d["weight"][:,:,None,None]
        mean=(w*y).sum(1)
        err=mean-d["truth"]
        pos=np.sqrt((err**2).mean(-1)).mean(1)
        eff=np.sqrt(((err[:,1:]-err[:,:1])**2).mean(-1)).mean(1)
        diag=price[:,::8].min(1)
        result=np.column_stack((pos,eff,pick,price.min(1),diag))
        assert np.allclose(w.sum(1),1.) and np.isfinite(result).all()
        assert np.all(price.min(1)<=diag)
        p=block(split,k*8)
        parts.append(dict(begin=k*8,sha=fam.digest(p),metrics=result.reshape(8,8,-1).mean(1).tolist()))
    assert len(parts)*8==cfg["parents"]
    return dict(config=cfg,blocks=parts)


def check(receipt):
    for key,n in (("train",1024),("dev",128)):
        x=receipt[key]
        assert x["config"]["parents"]==n and x["config"]["root"]==config(key)["root"]
        assert [b["begin"] for b in x["blocks"]]==list(range(0,n,8))
        a=np.concatenate([b["metrics"] for b in x["blocks"]])
        assert a.shape==(n,7) and np.isfinite(a).all()
        assert len(set(b["sha"] for b in x["blocks"]))==n//8
        assert (a[:,2:5]>=a[:,5:6]-1.e-8).all()
        print("PASS",key,n,n*8,n*8*49,"position, effect, GN4/signed/single, best49, best7 [mrad]",
              a.mean(0).round(5))
    assert len(receipt["bench"])==9
    assert receipt["budget"]["old_trials"]==69


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--export",action="store_true")
    file=OUT/"p15_data_receipt.json"
    if cli.parse_args().export:
        result={k:summarize(k) for k in ("train","dev")}
        result["fields"]=["position","effect","GN4","signed","GN1","oracle49","oracle7"]
        result["bench"]=json.loads((WORK/"bench/measurements.json").read_text())
        result["budget"]=json.loads((WORK/"budget.json").read_text())
        record(file,result)
    check(json.loads(file.read_text()))
