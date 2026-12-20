"""Audit single and double operator removal on the original P26 real-panel splits."""
import argparse,json
from pathlib import Path
import numpy as np
from p26_public_score import sha,RES,ROOT,inputs,PACK
from p27_cross_score import put


def score(source,write=False):
    f=RES/"p27_public.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert m["code"]==sha(ROOT/"tools/p27_public.py") and sha(f)==m["sha"]
    prior=(RES/PACK).with_suffix(".json")
    assert sha(prior)==m["parent"]
    old=json.loads(prior.read_text())
    assert set(m["fits"])<=set(dict(old["fits"])) and len(set(m["fits"]))==66
    assert m["seeds"]==old["seeds"] and old["sha"]==sha(RES/PACK)
    for k,t in old["sources"].items():assert sha(source/k)==t
    keys,lookup,clusters=inputs(source)
    metric=np.load(f,allow_pickle=False)["metrics"]
    base=np.load(RES/PACK,allow_pickle=False)["scores"]
    assert metric.shape==(430,3,16) and metric.min()>=0 and np.isfinite(metric).all()
    assert metric[:,:,14:].max()<1.00001 and metric[:,:,7].max()==0
    np.testing.assert_allclose(metric[:,:,0],base[:,4,:,0],atol=1.e-7,rtol=2.e-6)
    names=m["cases"]
    assert names==["full","d","f","df","v","a","va"]
    rows=[];detail=[]
    for ds,split in sorted(set(k[:2] for k in keys)):
        ix=[i for i,k in enumerate(keys) if k[:2]==(ds,split)]
        data=metric[ix]
        rms=data[:,:,:7]
        direct=base[ix,3,:,0]
        groups=np.array([clusters.get(keys[i],keys[i][2]) for i in ix])
        info=dict(dataset=ds,split=split,files=len(ix),groups=len(set(groups)),
                  unit={"emps":"mm","ced":"sensor"}.get(ds,"mrad"))
        avg=rms.mean((0,1))
        rows.append(dict(**info,direct=direct.mean(),**dict(zip(names,avg)),
            interaction_df=avg[3]-avg[2]-avg[1]+avg[0],interaction_va=avg[6]-avg[5]-avg[4]+avg[0],
            v_duty=data[:,:,14].mean(),a_duty=data[:,:,15].mean()))
        for j,name in enumerate(names[1:],1):
            gap=rms[:,:,j]-rms[:,:,0]
            keep=[gap[groups!=g].mean() for g in set(groups) if np.any(groups!=g)]
            detail.append(dict(**info,removed=name,change=gap.mean(),
                change_pct=100.*gap.mean()/max(avg[0],1.e-12),shift_rms=data[:,:,7+j].mean(),
                worse_files=int((gap.mean(1)>0).sum()),worse_seeds=int((gap.mean(0)>0).sum()),
                leave_min=min(keep) if keep else "",leave_max=max(keep) if keep else ""))
    assert len(rows)==24 and len({r["dataset"] for r in rows})==10
    put("public_summary",rows,write);put("public_removal",detail,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES);p.add_argument("--write",action="store_true")
    a=p.parse_args();score(a.source,a.write)
