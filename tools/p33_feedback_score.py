"""Per-record feedback evidence, preserving the original units and source splits."""
import json,argparse
from pathlib import Path
import numpy as np
from p26_public_score import inputs
from p33_tables import RES,receipt,put,sha

METHODS=["open","hold","fit","stale","age_fit"]


def score(source=RES,write=False):
    pub,z=receipt("public");ak,r=receipt("motor")
    assert pub["methods"]==ak["methods"]==METHODS and pub["code"]==ak["code"]
    assert ak["source"]==sha(RES/"p29_ak.json") and pub["source"]==sha(RES/"p26_public_data.json")
    assert all(sha(source/k)==v for k,v in json.loads((RES/"p26_public_data.json").read_text())["sources"].items())
    idx,_,_=inputs(source)
    assert z["rms"].shape==(430,5,7) and np.isfinite(z["rms"]).all() and z["rms"].min()>=0
    rows=[];pairs=[]
    for ds,split in sorted({k[:2] for k in idx}):
        ix=[i for i,k in enumerate(idx) if k[:2]==(ds,split)]
        y=z["rms"][ix];error=np.sqrt((y*y).mean(-1))
        unit={"ced":"sensor","emps":"mm"}.get(ds,"mrad")
        for j,name in enumerate(METHODS):
            rows.append(dict(dataset=ds,split=split,files=len(ix),unit=unit,model=name,
                 rms=error[:,j].mean(),first=y[:,j,0].mean(),last=y[:,j,-1].mean()))
        for j,k in ((1,0),(2,0),(2,1),(3,2),(4,3),(4,0)):
            d=error[:,j]-error[:,k]
            pairs.append(dict(dataset=ds,split=split,model=METHODS[j],reference=METHODS[k],files=len(ix),unit=unit,
                   gap=d.mean(),percent=100*d.mean()/max(1e-12,error[:,k].mean()),better=int((d< -1e-10).sum()),
                   worse=int((d>1e-10).sum())))
    assert len(rows)==120
    motor=[];age=[]
    assert r["rms"].shape==(6,5,7,3) and r["peak"].shape==(6,5,6) and r["age"].shape==(6,2,2)
    assert all(np.isfinite(v).all() for v in r.values()) and r["age"].min()>0
    for i,name in enumerate(("chirp","multisine")):
        ix=slice(3*i,3*i+3)
        for run,d in enumerate(r["age"][ix],1):
            age.append(dict(signal=name,record=run,late_median=d[0,0],late95=d[1,0],fresh_median=d[0,1],fresh95=d[1,1]))
        for j,model in enumerate(METHODS):
            y=np.sqrt((r["rms"][ix,j]**2).mean((0,1)))
            pk=r["peak"][ix,j]
            n,pos,tp,fp=pk[:,1:5].sum(0).astype(int)
            assert n in (450,750) and 0<=tp<=pos and 0<=fp<=n-pos
            motor.append(dict(signal=name,model=model,records=3,windows=n,angle_deg=y[0],speed_erpm=y[1],
                  current_rms_A=y[2],peak_mae_A=pk[:,0].mean(),events=pos,miss=pos-tp,false_alarms=fp,
                  recall=tp/pos,fpr=fp/(n-pos)))
    for key,items in (("public_summary",rows),("public_pairs",pairs),("motor",motor),("ages",age)):put(key,items,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES);p.add_argument("--write",action="store_true")
    a=p.parse_args();score(a.source,a.write)
