"""Predict entire scenarios from the signed legal inputs of calibration and diagnostic parents."""
from wa_metrics import (DIR,Task,fields,load,predict,SOURCE,verify,result,dep,key,SEEDS,MODES,
              np,os,sys,json,Path)
from kv_learn import setup,torch
from wa_fields import goals
GROUPS=("cal","dev")
ZT=("coupled","recurrent")
FILES=SOURCE+("mx_wafit.py","mx_wapredict.py","mx_ztgrade.py",DIR/"wafit/summary/done.json",
        *tuple(DIR/"wafit"/key(k,j)/"done.json"for k in MODES for j in SEEDS),
        *tuple(DIR/"wabase"/k/"done.json"for k in GROUPS),
        *tuple(DIR/"ztgrade"/k/"done.json"for k in ZT))
def run(k,out):
    setup(62803)
    models=load(k,"cuda");summary={}
    for split in GROUPS:
        f=fields(split)
        # Only the packet-side file has been opened.
        y=predict(f,models,"cuda")
        w=y[:,:1].copy()
        solo={t:v[:,:1].copy()for t,v in f.items()}
        z=predict(solo,models,"cuda")
        gap=float(abs(w-z).max())
        assert gap<2.e-5 and np.isfinite(y).all()
        np.savez(out/(split+".npz"),samples=y.astype("f"))
        summary[split]=dict(n=len(y),count=y.shape[2],gap=gap)
    result(summary)
def collect(out):
    err=[]
    for split,n in zip(GROUPS,(72,96)):
        for k in MODES:
            x=json.loads((dep(k)/"result.json").read_text())[split]
            assert x["n"]==n and x["count"]==(3 if k=="single"else 24)
            err.append(x["gap"])
        for k in ZT:
            p=verify(DIR/"ztgrade"/k)
            with np.load(p/(split+".npz"))as t:
                assert t["G"].shape==(n,2,30,60)
    result(dict(parents=168,modes=6,independence=max(err)))
def plan():
    jobs={k:Task("mx_wapredict.py",(k,),files=FILES,gpu=5100)for k in MODES}
    jobs["summary"]=Task("mx_wapredict.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":collect(out)
    else:run(k,out)
