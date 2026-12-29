"""Paired control packets. Training, tuning, calibration and development checks have disjoint roots."""
import json
from dx_task import *

BLOCK=32
SPLIT={"train":(4011101,4096),"tune":(4011102,192),"cal":(4011103,192),"check":(4011104,192)}
def family_set(split,i):
    if split=="train":return pair(SPLIT[split][0],i)
    if split=="check":return TRAINING
    return MODES

def groups(split):
    n=SPLIT[split][1]
    assert n%BLOCK==0
    return [f"{split}{k}"for k in range(0,n,BLOCK)]

def save_rows(split,start,out):
    seed,n=SPLIT[split];xs=[];ys=[];meta=[]
    for i in range(start,start+BLOCK):
        probe=i%2
        shared=common(seed,i,probe)
        frames=[]
        for family in family_set(split,i):
            x,y=run_one(seed,i,family,probe,shared)
            xs.append(x);ys.append(y);meta.append([seed,i,probe,TRAINING.index(family)])
            frames.append((x,y))
        if split=="check":
            for k,t in frames[3][0].items():np.testing.assert_array_equal(t,frames[6][0][k])
            before=(900-CUT)//50-1
            np.testing.assert_array_equal(frames[3][1]["Y"][:,:before],frames[6][1]["Y"][:,:before])
        plant.robot.cache_clear()
        if i%8==7:print(split,i,flush=True)
    X=pack(xs);Y=pack(ys)
    for bundle in (X,Y):
        for k,t in bundle.items():assert np.isfinite(t).all(),k
    ctrl=np.concatenate([np.repeat(X["u"][:,None,:-1],8,axis=1),Y["U"]],2)
    assert abs(np.diff(ctrl,axis=2)).max()<.02500001
    assert abs(ctrl-X["q"][:,None,None]).max()<.12000001
    assert X["obs"].shape==(len(meta),P+1,12)
    # Ensure the measured-feedback baseline and candidate share the entire first committed tick.
    assert np.all(Y["Y"][:,:,:1]==Y["Y"][:,:1,:1])
    save(out/"packets.npz",**X)
    save(out/"labels.npz",**Y,meta=np.array(meta,dtype=np.int64))
    run=dict(split=split,start=start,n=len(meta),trajectories=len(meta)*8,
             clipped=int(Y["clipped"].sum()),saturated=int(Y["saturated"].sum()))
    result(run)

def summarize(split):
    splits=set(groups(split))
    table=[json.loads((dep(k)/"result.json").read_text())for k in sorted(splits)]
    seed,n=SPLIT[split]
    info=dict(split=split,seed=seed,parents=n,blocks=len(table))
    for key in ("n","trajectories","clipped","saturated"):info[key]=sum(z[key]for z in table)
    assert info["n"]==sum(len(family_set(split,i))for i in range(n))
    result(info)

def plan():
    verify_graph("dxgate",True)
    files=ALL+(DIR/"dxgate/summary/done.json",)
    jobs={}
    for split,(seed,n)in SPLIT.items():
        for i,k in enumerate(groups(split)):
            jobs[k]=Task("mx_dxdata.py",(split,i*BLOCK),files=files)
        jobs[split]=Task("mx_dxdata.py",(split,),tuple(groups(split)))
    jobs["summary"]=Task("mx_dxdata.py",("summary",),tuple(SPLIT))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        result(dict(development=True,real=False,splits={k:json.loads((dep(k)/"result.json").read_text())for k in SPLIT},
                    labels="q,i,w,tau,F,peak_i,peak_tau,rms_i,rms_tau,xyz",tick_ms=50,
                    changed_from_ms=LIVE,check_identical_prefix=True,branches=8,classes=TRAINING))
    elif len(sys.argv)==2:summarize(sys.argv[1])
    else:save_rows(sys.argv[1],int(sys.argv[2]),out)
