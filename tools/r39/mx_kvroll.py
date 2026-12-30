"""Parent-paired feedback trajectories, peak locations, action and mechanism contrasts."""
from kv_predict import *
from mx_flow import Task,dep,result,verify_graph
from base39 import export
from pathlib import Path
import json,os,sys

def fit(k,s,out):
    spec,net,log,gap=fit_r(k,s)
    save(out/"stats.npz",**spec);save(out/"curve.npz",values=log)
    torch.save(net.state_dict(),out/"state.pt")
    result(dict(name=k,seed=s,steps=len(log),n=360,gap=gap,tail=float(log[-50:,0].mean())))
def predict(k,out):
    setup(43200);d=training_arrays("check")
    preds=[]
    for s in KV_SEEDS:
        net,spec=load_r(k,s)
        preds.append(np.concatenate([infer_r({t:r[j:j+8]for t,r in d.items()},net,spec)for j in range(0,72,8)]))
    q=np.stack(preds)
    assert np.isfinite(q).all()
    save(out/"forecast.npz",y=q)
    result(dict(n=len(q[0]),seeds=len(q)))
def peak(a):return a[...,30:43].max(-2)
def roll_score(x,y):
    # x,y are parents x mechanisms x actions x feedback slots x predicted channels.
    items={}
    def mean(f):return f.reshape(len(y),-1).mean(1)
    def rms(f):return mean(np.sqrt((f*f).mean((-1,-2))))
    def act(v):return v[:,:,1:]-v[:,:,:1]
    def inter(v):return act(v)[:,1]-act(v)[:,0]
    err=x-y
    for label,sl in (("force_N",slice(0,1)),("xy_mm",slice(1,3)),("current_A",slice(3,9)),("shaft_Nm",slice(9,15))):
        a=err[...,sl]
        items[label]=rms(a)
        items["action_"+label]=rms(act(a)[...,5:,:])
        items["interaction_"+label]=rms(inter(a)[...,5:,:])
    for key,sl in (("force_N",slice(0,1)),("current_A",slice(1,7)),("shaft_Nm",slice(7,13))):
        p=peak(x)[...,sl];r=peak(y)[...,sl]
        a=act(p);b=act(r)
        items["peak_mae_"+key]=mean(abs(p-r))
        items["peak_effect_"+key]=mean(abs(a-b))
        items["peak_cross_"+key]=mean(abs(inter(p)-inter(r)))
        items["wrong_mass_"+key]=mean(abs(b)*(a*b<=0.))
        ta=x[...,30:43][...,sl].argmax(-2);tb=y[...,30:43][...,sl].argmax(-2)
        items["peak_slot_error_ms_"+key]=mean(abs(ta-tb))*50.
        items["miss_top2_"+key]=mean((np.sort(x[...,30:43][...,sl],axis=-2)[...,-2,:]>
            np.take_along_axis(x[...,30:43][...,sl],tb[...,None,:],axis=-2)[...,0,:]).astype(float))
    return items
def grade(out):
    d=training_arrays("check");y,_=training_arrays("check",True)
    truth=y.astype(float)
    v={"preplay":d["trace"][None,...,:43]}
    for k in ROLL:v[k]=np.load(dep("pred_"+k)/"forecast.npz")["y"]
    vals={}
    for name,x in v.items():
        results=[roll_score(a.astype(float),truth)for a in x]
        keys=list(results[0]);vals[name]=np.stack([np.column_stack(list(q.values()))for q in results])
    tests=[("hybrid",r)for r in v if r!="hybrid"]+[("flat","preplay")]
    rows=report(vals,v,keys,tests,groups(len(y)))
    for k,r in rows.items():export(out/(k+".csv"),r)
    jobs=[json.loads((dep(nid(k,s))/"result.json").read_text())for s in KV_SEEDS for k in ROLL]
    result(dict(n=len(y),seeds=KV_SEEDS,kinds=ROLL,steps=STEPS_R,tests=len(rows["pairs"]),max_gap=max(v["gap"]for v in jobs)))
def plan():
    verify_graph("kvworld",True)
    jobs={nid(k,s):Task("mx_kvroll.py",("fit",k,s),files=RFILES,gpu=3600)for s in KV_SEEDS for k in ROLL}
    for k in ROLL:jobs["pred_"+k]=Task("mx_kvroll.py",("predict",k),tuple(nid(k,s)for s in KV_SEEDS))
    jobs["summary"]=Task("mx_kvroll.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":fit(sys.argv[2],int(sys.argv[3]),out)
    elif key=="predict":predict(sys.argv[2],out)
    else:grade(out)
