"""Corrected summary adapter. Verify all stage inputs and successful receipts before reusing them.
On a clean run, create the 48 simulation jobs directly and summarize from their own dependencies.
"""
from mx_dxhcontrol import *
from scipy.stats import t as student
from mx_flow import digest,summary,verify,verify_graph,result,Task,dep
import json
BASE_H=DIR/"dxhcontrol"
SCHEMA_H=H_F+("mx_dxhcontrol.py",)

def source(i,replay):
    if not replay:return dep(f"p{i}")
    p=verify(BASE_H/f"p{i}")
    meta=json.loads((p/"result.json").read_text())
    assert meta==dict(first=i,n=H_BLOCK,count=H_BLOCK*len(STARTS)*2*len(H_CONTROLS))
    with np.load(p/"cases.npz")as d:
        assert d["y"].shape==(H_BLOCK,len(STARTS),2,len(H_CONTROLS),40)
        assert d["info"].shape==(H_BLOCK,len(STARTS),len(H_CONTROLS),9)
    return p

def confirmed():
    if not BASE_H.exists():return ()
    status=summary(BASE_H)
    assert status["state"]=="failed"and status["failed"]==["summary"]and status["done"]==H_N//H_BLOCK
    meta=BASE_H/"manifest.json"
    for name,sha in json.loads(meta.read_text())["inputs"].items():assert digest(Path(name))==sha,name
    assert "NameError: name 'student' is not defined"in (BASE_H/"summary/run001/log").read_text()
    files=[meta,BASE_H/"state.json"]
    for i in range(0,H_N,H_BLOCK):
        source(i,True)
        files.append(BASE_H/f"p{i}"/"done.json")
    return tuple(files)

def finish_c(out,replay):
    blocks=[dict(np.load(source(i,replay)/"cases.npz"))for i in range(0,H_N,H_BLOCK)]
    y=np.concatenate([q["y"]for q in blocks]);h=np.concatenate([q["info"]for q in blocks])
    rows=[];efficiency=[];tests=[]
    for j,start in enumerate(STARTS):
        b=y[:,j,:,0]
        for k,m in enumerate(H_CONTROLS):
            z=y[:,j,:,k]
            delta=b-z
            indicators=joint_contact(z,b)
            success=indicators["joint"].all(1)
            taken=h[:,j,k,-3]>1.e-10
            a=h[:,j,k]
            stats={q:int(v.any(1).sum())if q in ("burden","over5")else int(v.all(1).sum())for q,v in indicators.items()}
            rows.append(dict(start=50*start,method=m,n=len(z),changed=int(taken.sum()),**stats,
                       full_gt_005=int((success&(delta[:,:,0]>.005).all(1)).sum()),
                       slide_gt_010=int((success&(delta[:,:,1]>.01).all(1)).sum()),
                       gain_whole_N=delta[:,:,0].mean(),gain_slide_N=delta[:,:,1].mean(),xy_gain_mm=delta[:,:,3].mean(),
                       success_gain_N=(delta[success,:,1].mean()if success.any()else ""),
                       max_shaft_increase=(-delta[:,:,34:40]).max(),max_current_increase=(-delta[:,:,28:34]).max(),
                       worst_peak_N=z[...,4].max(),max_perturbation_rad=a[:,6].max(),
                       mean_count=a[:,1].mean(),mean_iterations=a[:,2].mean()))
            work=a[:,7]+a[:,8]
            efficiency.append(dict(start=50*start,method=m,n=len(z),
                   sum_planning_ms_median=np.median(work),ms_p95=np.quantile(work,.95),
                   solve_ms_median=np.median(a[:,8]),linearization_ms_median=np.median(a[:,7]),
                   exceeding_50=int((work>50.).sum())))
    for m,v in (("true_cone","true_linear"),("blind_noise","true_cone"),("attention","blind_noise"),
                ("attention","static"),("attention","local"),("attention","attention_linear"),
                ("reserve","attention"),("readouts","attention"),("sensors","attention"),("all","attention")):
        for j,start in enumerate(STARTS):
            a,c=(y[:,j,:,H_CONTROLS.index(name)]for name in (m,v));b=y[:,j,:,0]
            ia,ic=joint_contact(a,b),joint_contact(c,b)
            diffs=[(a-c)[:,:,i].mean(1)for i in (0,1,3)]
            diffs.extend([ia["joint"].all(1)*1.-ic["joint"].all(1),ia["burden"].any(1)*1.-ic["burden"].any(1)])
            for k,t in zip(("force_N","slide_N","xy_slide_mm","joint","burden"),diffs):
                tests.append((dict(start=50*start,method=m,comparison=v,metric=k),t))
    records=[]
    for code,d in tests:
        pad=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        records.append(dict(**code,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad))
    export(out/"actual.csv",rows)
    export(out/"cost.csv",efficiency)
    export(out/"pairs.csv",records)
    result(dict(from_existing_receipts=replay,seed=H_SEED,n=H_N,starts=STARTS,methods=H_CONTROLS,comparisons=len(tests),
           trials=int(np.prod(y.shape[:-1]))))

def plan():
    verify_graph("dxhcheck",True)
    previous=confirmed()
    jobs={}
    if not previous:
        for i in range(0,H_N,H_BLOCK):
            jobs[f"p{i}"]=Task("mx_dxhcontrol.py",(i,),files=SCHEMA_H)
    jobs["summary"]=Task("mx_dxhfixed.py",("replay"if previous else"fresh",),tuple(jobs),files=SCHEMA_H+previous)
    return jobs
if __name__=="__main__":
    finish_c(Path(os.environ["MX_OUT"]),sys.argv[1]=="replay")
