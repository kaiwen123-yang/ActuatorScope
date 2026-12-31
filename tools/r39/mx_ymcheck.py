"""Causal software-clock implementation and blind command replay, no hardware calls."""
from ym_runtime import *
from mx_ykplan import (S as KS,POL as KP,asset,POP as KK,tag,Path,os,json,sys,result,dep,verify,Task,DIR,export,sw_sample)
from mx_yqplan import F as QF,POL as QP,dest,POP as QQ
from mx_yhplan import H as HF,MODES as HM,POP as HH
from mx_ybpredict import params
from mx_ydpredict import training_assets
from mx_yjpredict import assets as learned
from mx_flow import TOP
from dx_contactctl import joint_contact
from wo_runtime import S as WS
S=tuple(dict.fromkeys(KS+QF+HF+WS+("ym_runtime.py","mx_ymcheck.py","wo_runtime.py","yc_feedback.py","zz_clock.py",
  "zn_graph.py","zv_fast.py","yh_policy.py","yl_policy.py","mx_yhseries.py","mx_ykplan.py","mx_yqplan.py",
  *params("joint"),*training_assets("event"),*learned("none"),*learned("three"),
  DIR/"ykplan/summary/done.json",DIR/"yhplan/summary/done.json",
  TOP/"experiments/r39/ym_clock.md")))
TRIALS=("previous","coarse","hybrid","three","none")
def identity(s,r,i,banks,mode,worker,pool,timed=False):
    if mode=="previous":
        a,ctx,y,u=previous_run(s,r,i,banks,mode,worker,pool,timed)
        b,v=previous_run(s,r,i,banks,mode,worker,pool,False,a)
        plan=a["action"][0]
        record=dict(seed_ms=ctx["integrate_ms"],inference_ms=0.,stress_ms=0.,policy_ms=ctx["solve_ms"],screen_ms=ctx["search_ms"],
           serial_gap=0.,solved=ctx["valid"],ready=ctx["ready"],used=ctx["used"],misses=ctx["misses"],
           peak_ms=ctx["peak_ms"],probe=ctx["probe"],capture_ms=ctx["capture_ms"],plan_ms=ctx["plan_ms"],
           requested=ctx["proposed"],cut18=ctx["cut18"],cut24=ctx["cut24"],cut29=ctx["cut29"],u_mrad=1000.*abs(plan).max())
    else:
        a,record,y,u=trial(s,r,i,banks,mode,worker,pool,timed,debug=not timed)
        b,v=trial(s,r,i,banks,mode,worker,pool,False,a)
        plan=a["bundle"][0]
    gap=max(float(abs(u-v).max()),float(abs(b-y).max()))
    assert gap<1.e-9 and np.isfinite(y).all(),(mode,gap)
    row=dict(r=r,i=i,method=mode,**record,wire_gap=float(abs(u-v).max()),score_gap=float(abs(y-b).max()))
    return row,plan,y,u,a["miss"]
def offline(r,i,mode):
    # Executed only after both simulated command streams have been reconstructed.
    key=tag(r,i)
    if (r,i)in KK:
        if mode=="previous":return np.load(verify(DIR/"ykbase"/key)/"legal.npz")["references"][0,0,4]
        a=np.load(verify(DIR/"ykplan"/key)/"plans.npz")["alpha"][0,0,KP.index(mode)]
    elif (r,i)in HH:
        if mode=="previous":return np.load(verify(DIR/"yhscene"/key)/"causal.npz")["references"][0,4]
        a=np.load(verify(DIR/"yhplan"/key)/"plan.npz")["alpha"][0,HM.index(mode)]
    else:
        assert (r,i)in QQ
        if mode=="previous":
            from mx_yqbank import read
            return read(r,i)["references"][0,4]
        a=np.load(verify(dest(r,i))/(key+".npz"))["alpha"][0,QP.index(mode)]
    return (T@a).reshape(39,6)
def smoke(out):
    banks=machines(("three","none"))
    data=[]
    with ThreadPoolExecutor(1)as w,ThreadPoolExecutor(2)as p:
        for h,(r,i) in enumerate((HH[1],HH[3],KK[2],KK[73])):
            s=sw_sample(r,i)
            for mode in (TRIALS[:3]if h<2 else ("previous","coarse","three","none")):
                d,a,*_=identity(s,r,i,banks,mode,w,p)
                if mode!="hybrid":
                    d["offline_umrad"]=1.e6*abs(offline(r,i,mode)-a).max()
                else:d["offline_umrad"]=""
                assert d["ready"]==1 and not d["misses"]
                data.append(d)
    export(out/"warm.csv",data)
    result(dict(n=len(data),gap=max(v["wire_gap"]for v in data),score=max(v["score_gap"]for v in data),
          serial=max(v["serial_gap"]for v in data),max_offline=max(v["offline_umrad"]for v in data if v["offline_umrad"]!="")))
def plan():return {"summary":Task("mx_ymcheck.py",files=S,cpu=2,gpu=8700)}
if __name__=="__main__":smoke(Path(os.environ["MX_OUT"]))
