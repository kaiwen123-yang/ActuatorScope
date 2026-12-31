"""Exploratory only. Reconstruct k14 predictions on already seen arms, then read closed-loop scores.
The rank rule never reads the measured outcome, branch, parent id or future noise."""
from mx_wgtrial import GRID,tag,NAMES,EARLY,DIR,verify,Task,dep,export,result,tables,adjust,packseq
from wg_decision import PRE,load,single
from wg_paths import prefix,model,scenarios,support,flags,feasible,replay_horizon,weigh,sw_sample,load_control,plant
from pathlib import Path
import numpy as np,os,json,sys
PREVIOUS=("five","seven","equal","single","no_pose","dual_full","small","physics","surface","noise")
F=PRE+("mx_wgtrial.py","mx_wmpilot.py","mx_wgfinal.py",DIR/"wgfinal/final/done.json")
N=4
def forecast(a,d,mu,U):
    p=support(a,d);base=model(a,d,mu);worlds=scenarios(base)
    old=[replay_horizon(v)["y"]for v in worlds]
    values=[]
    for z in U:
        if not z.any():
            values.append(np.zeros((7,31)));continue
        row=[]
        for w,b in zip(worlds,old):row.append(flags(replay_horizon(w,z)["y"],b,p))
        values.append(row)
    return np.array(values)
def prepare(k,out):
    m=load_control(["fuse"]);ws=weigh();nets=load("joint")
    rows=[]
    for r,i in GRID[k:k+N]:
        saved=np.load(verify(DIR/"wgtrial"/tag(r,i))/"ready.npz")
        a0=saved["u"][:,[NAMES.index(q)for q in PREVIOUS]]
        s=sw_sample(r,i);v=[]
        for h,w in enumerate(ws):
            a,d=prefix(s,r,i,m,w[0]);mu=single(d,nets)[0]
            np.testing.assert_array_equal(d["cmd"],saved["signals"][h,0,:15])
            v.append(forecast(a,d,mu,a0[h]))
        rows.append(v);plant.robot.cache_clear()
    assert np.isfinite(rows).all()
    np.savez(out/"estimated.npz",delta=rows)
    result(dict(n=N,start=k))
def label(k):return "p"+str(k)
def close(out):
    q=np.concatenate([np.load(dep(label(k))/"estimated.npz")["delta"]for k in range(0,len(GRID),N)])
    assert q.shape==(144,3,len(PREVIOUS),7,31)
    gates={};activity=[];ranks=[]
    def put(k,v):
        assert v.shape==(144,3)
        gates[k]=v
    for k in ("hold","hold_risk","short","hold_read","five","seven","equal"):
        put(k,np.full((144,3),NAMES.index(k)))
    for count in (1,3,5,7):
        valid=feasible(q[...,:count,:].max(3))
        value=-q[...,:count,1].max(3)
        score=np.where(valid,value,0.)
        for tag0,arms in (("five",["five"]),("seven",["seven"]),("equal",["equal"]),
                   ("compact",["five","equal","seven"]),("all",PREVIOUS)):
            ids=[PREVIOUS.index(t)for t in arms]
            pos=np.argmax(score[:,:,ids],2)
            row=np.max(score[:,:,ids],2)
            win=np.asarray([NAMES.index(t)for t in arms])[pos]
            for cutoff in (.003,.01):
                take=row>cutoff
                name=tag0+str(count)+"x"+str(int(1000*cutoff))
                put(name,np.where(take,win,NAMES.index("hold_risk")))
                activity.append(dict(policy=name,scenarios=count,threshold=cutoff,n=144,possible=int(take.sum()),
                    some=int(take.any(1).sum()),every=int(take.all(1).sum())))
    # Only after all conditional choices are fixed, read actual scores.
    assigned=np.stack(list(gates.values()),2);scores=[]
    for r,i in GRID:scores.append(np.load(verify(DIR/"wgtrial"/("v"+tag(r,i)))/"actual.npz")["y"])
    y=np.take_along_axis(np.array(scores),assigned[:,:,None,:,None],axis=3)
    methods=tuple(gates)
    stats=tables(out,"explore",y,methods,[(k,"hold_risk")for k in methods[4:]],{"all":list(range(1,len(methods)))})
    adjust(out,"g3");export(out/"trigger.csv",activity)
    for j in np.flatnonzero(stats["large"].any(1)):
        r,i=GRID[j]
        for k,name in enumerate(PREVIOUS):
            v=q[j,:,k]
            for m in (1,3,5,7):
                ranks.append(dict(root=r,parent=i,component=name,scenarios=m,
                    feasible=int(feasible(v[:,:m].max(1)).sum()),minimum_N=-v[:,:m,1].max(),
                    average_N=-v[:,:m,1].mean(),actual_N=(scores[j][:,:,0,1]-scores[j][:,:,NAMES.index(name),1]).mean()))
    if ranks:export(out/"large_diagnosis.csv",ranks)
    result(dict(n=len(y),methods=len(methods),histories=432,parts=len(PREVIOUS),extra_plant_calls=0))
def plan():
    q={}
    for k in range(0,len(GRID),N):
        src=F+tuple(DIR/"wgtrial"/tag(r,i)/"done.json"for r,i in GRID[k:k+N])
        q[label(k)]=Task("mx_wmpilot.py",(k,),files=src)
    q["summary"]=Task("mx_wmpilot.py",("summary",),tuple(q),files=tuple(DIR/"wgtrial"/("v"+tag(r,i))/"done.json"for r,i in GRID))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:prepare(int(sys.argv[1]),out)
