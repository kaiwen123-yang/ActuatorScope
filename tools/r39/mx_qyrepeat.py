"""Repeat both actual time-test recipes without time pressure, never retune by future or substep."""
from mx_qyfast import parallel
import mx_qxclock as c
from mx_qxarena import execute_now
from mx_qxmenu import name
from mx_flow import Task,DIR,verify,dep,result
from qx_stats import export
from pathlib import Path
import csv,json,numpy as np,sys,os
def systems():
    d=verify(DIR/"qygpu/clock")
    rows=list(csv.DictReader(open(d/"systems.csv")))
    return {(int(v["root"]),int(v["parent"]),int(v["arms"])):v for v in rows}
def units():return sorted(set((r,i)for r,i,n in systems()))
def check(r,i,weights=None):
    table=systems();m=c.load_control(["fuse"]);ws=c.weigh()if weights is None else weights
    nets=c.ensemble("coupled");sample=c.sw_sample(r,i)
    c.first=parallel;c.loop();c.all_steps()
    picks=[];execute=[];gap=0.;calls=0
    with c.ThreadPoolExecutor(1)as wr,c.ThreadPoolExecutor(1)as pool:
        for j,w in enumerate(ws):
            # Freeze the two decisions before either hidden suffix is inspected.
            q=[c.episode(sample,r,i,m,w[0],nets,k,wr,pool,False)for k in (False,True)]
            picks.append([b[0]["chosen"]for b in q])
            rows=[]
            for rep in (0,1):
                for sub in (2,4):
                    d=execute_now(sample,m,w[0],r,i,np.zeros((44,6)),np.zeros(2),rep,sub)
                    base=d["y"];calls+=1
                    row=[base]
                    for k,(mark,y,z,f,cmd)in enumerate(q):
                        alt=execute_now(sample,m,w[0],r,i,z,f,rep,sub);calls+=1
                        if rep==0 and sub==2:
                            gap=max(gap,abs(alt["y"]-y).max(),abs(alt["cmd"]-cmd).max())
                            if j==0:
                                t=table[r,i,k+2]
                                assert mark["chosen"]==int(t["chosen"])and int(t["active"])==1 and int(t["misses"])==0
                                gap=max(gap,abs(float(t["slide_N"])-(base[1]-y[1])))
                        row.append(alt["y"])
                    rows.append(row)
            execute.append(rows)
    assert gap<1.e-7;assert np.isfinite(execute).all()
    return np.array(execute),np.array(picks),float(gap),calls
def summarize(out):
    records=[];gap=0.;calls=0
    for r,i in units():
        p=dep(name(r,i));v=np.load(p/"scored.npz")
        q=json.loads((p/"result.json").read_text());gap=max(gap,q["gap"]);calls+=q["calls"]
        x=v["y"];assert x.shape==(3,4,3,40)
        for k in range(2):
            y=x[:,:,k+1];b=x[:,:,0];f=c.joint_contact(y,b)
            gain=b[...,1]-y[...,1]
            row=dict(arms=k+2,first_joint=int(f["joint"][0,0]),four=int(f["joint"][0].all()),
                    task=int(f["task"].all()),joint=int(f["joint"].all()),large=int(f["joint"].all()and gain.min()>.01),
                    over5=int(f["over5"].any()),stable=int(np.ptp(v["choices"][:,k])==0))
            records.append(row)
    sums=[]
    for n in (2,3):
        rows=[v for v in records if v["arms"]==n]
        assert len(rows)==24 and sum(v["first_joint"]for v in rows)==3
        sums.append(dict(arms=n,n=len(rows),**{k:sum(v[k]for v in rows)for k in rows[0]if k!="arms"}))
    export(out/"repeat.csv",sums)
    result(dict(n=len(records)//2,matched=48,max_gap=gap,calls=calls))
def plan():
    tasks={name(r,i):Task("mx_qyrepeat.py",(r,i),files=c.plan()["clock"].files+
                ("mx_qyfast.py","mx_qxclock.py",DIR/"qygpu/clock/done.json"))for r,i in units()}
    tasks["summary"]=Task("mx_qyrepeat.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:
        r,i=map(int,sys.argv[1:]);y,s,g,calls=check(r,i)
        np.savez(out/"scored.npz",y=y,choices=s)
        result(dict(root=r,parent=i,gap=g,calls=calls))
