"""Offline holdout of the realized delayed policy across two sensor draws, two steps and three histories."""
from mx_zmclock import (systems,TASKS,LAG,models_live,ThreadPoolExecutor,run,sw_sample,episode,
                        wrap,joint_contact,LIVE,export)
from mx_zmtrial import tag
from mx_flow import verify,Task,DIR,result,dep
from pathlib import Path
import os,sys,json,csv,numpy as np
def trials():return sorted(key for key,_ in systems())
def collect(r,i,out):
    path=verify(DIR/"zmclock/stream")
    records=list(csv.DictReader(open(path/"systems.csv")))
    old=np.load(path/"tapes.npz")["z"]
    m,ws,n,readers=models_live();s=sw_sample(r,i)
    gap=0.;matched=0;chosen=[];q=[]
    with ThreadPoolExecutor(1)as wr,ThreadPoolExecutor(2)as pool:
        for j,w in enumerate(ws):
            offers=[run(s,m,w[0],n,readers,r,i,LAG,mode,wr,pool,False)for mode in TASKS]
            edit=[a[2]for a in offers]
            chosen.append(edit)
            grouped=[]
            for rep in (0,1):
                for sub in (2,4):
                    base=episode(s,m,w[0],r,i,sub=sub,rep=rep);rows=[base["y"]]
                    for k,z in enumerate(edit):
                        v=episode(s,m,w[0],r,i,z=wrap(z),sub=sub,rep=rep)
                        np.testing.assert_array_equal(base["cmd"][:25+LAG],v["cmd"][:25+LAG])
                        if rep==0 and sub==2:
                            gap=max(gap,abs(v["y"]-offers[k][1]).max())
                            if j==0:
                                ii,mark=next((ii,d)for ii,d in enumerate(records)if
                                       int(d["root"])==r and int(d["parent"])==i and d["mode"]==TASKS[k])
                                if not int(mark["misses"]):
                                    gap=max(gap,abs(old[ii]-z).max());matched+=1
                        rows.append(v["y"])
                    grouped.append(rows)
            q.append(grouped)
    assert gap<1.e-7
    np.savez(out/"outcomes.npz",y=q,edit=chosen)
    result(dict(parent=i,root=r,checks=matched,gap=gap,calls=36))
def close(out):
    p=[dep(tag(r,i))for r,i in trials()]
    info=[json.loads((f/"result.json").read_text())for f in p]
    y=np.stack([np.load(f/"outcomes.npz")["y"]for f in p]);assert y.shape==(24,3,4,3,40)
    rows=[]
    for j,mode in enumerate(TASKS):
        b=y[:,:,:,0];v=y[:,:,:,j+1];z=joint_contact(v,b);gain=b[...,1]-v[...,1]
        rows.append(dict(mode=mode,n=len(y),first=int(z["joint"][:,0,0].sum()),
           four=int(z["joint"][:,0].all(1).sum()),task=int(z["task"].all((1,2)).sum()),
           joint=int(z["joint"].all((1,2)).sum()),large=int((z["joint"]&(gain>.01)).all((1,2)).sum()),
           over5=int(z["over5"].any((1,2)).sum()),mean_N=gain.mean()))
    export(out/"offline.csv",rows)
    result(dict(matched=sum(t["checks"]for t in info),gap=max(t["gap"]for t in info),
           calls=sum(t["calls"]for t in info),n=24))
def plan():
    jobs={tag(r,i):Task("mx_zmtimecheck.py",(r,i),files=LIVE+("mx_zmclock.py","mx_zmtrial.py",DIR/"zmclock/stream/done.json"))
          for r,i in trials()}
    jobs["summary"]=Task("mx_zmtimecheck.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:collect(int(sys.argv[1]),int(sys.argv[2]),out)
