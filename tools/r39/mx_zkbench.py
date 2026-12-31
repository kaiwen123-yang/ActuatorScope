"""Probe and no-probe trajectories. Conditional mechanism labels never in legal.npz."""
from zk_io import *
from pathlib import Path
import os,json,sys
from mx_flow import Task,DIR,result,dep
SPLITS={"train":(4080011,720),"tune":(4080012,96),"dev1":(4080013,72),"dev2":(4080014,72)}
def parent(split,j):return j if split.startswith("dev")else 4*(j//2)+j%2
def batches(split):return [split+str(j)for j in range(0,SPLITS[split][1],4)]
def sample(part,j,m,w):
    r=SPLITS[part][0];i=parent(part,j);s=sw_sample(r,i)
    leg=[];label=[]
    for code in range(len(TAPS)):
        x,y=episode(s,m,w,r,i,code,details=True)
        if code:
            for k in ("cmd","memory","obs","meas"):np.testing.assert_array_equal(x[k][:20],leg[0][k][:20])
            np.testing.assert_array_equal(x["meas"][:21],leg[0]["meas"][:21])
        leg.append(x);label.append(y)
    plant.robot.cache_clear()
    return pack(leg),dict(**pack(label),index=i)
def block(split,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0]
    v=[sample(split,t,m,w)for t in range(j,j+4)]
    a,b=[pack(q)for q in zip(*v)]
    assert all(np.isfinite(v).all()for v in (*a.values(),*b.values()))
    save(out/"legal.npz",**a);save(out/"truth.npz",**b)
    result(dict(part=split,first=j,ids=b["index"].tolist(),n=4,calls=4*len(TAPS)))
def join():
    groups={}
    for k,(r,n)in SPLITS.items():
        ids=sum([json.loads((dep(t)/"result.json").read_text())["ids"]for t in batches(k)],[])
        assert len(set(ids))==n and ids==[parent(k,j)for j in range(n)]
        groups[k]=dict(root=r,n=n,families=np.bincount(np.array(ids)%4,minlength=4).tolist())
    result(dict(groups=groups,calls=sum(n*len(TAPS)for r,n in SPLITS.values()),arms=TAPS))
def plan():
    jobs={split+str(i):Task("mx_zkbench.py",(split,i),files=ZFILES)for split,(r,n)in SPLITS.items()for i in range(0,n,4)}
    jobs["summary"]=Task("mx_zkbench.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":join()
    else:block(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
