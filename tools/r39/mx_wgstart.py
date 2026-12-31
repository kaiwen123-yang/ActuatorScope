"""Early servo cut at k=14. Truth lives solely in the simulator and supervised label file."""
from zk_io import controller,init_world,state,sw_sample,load_control,weigh,snapshot,plant,ZFILES
from mx_flow import DIR,Task,dep,result,verify
from qx_stats import export
from pathlib import Path
import numpy as np,os,sys,json
from mx_zkstate import inputs,STATEFILES
EARLY=STATEFILES+("mx_wgstart.py","qx_stats.py","jx_episode.py","zk_io.py")
GROUP=dict(fit=(4250011,2048),cal=(4250012,192),dev=(4250013,192))
K=14
N=16
def parent(k,j):return j if k=="dev"else j//2*4+j%2
def batches(k):return [k+str(j)for j in range(0,GROUP[k][1],N)]
def prefix(s,r,i,m,w,label=False):
    a=controller(s,m,w,geometry=False)
    env=init_world(s,r,i,2,0)
    cmd=[];obs=[]
    try:
        for t in range(K+1):
            y=env.sensed(t);obs.append(y)
            if not t:a.start_step(y,s[0]["d"]["m0"],s[3])
            u=a.step(t,y)[0];cmd.append(u)
            if t<K:env.advance(t,u)
        d=state(a,obs,cmd)
        if label:
            # Pre-switch only. No random switch time, magnitude or class is used as a training label here.
            np.testing.assert_array_equal(env.c["kp"][:K+1],np.ones_like(env.c["kp"][:K+1]))
            actual=snapshot(env.o)
            current=env.o.args[0][30:36].copy()/a.obs.filter.obs.device.o.args[0][30:36]-1.
            material=env.c["env"][K*50,2:9].copy()
            force=env.advance(K,u)[0,50]
            return d,dict(shift=current,true=actual,material=material,force=force)
        return a,d
    finally:env.reset_parameters()
def pack(data):
    return {k:np.stack([v[k]for v in data])for k in data[0]}
def make(k,j,out):
    m=load_control(["fuse"]);ws=weigh()
    r=GROUP[k][0]
    xs=[];labels=[]
    for n in range(j,j+N):
        i=parent(k,n);s=sw_sample(r,i)
        w=ws[n%3 if k!="dev"else 0][0]
        a,b=prefix(s,r,i,m,w,True)
        xs.append({t:a[t]for t in ("per","obs","memory","diag","anchor","est","nominal","mat","cmd")})
        labels.append(b)
        plant.robot.cache_clear()
    inputs=pack(xs);truth=pack(labels)
    assert inputs["cmd"].shape==(N,K+1,6)and truth["true"].shape==(N,42)
    assert all(np.isfinite(v).all()for v in (*inputs.values(),*truth.values()))
    np.savez(out/"inputs.npz",**inputs)
    np.savez(out/"labels.npz",**truth)
    result(dict(k=k,begin=j,parents=[parent(k,n)for n in range(j,j+N)],n=N))
def close(out):
    rows=[]
    for k,(r,n)in GROUP.items():
        data=[json.loads((dep(t)/"result.json").read_text())for t in batches(k)]
        p=sum((q["parents"]for q in data),[])
        assert p==[parent(k,i)for i in range(n)]
        rows.append(dict(split=k,root=r,n=n,ticks=K+1,**dict(zip(("memory","rate","play","reversal"),np.bincount(np.array(p)%4,minlength=4)))))
    export(out/"early.csv",rows);result(dict(n=sum(v["n"]for v in rows),packets=K+1))
def plan():
    q={k+str(j):Task("mx_wgstart.py",(k,j),files=EARLY)for k in GROUP for j in range(0,GROUP[k][1],N)}
    q["summary"]=Task("mx_wgstart.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:make(sys.argv[1],int(sys.argv[2]),out)
