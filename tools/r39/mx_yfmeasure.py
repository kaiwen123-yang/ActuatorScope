"""Training targets for unreported pressure, current and torque extrema between received packets."""
from mx_yaports import (prepare,keys,init_world,readings,plant,GROUP,Task,F,DIR,Path,np,sys,os,json,
    result,export,dep,token,source,verify)
from zs_read import PEAK
from mx_flow import TOP
N=24
def chunks():return [(k,i)for k,(_,n)in GROUP.items()for i in range(0,n,N)]
def tag(k,j):return k+str(j)
SRC=F+("mx_yfmeasure.py","mx_yaports.py","zs_read.py","zk_forecast.py",DIR/"ydgrade/summary/done.json",
    TOP/"experiments/r39/yf_observer.md")
def make(k,j):
    r,i,s,cmd,hold,values=prepare(k,j)
    labels=[];visible=[];gap=0.
    for h,name in enumerate(keys(i)):
        env=init_world(s,r,name,2,0)
        try:
            log=np.stack([env.advance(x,c)for x,c in enumerate(cmd[h])])
        finally:env.reset_parameters()
        z=readings(log.reshape(1250,-1),s[0]["ref"]["request"][:1250],cmd[h])
        full=z[:,30:43];samples=np.column_stack((log[:,0,50],abs(log[:,0,24:30]),abs(log[:,0,32:38])))
        peak=np.maximum(full.max(0),hold[h,...,30:43].max(1))
        gap=max(gap,float(abs(peak-values[h][:,PEAK]).max()))
        # Period-start true sensor states are privileged too. The network receives the noisy historical packets.
        labels.append(z[:,:43]);visible.append(samples)
    plant.robot.cache_clear()
    assert gap<1.e-7,gap
    return np.stack(labels),np.stack(visible),gap
def run(k,j,out):
    z,v,e=map(np.stack,zip(*(make(k,i)for i in range(j,j+N))))
    assert z.shape==(N,2,25,43) and v.shape==(N,2,25,13)
    np.savez(out/"between.npz",interval=z,samples=v)
    result(dict(split=k,j=j,n=N,gap=e.max()))
def plan():
    q={}
    for k,j in chunks():
        a=tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(j,j+N))
        p=tuple(DIR/"zsdata"/("p"+source(k,i))/"done.json"for i in range(j,j+N,2))
        q[tag(k,j)]=Task("mx_yfmeasure.py",(k,j),files=SRC+a+p)
    q["summary"]=Task("mx_yfmeasure.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(tag(k,j))/"result.json").read_text())for k,j in chunks()]
        export(out/"replay.csv",x);result(dict(n=sum(v["n"]for v in x),gap=max(v["gap"]for v in x)))
    else:run(sys.argv[1],int(sys.argv[2]),out)
