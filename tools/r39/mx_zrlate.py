"""Actions from the actual and predicted high-level histories, with matched lower feedback."""
import os,sys,json
from pathlib import Path
import numpy as np
from mx_zrearly import GROUP,N,parent,batches,RF as EARLY
from zq_select import RF,ensemble,choose,predict
from zq_value import feature_batch
from zp_move import sw_sample,plant,TAPS,episode,wrap,load_control,weigh
from mx_flow import Task,DIR,dep,verify,result
RULES=("hold","rank","equal","small","value")
LF=EARLY+RF+("mx_zrlate.py",)
def choices(d,nets):
    f=feature_batch(d);z=predict(f,nets)
    q=np.stack([choose(d,f,z,r)for r in RULES],-1)
    assert (q<10).all()
    return q.reshape(-1,2,2,len(RULES))
def lock(k,j,out):
    path=verify(DIR/"zrearly"/(k+str(j)))
    d=dict(np.load(path/"steps.npz"))
    p=choices(d,ensemble("joint"))
    v=np.take_along_axis(d["move"],p[...,None,None],axis=3)
    assert v.shape==(N,2,2,len(RULES),39,6)
    assert not v[...,:5,:].any()and np.abs(v).max()<=.005001
    h=d["history"][:,0,0,:19];aux=d["info"][:,0,0,:7]
    np.savez(out/"sealed.npz",moves=v,choice=p,h=h,aux=aux,mu=d["mu"],cmd=d["cmd"][:,:,1])
    result(dict(part=k,first=j,parents=N))
def play(k,j,out):
    from jx_episode import latent
    r=GROUP[k][0];m=load_control(["fuse"]);w=weigh()[0][0]
    d=dict(np.load(dep("pre"+k+str(j))/"sealed.npz"))
    count=0;truth=[];y=[]
    for t in range(N):
        i=parent(k,j+t);s=sw_sample(r,i);truth.append(latent(r,i)[2].mean()-1.)
        cells=[]
        for b,tap in enumerate(TAPS):
            obs=[]
            for rep in (0,1):
                arms=[];memo={}
                for mark in range(2):
                    views=[]
                    for z in d["moves"][t,b,mark]:
                        key=z.tobytes()
                        if key not in memo:
                            value=episode(s,m,w,r,i,tap,wrap(z),rep=rep)
                            np.testing.assert_array_equal(d["cmd"][t,b],value["cmd"][:25])
                            if not memo:before=value["cmd"][:30]
                            np.testing.assert_array_equal(value["cmd"][:30],before)
                            memo[key]=value["y"];count+=1
                        views.append(memo[key])
                    arms.append(views)
                obs.append(arms)
            cells.append(obs)
        y.append(cells);plant.robot.cache_clear()
    values=np.stack(y)
    assert np.isfinite(values).all() and values.shape==(N,2,2,2,len(RULES),40)
    np.testing.assert_array_equal(values[:,:,:,0,0],values[:,:,:,1,0])
    np.savez(out/"truth.npz",y=values,gain=truth)
    result(dict(part=k,first=j,n=N,calls=count))
def grade():
    groups={}
    for k,(r,n)in GROUP.items():
        a=[json.loads((dep(t)/"result.json").read_text())for t in batches(k)]
        assert sum(v["n"]for v in a)==n
        groups[k]=dict(root=r,n=n,calls=sum(v["calls"]for v in a),logical=n*2*2*2*len(RULES))
    result(groups)
def plan():
    jobs={}
    for k,(_,n)in GROUP.items():
        for j in range(0,n,N):
            name=k+str(j)
            jobs["pre"+name]=Task("mx_zrlate.py",("lock",k,j),files=LF+(DIR/"zrearly"/name/"done.json",))
            jobs[name]=Task("mx_zrlate.py",("play",k,j),("pre"+name,))
    jobs["summary"]=Task("mx_zrlate.py",("grade",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1]
    if op=="grade":grade()
    else:dict(lock=lock,play=play)[op](sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
