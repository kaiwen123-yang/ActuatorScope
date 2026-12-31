"""Replay the additional observed packets, with the same controller and original physical nuisance. Label checks are separate."""
from mx_yaports import (F,GROUP,prepare,keys,init_world,plant,source,DIR,Task,verify,dep,result,export,os,np,json,sys,Path,token,TOP)
from mx_wameasure import draw,person,prep_code
from zk_io import controller,probe,load_control,weigh
from zk_solve import wrap
from of_policy import intervene
N=24
FILES=F+("mx_yjdata.py","mx_yaports.py","mx_wameasure.py","zk_io.py","jx_episode.py","zk_solve.py",
         "dx_temporal.py",DIR/"yaports/summary/done.json",TOP/"experiments/r39/yj_protocol.md")
def chunks():return [(k,j)for k,(_,n)in GROUP.items()for j in range(0,n,N)]
def key(k,j):return k+str(j)
def packet(s,m,w,r,i,t,den=2,rep=0,noise=None):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,den,rep);u=[];obs=[]
    try:
        if noise is not None:env.c["noise"][25:64]=noise
        for k in range(30):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,t)
            if k==24:intervene(a,wrap(np.zeros((39,6))),np.zeros(2))
            prior=a.ctrl.pi.committed.copy()
            step=a.step(k,y)[0];np.testing.assert_array_equal(prior,step)
            obs.append(y);u.append(step)
            if k<29:env.advance(k,step)
    finally:env.reset_parameters()
    return np.stack(u),np.stack(obs)
def label(k,j,m,w):
    r,i,s,prefix,hold,values=prepare(k,j)
    with np.load(verify(DIR/"yaports"/key(k,j//4*4))/"response.npz")as f:sensors=f["sensors"][j%4]
    z=[];gap=0.
    for h,world in enumerate(keys(i)):
        p=[];before=None
        for rep in range(2):
            noise=draw(r,i,rep)
            u,a=packet(s,m,w,r,world,prep_code(k,j),noise=noise)
            np.testing.assert_array_equal(prefix[h],u[:25])
            if not rep:before=a[:25]
            else:np.testing.assert_array_equal(a[:25],before)
            e=max(float(abs(hold[h,rep,:5,43:49]-u[25:]).max()),float(abs(sensors[h,rep,:5]+noise[:5]-a[25:]).max()))
            gap=max(gap,e);p.append(np.column_stack((u[25:],a[25:])))
        z.append(np.stack(p))
    plant.robot.cache_clear()
    assert gap<1.e-8,gap
    return np.stack(z),gap
def task(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0]
    z,g=map(np.stack,zip(*(label(k,i,m,w)for i in range(j,j+N))))
    assert z.shape==(N,2,2,5,18)
    np.savez(out/"arrival.npz",observed=z)
    result(dict(split=k,j=j,n=N,gap=g.max()))
def plan():
    q={}
    for k,j in chunks():
        a=tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(j,j+N))
        b=tuple(DIR/"zsdata"/("p"+source(k,i))/"done.json"for i in range(j,j+N,2))
        c=tuple(DIR/"yaports"/key(k,i)/"done.json"for i in range(j,j+N,4))
        q[key(k,j)]=Task("mx_yjdata.py",(k,j),files=FILES+a+b+c)
    q["summary"]=Task("mx_yjdata.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(key(k,j))/"result.json").read_text())for k,j in chunks()]
        export(out/"identity.csv",v);result(dict(n=sum(t["n"]for t in v),observations=sum(t["n"]for t in v)*4*5,gap=max(t["gap"]for t in v)))
    else:task(sys.argv[1],int(sys.argv[2]),out)
