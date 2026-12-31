"""Measured conditional response of the actuator to the emitted position stream.
Counterfactual supervision only. The recorded neutral commands and hidden state never enter a controller."""
from mx_wameasure import (DATA,GROUP,person,keys,sw_sample,init_world,token,source,plant,
       DIR,verify,Task,result,dep,export,Path,np,os,sys,json)
from zs_basis import matrix,IDX
from kv_learn import intervals
from kv_feedback import measured
from mx_core import clip_command
from mx_flow import TOP
N=4
SCALES=(.00003,.00030)
F=tuple(dict.fromkeys(DATA+("mx_yaports.py","ya_queue.py","zk_pool.py","mx_tmux.sh","mx_core.py",
      "dx_plant.py","dx_contact.py","dx_duet.py","dx_temporal.py","kv_learn.py","kv_feedback.py","zs_basis.py",
      TOP/"experiments/r39/ya_plan.md",DIR/"wameasure/summary/done.json")))
def blocks():return [(k,j)for k,(_,n)in GROUP.items()for j in range(0,n,N)]
def key(k,j):return k+str(j)
def reference():
    v=matrix()[:,12:].T.reshape(48,39,6)
    return np.concatenate((v,-v))
def inject(u,previous,origin,scale):
    v=u[None]+scale*reference()
    x=np.empty_like(v);prev=previous
    for i in range(39):
        x[:,i]=np.clip(v[:,i],np.maximum(prev-.025,origin-.12),np.minimum(prev+.025,origin+.12))
        prev=x[:,i]
    assert abs(x[:,:5]-u[None,:5]).max()<1.e-10
    x[:,:5]=u[None,:5]
    assert abs(x-origin).max()<=.12000001 and abs(np.diff(x,axis=1)).max()<=.02500001
    return x,int((abs(x-v).max((1,2))>1.e-10).sum())
def readings(v,g,u):
    return np.concatenate((intervals(measured(v,g,u)),v[::50,12:18],v[::50,24:30]),1)
def cost(Y,early,release):
    q=Y[:,15:30];a=early[:,15:30]
    full=np.vstack((a,q));hold=full[20:46]
    power=lambda z:np.sqrt((z*z).mean(0))
    prior=early[:,30:43].max(0);peak=np.maximum(prior,Y[:,30:43].max(0))
    X=power(full);W=power(hold)
    return np.r_[X[0],W[0],np.linalg.norm(X[1:3]),np.linalg.norm(W[1:3]),peak[0],release,X[3:],peak[1:]]
def prepare(k,j):
    r=GROUP[k][0];i=person(k,j);s=sw_sample(r,i)
    path=verify(DIR/"zsdata"/("p"+source(k,j)))
    with np.load(path/"legal.npz")as f:prefix=f["cmd"][j%2]
    with np.load(verify(DIR/"wameasure"/token(k,j,0))/"response.npz")as u:
        hold=u["hold"];values=u["y"][:,:,0][...,IDX]
    return r,i,s,prefix,hold,values
def get_one(s,r,arm,cmd,hold,values,short=False):
    env=init_world(s,r,arm,2,0)
    goal=s[0]["ref"]["request"];origin=s[0]["ref"]["q"]
    data=[];gap=0.;err=0.;checks=0;lag=0.;count=0
    try:
        v=np.vstack([env.advance(t,c)for t,c in enumerate(cmd)])
        early=readings(v,goal[:1250],cmd)
        state=env.o.state()
        # All externally assigned gain jumps are over by k=22. Reuse a constant suffix parameter block.
        assert not env.c.get("dynamic",False)
        for variable in ("kp","kt"):
            f=env.c[variable][25:64]
            np.testing.assert_array_equal(f,np.broadcast_to(f[0],f.shape))
        def play(u):
            env.o.restore(state)
            log=env.o.step(np.repeat(u,50,axis=0),env.c["env"][1250:3200])
            fp=readings(log,goal[1250:3200],u)
            return fp,cost(fp,early,log[1650:,50].max())
        for neutral,target in zip(hold,values):
            u=neutral[:,43:49];x0,q0=play(u)
            gap=max(gap,float(abs(x0[:,:49]-neutral).max()),float(abs(q0-target).max()))
            checks+=1
            dv=[];G=[];clips=[];curve=[]
            for amplitude in SCALES:
                actions,hit=inject(u,cmd[-1],origin,amplitude)
                clips.append(hit)
                if short:actions=actions[np.r_[0,6,18,47,48,54,66,95]]
                seq,ys=map(np.stack,zip(*(play(z)for z in actions)))
                count+=len(ys)
                a=len(seq)//2
                change=(seq[:a]-seq[a:])/(2.*amplitude)
                slope=(ys[:a]-ys[a:])/(2.*amplitude)
                # No command can alter a sensor packet captured before the actuator can react.
                onset=(actions[:a]!=actions[a:]).any(-1).cumsum(1)>0
                earlymask=~np.concatenate((np.zeros((a,1),bool),onset[:,:-1]),1)
                lag=max(lag,float(abs(change[:,:,49:][earlymask]).max()))
                if not short:
                    err=max(err,float(abs(change[:,:,43:49]-(actions[:a]-actions[a:])/(2.*amplitude)).max()))
                dv.append(change.astype("f"));G.append(slope.T)
                curve.append(np.stack(((ys[:a]+ys[a:])*.5-q0,(ys[:a]-ys[a:])*.5),-1))
            data.append((np.stack(dv),np.stack(G),np.stack(curve),np.asarray(clips),x0[:,49:]))
    finally:env.reset_parameters()
    assert max(gap,lag,err)<1.e-7,(gap,lag,err)
    return tuple(map(np.stack,zip(*data))),[gap,lag,err,count,checks]
def subject(k,j,short=False):
    r,i,s,prefix,hold,values=prepare(k,j);data=[];info=[]
    for arm,u,x,v in zip(keys(i),prefix,hold,values):
        g,q=get_one(s,r,arm,u,x,v,short)
        data.append(g);info.append(q)
    plant.robot.cache_clear()
    return tuple(map(np.stack,zip(*data))),np.asarray(info)
def run(k,j,out):
    d,v=zip(*(subject(k,i)for i in range(j,j+N)))
    t=np.vstack(v)
    W,G,H,m,obs=map(np.stack,zip(*d))
    assert W.shape==(N,2,2,2,48,39,61)and G.shape==(N,2,2,2,30,48)
    assert np.isfinite(W).all()and np.isfinite(G).all()and np.isfinite(H).all()
    np.savez(out/"response.npz",W=W,G=G,parts=H,clips=m,sensors=obs)
    result(dict(split=k,start=j,n=N,interventions=int(t[:,3].sum()),holds=int(t[:,4].sum()),
             maxgap=float(t[:,0].max()),early=float(t[:,1].max()),command=float(t[:,2].max()),
             clips=m.sum((0,1,2)).tolist()))
def plan():
    a={}
    for k,j in blocks():
        files=tuple(DIR/"wameasure"/token(k,h,0)/"done.json"for h in range(j,j+N))
        sources=tuple(DIR/"zsdata"/("p"+source(k,h))/"done.json"for h in range(j,j+N,2))
        a[key(k,j)]=Task("mx_yaports.py",(k,j),files=F+files+sources)
    a["summary"]=Task("mx_yaports.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[]
        for k,(r,n)in GROUP.items():
            x=[json.loads((dep(key(k,j))/"result.json").read_text())for s,j in blocks()if s==k]
            assert sum(t["n"]for t in x)==n
            rows.append(dict(split=k,root=r,n=n,interventions=sum(t["interventions"]for t in x),
              holds=sum(t["holds"]for t in x),maxgap=max(t["maxgap"]for t in x),early=max(t["early"]for t in x),
              command=max(t["command"]for t in x),clips_small=sum(t["clips"][0]for t in x),
              clips_large=sum(t["clips"][1]for t in x)))
        export(out/"audit.csv",rows)
        result(dict(n=sum(r["n"]for r in rows),interventions=sum(r["interventions"]for r in rows),
             holds=sum(r["holds"]for r in rows),maxgap=max(r["maxgap"]for r in rows)))
    else:run(sys.argv[1],int(sys.argv[2]),out)
