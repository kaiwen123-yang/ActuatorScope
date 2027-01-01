"""Concurrent closed-loop and scene workers. Exchange only the prior's forecast, never scorer values."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from multiprocessing import get_context
from time import perf_counter as now
from mx_yadirect import bound
import ut_worker as prior
from uj_core import history,virtual,model,simulate,cost,evaluate,rows,update,T,infer
from vk_worker import worlds,Geometry,precompute
def boot(kind,channel):
    global port,net,threads
    port=channel
    prior.setup(74002)
    if kind=="control":prior.init()
    else:
        net=prior.models("paired");threads=ThreadPoolExecutor(5)
def prepare(q,qr):
    global geometry
    geometry=Geometry(q);precompute(qr,33)
def closed(clean):
    x=infer(np.stack(clean)[None],prior.n)
    assert prior.remote.ctrl.pi.step==33
    u,_=virtual(prior.remote,x[0][0,-1],np.zeros((31,6)))
    port.send(u)
def scene(a,h):
    a.geom=geometry
    v=infer(np.stack(h)[None],net)
    W,_=bound(model,world_set=worlds,infer=lambda *a:v)(a,32,h,net)
    return W,v
def natural(base,clean):
    w,x=scene(base,clean);K,Q=history(x[0][0])
    a=[threads.submit(simulate,v,trace=True)for v in w]
    u=port[0].recv();assert u is not None
    sample=[f.result()["history"][::50,6:12].copy()for f in a]
    wires=[u+t-sample[0]for t in sample]
    runs=[threads.submit(evaluate,v,t,np.zeros_like(t),False)for t,v in zip(wires,w)]
    port[1].send((wires,K,Q,[cost(job.result(),Q)[0][:30]for job in runs]))
def plan(live,obs,alpha):
    w,x=scene(live,obs);H,P=history(x[0][0])
    wires,K,Q,ref=port.recv()
    cases=[(t,v,dict(used=H,free=K,past=P,freepeak=Q,natural=N))for t,v,N in zip(wires,w,ref)]
    memo={}
    def act(v,t,z,gradient):
        key=gradient,z.tobytes()
        if key not in memo:memo[key]={id(p):threads.submit(evaluate,p,u,z,gradient)for u,p,r in cases}
        return memo[key][id(v)].result()
    values=bound(rows,evaluate=act)(cases,geometry,alpha)
    z,stats=bound(update,evaluate=act)(cases,alpha,values,True)
    return z,stats,now()
class Broker:
    def __init__(self):
        ctx=get_context("spawn");l,r=ctx.Pipe(False);x,y=ctx.Pipe(False)
        self.work=[ProcessPoolExecutor(1,mp_context=ctx,initializer=boot,initargs=args)
              for args in (("control",r),("free",(l,y)),("live",x))]
        self.senders=(r,y)
        self.jobs=[]
    def __enter__(self):return self
    def finish(self):
        for job in self.jobs:job.result()
        self.jobs=[]
    def __exit__(self,*exc):
        self.finish()
        for p in self.work:p.shutdown(wait=True)
    def submit(self,fn,*args):
        actor,free,live=self.work
        if fn is prior.start:
            self.finish()
            for item in (free,live):self.jobs.append(item.submit(prepare,args[0],args[-1]))
            return actor.submit(fn,*args)
        if fn is prior.packet:return actor.submit(fn,*args)
        assert fn is prior.plan
        a,b,x,clean,alpha=args
        for job,sender in zip((actor.submit(closed,clean),free.submit(natural,b,clean)),self.senders):
            def guard(f,p=sender):
                if f.exception()is not None:p.send(None)
            job.add_done_callback(guard)
            self.jobs.append(job)
        return live.submit(plan,a,x,alpha)
