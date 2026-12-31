"""Independent permanent workers for the three hypothetical gain continuations.
No plant object, family identity, true gain, validation seed or real post-cut observation crosses a pipe."""
import multiprocessing as mp
import numpy as np
from time import perf_counter as now
from concurrent.futures import ThreadPoolExecutor
from zi_preview import (HYP,simulate,packet,spline,split,finalize,delayed,controller,probe,Geometry)
from zz_clock import initialize
from mx_zjswitch import JF
WF=JF+("zj_workers.py","zi_stream.py")
def worker(conn,index):
    try:
        m,w,_,engine,_=initialize()
        conn.send(("ready",index))
        S=spline()
        with ThreadPoolExecutor(5)as pool:
            while True:
                data=conn.recv()
                if data is None:return
                q,q0,tape,coef,kind,mass,sign=data
                h=dict(d=dict(q=q),geo=Geometry(q0),tape=tape)
                a=controller((h,coef,kind,sign),m,w)
                conn.send(("setup",index))
                obs=[];cmd=[];gap=0.
                for k in range(20):
                    sample=conn.recv()
                    if sample is None:return
                    y,actual,tap=sample
                    if not k:a.start_step(y,mass,sign)
                    if k==19:probe(a,tap)
                    u=a.step(k,y)[0]
                    gap=max(gap,float(abs(u-actual).max()))
                    obs.append(y);cmd.append(u.copy())
                cut=now()
                d=simulate(a,obs,cmd,HYP[index]);t1=now()
                pt=packet(a,d,engine,True)
                tasks=[pool.submit(split,pt[0],np.ascontiguousarray(S[:,k:k+8]),True)for k in range(0,40,8)]
                ctx,A,B,C=finalize(pt,tasks,engine,None,True);t2=now()
                direction=delayed(ctx,A,B,C,1,evaluator=lambda b,l,p,u:(u,))
                t3=now()
                conn.send(("ray",direction,t3,np.diff([cut,t1,t2,t3])*1000.,gap))
    except BaseException as e:
        try:conn.send(("failed",type(e).__name__,str(e)[:400]))
        except Exception:pass
        raise
    finally:conn.close()
def receive(c,name):
    t=c.recv()
    if t[0]!=name:raise RuntimeError(t)
    return t
class Pool:
    def __init__(self):self.links=[];self.jobs=[]
    def __enter__(self):
        ctx=mp.get_context("spawn")
        try:
            for i in range(3):
                recv,child=ctx.Pipe()
                task=ctx.Process(target=worker,args=(child,i),daemon=True)
                task.start();child.close();self.links.append(recv);self.jobs.append(task)
            for i,c in enumerate(self.links):assert receive(c,"ready")[1]==i
            return self
        except BaseException:
            self.__exit__(True,None,None);raise
    def __exit__(self,failed,*args):
        for c in self.links:
            try:c.send(None)
            except (EOFError,OSError):pass
        for c in self.links:c.close()
        for j in self.jobs:
            if failed and j.is_alive():j.terminate()
            j.join()
        if not failed:assert all(t.exitcode==0 for t in self.jobs)
    def setup(self,s):
        h,coef,kind,sign=s
        args=(h["d"]["q"],h["geo"].q0,h["tape"],coef,kind,h["d"]["m0"],sign)
        for c in self.links:c.send(args)
        for j,c in enumerate(self.links):assert receive(c,"setup")[1]==j
    def send(self,y,u,tap):
        for c in self.links:c.send((y,u,tap))
    def get(self,index):return receive(self.links[index],"ray")
