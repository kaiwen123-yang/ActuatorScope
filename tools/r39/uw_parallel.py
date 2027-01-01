"""Retest the same optimizer with overlapped low-level forecasting, cached state inference and parallel scene integration."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter as now
from mx_yadirect import bound
from vb_signal import sense
import ut_worker as prior
from uj_core import history,virtual,model,simulate,cost,evaluate,rows,update,T,infer
from vk_worker import worlds,Geometry
def init():
    global pool
    prior.init()
    pool=ThreadPoolExecutor(8)
def receipt(z,t):
    return simulate(z,trace=t)["history"][::50,6:12].copy()
def plan(live,base,obs,clean,alpha):
    g=prior.g
    live.geom=g;base.geom=g
    actor=prior.remote
    assert actor.ctrl.pi.step==33
    np.testing.assert_array_equal(actor.ctrl.pi.committed,base.ctrl.pi.committed)
    free=infer(np.stack(clean)[None],prior.n)
    reader=pool.submit(virtual,actor,free[0][0,-1],np.zeros((31,6)))
    current=infer(np.stack(obs)[None],prior.n)
    H,P=history(current[0][0]);K,Q=history(free[0][0])
    raw,_=bound(model,world_set=worlds,infer=lambda x,n:free)(base,32,clean,prior.n)
    holds=[pool.submit(receipt,w,True)for w in raw]
    W,_=bound(model,world_set=worlds,infer=lambda x,n:current)(live,32,obs,prior.n)
    u=reader.result()[0];sample=[v.result()for v in holds];old=(T@alpha).reshape(39,6)[8:]
    tapes=[u+t-sample[0]for t in sample]
    tangent=[pool.submit(evaluate,w,t,old,True)for t,w in zip(tapes,W)]
    shadows=[pool.submit(evaluate,w,t,np.zeros_like(t),False)for t,w in zip(tapes,raw)]
    cases=[];der={}
    for t,w,x,b in zip(tapes,W,tangent,shadows):
        N=cost(b.result(),Q)[0][:30];der[id(w)]=x.result()
        cases.append((t,w,dict(used=H,free=K,past=P,freepeak=Q,natural=N)))
    def query(w,t,z,gradient):
        assert gradient and np.array_equal(z,old)
        return der[id(w)]
    values=bound(rows,evaluate=query)(cases,g,alpha)
    memo={}
    def batch(w,wire,move,derivative):
        assert not derivative
        k=move.tobytes()
        if k not in memo:memo[k]={id(v):pool.submit(evaluate,v,t,move,False)for t,v,p in cases}
        return memo[k][id(w)].result()
    move,stats=bound(update,evaluate=batch)(cases,alpha,values,True)
    return move,stats,now()
def make():
    return ProcessPoolExecutor(1,mp_context=get_context("spawn"),initializer=init)
episode=bound(prior.episode,plan=plan)
