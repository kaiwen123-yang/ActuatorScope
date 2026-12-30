"""Single-stream four-action implementation. The worker observes no post-cut data.
Prepare all three gain possibilities. At 1200 ms route once, using only arrived estimates.
"""
from nr_select import *
from jx_control import HYPOTHESES,candidates
from dx_directional import FD_RATIOS
from kv_live import episode
from jx_episode import run_stream
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import kv_live as clock
import time
TIME_ROOT=4050021
CPU=20
SLOTS=(0,3,4,5,6)
LIVE_SRC=SELECT_FILES+("mx_nrjoint.py","mx_nrresult.py","nr_live.py",DIR/"nrresult/summary/done.json")
def prepare(packet,kernel,rate,pool=None):
    cut,prefix,early=packet
    worlds0=[v for g in HYPOTHESES for v in candidates(cut,kernel,rate,g)]
    # Acceptance uses three nominal and two antithetic trajectories for a common direction.
    # Local directions use only the currently hypothesized gain.
    class Inline:
        def __init__(self,fn,*args):self.val=fn(*args)
        def result(self):return self.val
    submit=pool.submit if pool is not None else Inline
    eye=np.ascontiguousarray(np.eye(44)[:,4:])
    queue=[submit(linearise,dict(v,basis=np.ascontiguousarray(eye[:,j:j+8])))for v in worlds0 for j in range(0,40,8)]
    tables=[]
    for k in range(9):
        items=[p.result()for p in queue[k*5:k*5+5]]
        tables.append(dict(items[0],G=np.concatenate([u["G"]for u in items],-1)))
    def search(group,ray,a):
        if abs(ray).max()<=1.e-10:return 0.
        d=ray*a;v=np.inf
        for item in group:
            b=extend(item["output"],prefix)
            y=extend(replay_horizon(item["estimate"],d)["y"],prefix)
            if not qualifies(y,b):return 0.
            v=min(v,float(b[1]-y[1]))
        return v
    def tangent(group,k):return solve_grid(group,prefix,k)
    groups=[]
    for h in range(3):
        local=tables[3*h:3*h+3]
        common=[tables[j]for j in (0,3,6)]+local[1:]
        for group in (local,common):
            for form in ("free","smooth"):groups.append((group,submit(tangent,group,form)))
    prepared=[]
    for group,f in groups:
        ray=f.result()
        prepared.append((ray,[submit(search,group,ray,r)for r in FD_RATIOS]))
    q=np.zeros((3,5,44,6));gain=np.zeros((3,5))
    for j,(ray,cases)in enumerate(prepared):
        h=j//4;k=j%4+1
        vals=[v.result()for v in cases];best=int(np.argmax(vals))
        if vals[best]>0.:
            q[h,k]=ray*FD_RATIOS[best];gain[h,k]=vals[best]
    def forecast(j,k):
        h=j//3
        raw=replay_horizon(worlds0[j],q[h,k],trace=True)
        return raw["history"],raw["y"]
    jobs=[submit(forecast,j,k)for j in range(9)for k in range(5)]
    vals=[v.result()for v in jobs]
    history=np.stack([v[0]for v in vals]).reshape(3,3,5,2200,32)
    levels=np.stack([extend(vals[j*15+k][1],prefix)for j in range(3)for k in range(5)]).reshape(3,5,-1)
    def features(j):
        mat=history[j];complete=[]
        for k in range(5):
            complete.append(np.stack([signature(v[0,:,12:24],v[k,:,12:24],prefix[1][1:])for v in mat]))
        goal=worlds0[3*j]["inputs"][4];typ=[]
        for x in mat[0]:
            a=np.column_stack((x[:,0]-goal[:,3],1000.*(x[:,3:5]-goal[:,:2]),x[:,12:24]))
            typ.append(intervals(combine(a,np.column_stack((x[:,0],abs(x[:,12:24]))),x[:,6:12])))
        return np.stack(typ),np.stack(complete)
    extra=[submit(features,j)for j in range(3)];z=[v.result()for v in extra]
    data=dict(trace=np.stack([a[0]for a in z]),features=np.stack([a[1]for a in z]),gain=gain,values=levels,moves=q)
    return q,data,prefix,early,None,time.perf_counter()
def choose_live(plan,h,at,w,method):
    d={k:v[h:h+1]for k,v in plan[1].items()}
    d.update(obs=at[0][None],hidden=at[1][None],hyp=np.array([h]),prior=plan[2][0][None],past=plan[2][1][None])
    p=inputs(d,"parts")
    a=assess_weight(d,w[3],"parts",p)[0];b=assess_weight(d,w[3],"cause",p)[0]
    score=.5*(a+b);score[:,3:5]-=.055
    return int(pick(score,d["gain"]>0.)[0])
def models_live():return (*bundles(),weights(0,True))
@contextmanager
def deployment():
    old=clock.bank,clock.select
    clock.bank,clock.select=prepare,choose_live
    try:yield
    finally:clock.bank,clock.select=old
