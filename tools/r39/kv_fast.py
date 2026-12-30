"""Exact menu reuse under a tighter schedule. Same order, same constraints and same eight step sizes."""
from kv_bank import *
from contextlib import contextmanager
import kv_live

def fastbank(packet,kernel,rate,pool):
    cut,prefix,early=packet
    worlds=[m for gain in HYPOTHESES for m in candidates(cut,kernel,rate,gain)]
    def tangent(m):
        q=replay_horizon(m,tangent=True,trace=False)
        return dict(estimate=m,output=q["y"],G=q["g"],segments=q["peak"])
    # Submit nominal no-edit trajectories immediately, independent of the direction solve.
    futures=[pool.submit(tangent,m)for m in worlds]
    idle=[pool.submit(virtual,worlds[h*3],np.zeros((44,6)))for h in range(3)]
    def one(h,j,alpha,d,ref):
        change=d*alpha
        if abs(d).max()<=1.e-10:return 0.,None
        value=None;low=np.inf
        for t in range(3):
            if t==0:
                sim=replay_horizon(worlds[h*3],change,trace=True)
                value=sim["history"]
            else:sim=replay_horizon(worlds[h*3+t],change)
            y=extend(sim["y"],prefix)
            if not qualifies(y,ref[t]):return 0.,None
            low=min(low,float(ref[t][1]-y[1]))
        return low,value
    queued=[];rays=[]
    for h in range(3):
        info=[f.result()for f in futures[3*h:3*h+3]]
        col=motion_scales(dict(y=info[0]["output"]))
        d=directions(info,col,prefix);rays.append(d)
        ref=[extend(z["output"],prefix)for z in info]
        queued.append([[pool.submit(one,h,j,r,v,ref)for r in FD_RATIOS]for j,v in enumerate(d)])
    mat=np.empty((3,4,44,49));gain=np.zeros((3,3));moves=np.zeros((3,4,44,6))
    for h in range(3):
        mat[h,0]=intervals(idle[h].result()[0])
        for j in range(3):
            results=[q.result()for q in queued[h][j]]
            k=int(np.argmax([x[0]for x in results]));v,hist=results[k]
            gain[h,j]=v
            if v>0.:
                moves[h,1+j]=FD_RATIOS[k]*rays[h][j]
                goal=worlds[h*3]["inputs"][4]
                y=np.column_stack((hist[:,0]-goal[:,3],1000.*(hist[:,3:5]-goal[:,:2]),hist[:,12:24]))
                p=np.column_stack((hist[:,0],abs(hist[:,12:24])))
                mat[h,1+j]=intervals(combine(y,p,hist[:,6:12]))
            else:mat[h,1+j]=mat[h,0]
    assert np.isfinite(mat).all()and not moves[:,:,:5].any()
    return moves,gain,mat,early,prefix,perf_counter()

@contextmanager
def installed():
    old=kv_live.bank;kv_live.bank=fastbank
    try:yield
    finally:kv_live.bank=old
