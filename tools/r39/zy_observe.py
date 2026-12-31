"""One-packet causal command knots. Each weight is decided once, with a full packet of slack."""
import numpy as np
from zs_basis import basis,FILES
from zk_io import controller,init_world,probe,report
B=basis()
START=np.array([np.flatnonzero(B[:,j]>0.)[0]for j in range(2,10)])
CLOCKS=START+23
assert CLOCKS[0]==28 and np.unique(CLOCKS).size==8
OBSFILES=FILES+("zy_observe.py",)
def observed(a,k,u,y):
    # This function is called after the k-th command and packet have been processed.
    # No private world state, analytical derivative, or next packet is an argument.
    r=a.ref
    tip=a.geom.terms(y[:6])[4]
    target=r["request"][k*50]
    z=a.sensor.estimate[-1]
    return np.r_[y[:6]-r["start"],y[6:],u-r["last"],u-y[:6],z,
        1000.*(tip-target[:3]),z[0]-target[3],a.ctrl.pi.integral,
        a.sensor.raw[-1],a.sensor.memory[-1]]
def add(a,k,j,c):
    # Controller stores the u_(k+1) preview at k. At the end of step k, u_(k+1) is committed.
    assert k==CLOCKS[j] and a.ctrl.pi.step==k+1
    first=START[j];weights=B[first:,j+2]
    assert not B[:first,j+2].any()
    assert len(weights)==63-(k+1)
    a.ctrl.pi.preview[k+1:63]+=weights[:,None]*c
def history(s,m,w,r,i,tap=0,rep=0,sub=2):
    a=controller(s,m,w,geometry=False);world=init_world(s,r,i,sub,rep)
    obs=[];log=[];wire=[];signal=[];flags=[]
    try:
        for k in range(64):
            y=world.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u,f,h,hit=a.step(k,y)
            if 24<=k<=CLOCKS[-1]:obs.append(observed(a,k,u,y))
            wire.append(u);flags.append(hit);signal.append(h);log.append(world.advance(k,u))
    finally:world.reset_parameters()
    score,tr=report(a,log,signal,flags,wire)
    return np.stack(obs),score,tr
