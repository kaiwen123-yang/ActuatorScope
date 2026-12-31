"""Sequential feedback on the original 64 intervals. The measured history belongs to the edited arm."""
from zy_observe import CLOCKS,START,add,observed,B
from zy_train import Stream
from zk_io import controller,init_world,probe,report,intervene
from zk_solve import wrap
import numpy as np
def policy_stream(x,net,mode):
    assert mode in ("follow","hold_packet","correction")
    return Stream(x,net),Stream(x,net)if mode=="correction"else None
def update(stream,blind,first,mode,gain,k,payload):
    if k==24:first=payload.copy()
    actual=stream.step(k,first if mode=="hold_packet"else payload)
    ref=blind.step(k,first)if blind else None
    if actual is None:return first,None
    u=actual if ref is None else actual-ref
    # A coefficient has an irrevocable bound. No normalization by future decisions.
    d=u*gain
    return first,d/max(1.,abs(d).max()/.00120)
def commit(a,k,j,weight,anchor,movement):
    first=START[j]
    assert k==CLOCKS[j] and k+1==24+first and a.ctrl.pi.step==k+1
    assert not B[:first,j+2].any()
    movement[first:]+=B[first:,j+2,None]*weight
    # Add the aggregate reference once in the same order as a signed offline replay.
    a.ctrl.pi.preview[k+1:63]=anchor[first:]+movement[first:]
def run(s,m,w,r,i,x,net,tap=0,gain=1.,mode="follow",base=None,rep=0,sub=2):
    stream,reference=policy_stream(x,net,mode);initial=None
    a=controller(s,m,w,geometry=False);world=init_world(s,r,i,sub,rep)
    log=[];wire=[];sig=[];hit=[];q=[]
    try:
        for k in range(64):
            y=world.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            if k==24:
                anchor=a.ctrl.pi.preview[24:63].copy()
                movement=np.zeros((39,6))if base is None else base.copy()
                if base is not None:intervene(a,wrap(base),np.zeros(2))
            u,f,h,c=a.step(k,y)
            if 24<=k<=CLOCKS[-1]:
                initial,weight=update(stream,reference,initial,mode,gain,k,observed(a,k,u,y))
                if weight is not None:
                    commit(a,k,len(q),weight,anchor,movement);q.append(weight.copy())
            log.append(world.advance(k,u));wire.append(u);sig.append(h);hit.append(c)
    finally:world.reset_parameters()
    y,_=report(a,log,sig,hit,wire)
    assert len(q)==8
    check=B[:,2:]@np.stack(q)
    if base is not None:check+=base
    assert abs(check-movement).max()<1.e-12
    assert not movement[:5].any()and abs(movement).max()<=.005001
    return y,movement,np.stack(wire),np.stack(q)
