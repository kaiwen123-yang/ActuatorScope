"""Independent Q simulation API. No archived actions, weights or outcome inputs.

Inputs include latent plant state for the private simulator only. Output
Q is achieved whole-episode RMS in mrad, never a signal to the GN controller.
"""
import numpy as np

from p14_cause import B,library,verify_execution


def disturbance(d,root):
    source,noise=[],[]
    for i,pid in enumerate(d["parent"]):
        rng=np.random.default_rng([root,2,int(pid),i%8//2])
        source.append(np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200)))
        noise.append(rng.normal(0.,.15,(200,2)))
    return np.asarray(source,np.int32),np.asarray(noise,np.float64)


def intervene(lib,d,committed,forced,source,noise,workers=4,verify=True):
    n=len(d["parent"])
    assert n%8==0 and 1<=workers<=5
    req=np.ascontiguousarray(forced,dtype=np.int8)
    assert req.shape==(n,req.shape[1],12) and -1<=req.min()<=req.max()<7
    source=np.ascontiguousarray(source,np.int32)
    noise=np.ascontiguousarray(noise,np.float64)
    assert source.shape==(n,200) and noise.shape==(n,200,2) and np.all(source<np.arange(200))
    assert (source[:,3:]>=0).all() and (np.diff(source,axis=1)>=0).all()
    assert np.isfinite(noise).all()
    assert np.array_equal(committed,d["rx"][:,200:,0])
    args=[B,np.ascontiguousarray(d["rx"],np.float64),np.ascontiguousarray(committed,np.float64)]
    args.extend(np.ascontiguousarray(d[k],np.float64) for k in ("plan","gain","ref","cut","params"))
    shapes=((96,16),(n,240,8),(n,40),(n,7,200),(n,7),(n,200),(n,19),(n,16))
    assert all(v.shape==shape and np.isfinite(v).all() for v,shape in zip(args,shapes))
    assert not ((args[-1][:,8]==2)&(args[-1][:,9]==1)).any()
    action=np.empty_like(req)
    pair=np.empty_like(req)
    y=np.empty((n,req.shape[1],200))
    nodes=np.zeros(n,np.int32)
    args.extend([source,noise,req,action,pair,y,nodes])
    lib.cause_run(n,workers,req.shape[1],*(v.ctypes.data for v in args))
    assert np.isfinite(y).all() and (nodes>0).all()
    np.testing.assert_array_equal(action,np.where(req>=0,req,pair//7))
    if verify:
        verify_execution(d,action,y)
    return dict(action=action,policy=pair,y=y,nodes=nodes,
                cost=1000*np.sqrt(((y-d["ref"][:,None])**2).mean(-1)))


def generate(lib,d,committed,workers=4,ticks=tuple(range(12)),noise_root=13121631,verify=True):
    """Return [n,len(ticks),7] Q, [n,12] GN pair, [n,200] realized GN y.

    Use input batches starting at a complete parent. For the historical HM
    sample use noise_root=111216. Independent dev examples use 13121631.
    """
    n=len(d["parent"])
    assert len(ticks)>0 and len(set(ticks))==len(ticks) and min(ticks)>=0 and max(ticks)<12
    forced=np.full((n,1+len(ticks)*7,12),-1,dtype=np.int8)
    for j,t in enumerate(ticks):
        forced[:,1+j*7:8+j*7,t]=np.arange(7)
    result=intervene(lib,d,committed,forced,*disturbance(d,noise_root),workers,verify)
    pair=result["policy"][:,0]
    baseline=result["y"][:,0]
    q=result["cost"][:,1:].reshape(n,len(ticks),7)
    for j,t in enumerate(ticks):
        idx=np.arange(n)
        test=result["y"][:,1+j*7:8+j*7]
        np.testing.assert_array_equal(test[idx,pair[:,t]//7],baseline)
        np.testing.assert_array_equal(test[:,:,:17*t],np.repeat(baseline[:,None,:17*t],7,1))
    return dict(q=q,gn_pair=pair,gn_y=baseline,gn_rms=result["cost"][:,0],nodes=result["nodes"])
