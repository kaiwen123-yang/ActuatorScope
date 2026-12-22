"""Numerical, timing equivalence, measurement boundary and common-prefix invariants."""
import numpy as np
import torch as t
import p1g_refine as r
from p1g_refine import p,b,T

def check():
    b.setup()
    d=p.get('pilot')
    a=d['params'][:,None].copy();cmd=d['commands'];u=d['plans']
    h,y=p.simulate(a,cmd,u,8)
    hist,truth=p.simulate(a,cmd,u,4)
    np.testing.assert_array_equal(truth[:,0],d['truth'])
    err=np.max(abs(y-truth),axis=(0,1,2,3))
    h1,y1=p.simulate(T(a),T(cmd),T(u),4)
    err2=np.sqrt(((y1.cpu().numpy()-y)**2).mean((0,1,2,3)))
    assert err[3]<.0001 and err2[3]<.00005
    # Paired clocks: same total shift, different absolute physical chronology.
    pair=np.repeat(a,2,1)
    pair[:,0,6:8]=[8,0];pair[:,1,6:8]=[3,5]
    hp,yp=p.simulate(pair,cmd,u,4)
    np.testing.assert_array_equal(hp[:,0,:,:3],hp[:,1,:,:3])
    np.testing.assert_array_equal(yp[:,0,:,:,:3],yp[:,1,:,:,:3])
    delta=(yp[:,:,1:,:,3]-yp[:,:,:1,:,3])
    half=500*np.sqrt(((delta[:,0]-delta[:,1])**2).mean((1,2)))
    assert half.mean()>.01
    alt=u.copy();alt[:,1,6:]*=-.7
    hh,yy=p.simulate(a,cmd,alt,4)
    np.testing.assert_array_equal(hist,hh);np.testing.assert_array_equal(yy[:,:,1,:6],truth[:,:,1,:6])
    np.testing.assert_array_equal(yy[:,:,[0,2,3]],truth[:,:,[0,2,3]])
    assert abs(yy-truth).max()>1.e-5
    # Cross-check refinement against its persisted results using only public observations.
    first=b.read('pilot');bank=r.read('pilot')
    v=b.visible(d)
    z=r.identify(v,first['estimate'])
    q=r.propagate(v,alt,z)
    for key in ('past','estimate','cost'):
        np.testing.assert_allclose(q[key].cpu().numpy(),bank[key],atol=1.e-6)
    np.testing.assert_allclose(q['roll'].cpu().numpy()[:,:,1,:6],bank['roll'][:,:,1,:6],atol=1.e-6)
    assert set(v)=={'commands','rx','valid'}
    try:r.identify({**v,'truth':truth},first['estimate'])
    except AssertionError:pass
    else:raise ValueError('hidden accepted')
    # Independent mesh law reconstruction on the 20 ms sample grid.
    gap=a[:,0,2,None,None]
    # At rx=0, the drive velocity belongs to the actual end of the interval.
    x=yp[:,0,:,:,6];qvel=yp[:,0,:,:,8]
    pen=x-np.clip(x,-gap,gap)
    tau=a[:,0,1,None,None]*pen+a[:,0,3,None,None]*np.minimum(abs(pen)/.0006,1.)*(yp[:,0,:,:,1]-qvel)
    np.testing.assert_allclose(tau,yp[:,0,:,:,4],atol=1.e-10)
    assert (abs(pen)<1.e-12).any() and (abs(pen)>.001).any()
    result=dict(n=len(u),scope='offline pilot only',hardware=False,sealed=False,
     stamps=[*r.src(),p.co.sha(__file__)],teacher_max=err.tolist(),gpu_rms=err2.tolist(),
     identical_clock_history=True,identical_clock_packets=True,half_gap_mean_mrad=float(half.mean()),
     half_gap_p95_mrad=float(np.quantile(half,.95)),mesh_max=float(abs(tau-yp[:,0,:,:,4]).max()),
     contact_fraction=float(np.mean(pen!=0)),prefix_6=True)
    p.co.write(p.H/'reports'/'preflight.json',result)
    print(result)
if __name__=='__main__':check()
