"""Independent time-domain checks for the offline P1 analytic plant."""
import numpy as np
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
import p1_data as p
from pathlib import Path

def numeric(row):
    j,g,r,phase=row
    def ode(t,y):
        x,v=y
        # Direct evaluation of both clipped elements. No use of the event solver.
        f=np.clip(-g+x,-1,1)+np.clip(g+x,-3,3)
        return v,(p.K*(r-x-f)-p.B*v)/j
    t=p.TIME-phase
    out=solve_ivp(ode,[0.,.2],[0.,0.],method='DOP853',rtol=2.e-11,atol=1.e-12,
                  t_eval=t,max_step=.002)
    p.check(out.success,'integrate')
    x,v=out.y
    ref=np.stack([x,14*v,(r-x)*p.ELL*10],-1)
    return np.abs(ref-p.trajectory(j,g,r,t)).max(0)
def checks():
    p.co.verify()
    jobs=[(j,g,r,p.PHASE[i%4])for j in p.JSET for i,g in enumerate([0.,.25,.5,.63775,.75,1.])
          for r in [1.5,4.,5.,5.6,5.7]]
    with ProcessPoolExecutor(12)as pool:
        err=np.max(list(pool.map(numeric,jobs,chunksize=2)),axis=0)
    p.check((err<[1e-6,2.e-4,1.e-6]).all(),'numeric discrepancy '+str(err))
    q=p.trajectory(.02,np.array([1.,0.])[:,None],np.array([1.5,5.])[None,:])
    np.testing.assert_allclose(q[:,:,-1,0],[[.491324,1.637748],[.491324,1.817584]],atol=1e-6)
    np.testing.assert_array_equal(q[0,0],q[1,0])
    np.testing.assert_array_equal(q[0,1,:3],q[1,1,:3])
    p.check(q[1,1,3,0]>q[0,1,3,0],'delayed fork')
    pre=p.paths(p.PRE)
    z=p.stops(np.pad(pre,((0,0),(0,1000)),mode='edge'))
    np.testing.assert_allclose(z,np.stack([-p.PRE,p.PRE],1))
    long=np.pad(pre,((0,0),(0,15)),mode='edge')
    np.testing.assert_array_equal(p.stops(long[:,-12:]),0.)
    # Censored calibration and switching boundary.
    b=q[0,1,-1,0]-1
    possible=np.array([.3,.5])[None,:]**np.array([.3,.5,2.])[:,None]
    np.testing.assert_array_equal((possible<b).sum(1),[0,1,2])
    # Invisible high-frequency counterexample, analytical integration checks.
    from scipy.integrate import quad
    def f(s):return np.sin(2*np.pi*s)-2*np.sin(4*np.pi*s)
    for func in [f,lambda s:(1-s)*f(s)]:
        p.check(abs(quad(func,0,1)[0])<1.e-12,'alias moments')
    np.testing.assert_allclose(quad(lambda s:f(s)**2,0,1)[0],2.5)
    # Signed mechanism readout. The limited design loses the contrast direction.
    Z=np.array([[.5,.5],[1.,2.]])
    d=np.array([[.5,2.5],[1.,1.5]])
    m=Z.T@Z
    lam,v=np.linalg.eigh(m)
    root=(v/np.sqrt(lam))@v.T
    att=(d@root)@(Z@root).T
    np.testing.assert_allclose(att,[[-3.,2.],[1.,.5]],atol=1.e-10)
    np.testing.assert_allclose(att@np.array([1.,3.]),[3.,2.5])
    p.check(np.linalg.matrix_rank(Z[:1])==1,'rank')
    results=dict(version='AS-R36P1A',scope='offline synthetic only',hardware=False,sealed=False,
        sources=p.sources()+[p.hashfile(__file__)],ode_cases=len(jobs),maximum_abs_deg_erpm_A=err.tolist(),
        terminal_deg=q[:,:,-1,0].tolist(),switch_gamma=b,identical_first_three=True,hold_frames=1000,
        calibration_counts=(possible<b).sum(1).tolist(),signed_weights=att.tolist())
    p.safe_json(p.HOME/'reports'/'checks.json',results)
    print(results)
if __name__=='__main__':checks()
