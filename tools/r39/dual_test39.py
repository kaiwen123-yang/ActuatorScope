"""Independent checks of the binary decision calculation using direct likelihood integrals."""
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from pathlib import Path
import json
import sys
import dual_value39 as subject


def integral(u,r,d):
    # Integrate the joint-weighted best action directly. No posterior or hull required.
    # Normalized channel x|E ~ N(d/2,1), x|F ~ N(-d/2,1).
    e,f=u
    def joint(x):
        a=r*np.exp(-.5*(x-.5*d)**2)
        b=(1.-r)*np.exp(-.5*(x+.5*d)**2)
        return np.max(a*e+b*f)/np.sqrt(2.*np.pi)
    left,right=-12.-.5*d,12.+.5*d
    points=[-.5*d,0.,.5*d]
    if d>0. and 0.<r<1.:
        for i in range(len(e)):
            for j in range(i):
                a,b=r*(e[i]-e[j]),(1.-r)*(f[j]-f[i])
                if a*b>0.:
                    x=np.log(b/a)/d
                    if left<x<right:
                        points.append(x)
    # Coincident intersections of duplicate policies can differ by a few ulps.
    # Only merge integration hints. The integrand always takes the full maximum.
    knots=[]
    for x in sorted(points):
        if x-(knots[-1]if knots else left)>1.e-11 and right-x>1.e-11:
            knots.append(x)
    return quad(joint,left,right,points=knots,limit=600,
                     epsabs=2.e-12,epsrel=2.e-12)[0]


def run():
    rng=np.random.default_rng(390712)
    u=rng.normal(size=(4096,2,17))
    u[...,0]=0.
    u[...,1]=0.
    u[0]=0.
    u[1,:,:]=np.array([[2.],[1.]])
    u[2,:,2:4]=np.eye(2)
    u[2,:,4:]=0.
    u[3,:,2:4]=np.eye(2)
    u[3,:,4:]=.5
    u[4]=np.flip(u[3],-1)
    u[5,:,:]=np.stack([np.arange(17),-np.arange(17)])
    u[6:128]=np.round(u[6:128],1)
    u[128:136]=np.round(u[128:136],0)
    u[136:178,1]=u[136:178,0]
    u[178:181,0,4]=1.e-14
    r=rng.uniform(0.,1.,len(u))
    d=np.exp(rng.uniform(-4.,2.6,len(u)))
    r[:6]=.5
    d[:6]=[0.,4.,0.,.08,5.,.25]
    r[7:15]=[0.,1.,1.e-10,1.-1.e-10,1.e-6,.99,.005,.5]
    d[6:15]=[0.,.1,10.,14.,.01,0.,4.,.01,.5]
    a=subject.expected(u,r,d)
    def test(key,rows,expected,err=3.e-10):
        gap=abs(a[key][rows]-expected)
        assert gap.max()<=err,(key,gap.max(),gap.argmax())
        return float(gap.max())
    assert a["switches"][0]==a["switches"][1]==0
    assert np.all(a["switches"][2:6]==1)
    assert a["information"][2]==0.
    assert abs(a["derivative"][2]-.5/np.sqrt(2.*np.pi))<1.e-14
    assert (a["information"][136:178]==0.).all()
    assert (a["information"][[7,8]]==0.).all()
    assert (subject.expected(u,r,0.)["information"]==0.).all()
    assert (a["information"]>=0.).all()and(a["derivative"]>=0.).all()
    fully=subject.expected(u,r,80.)
    high=test("full",slice(None),fully["prior_value"])
    ids=np.r_[np.arange(0,40),np.arange(115,182),rng.permutation(np.arange(182,len(u)))[:149]]
    truth=np.array([integral(u[i],r[i],d[i])for i in ids])
    numerical=test("prior_value",ids,truth)
    for alt in (subject.expected(u[:,::-1],1.-r,d),subject.expected(u[...,::-1],r,d)):
        for k in ("prior_value","information","derivative"):
            test(k,slice(None),alt[k])
    m=d>1.e-4
    h=1.e-5
    forward=subject.expected(u[m],r[m],d[m]+h)["information"]
    backward=subject.expected(u[m],r[m],d[m]-h)["information"]
    der=test("derivative",m,(forward-backward)/(2.*h),2.e-7)
    score=rng.normal(size=len(u))*5.
    q=subject.update(r,score)
    np.testing.assert_array_equal(subject.update(r,0.),r)
    ratio=np.exp(score)
    np.testing.assert_allclose(q,r*ratio/(r*ratio+1.-r),rtol=1.e-10,atol=1.e-11)
    decisions=subject.choose(u,q)
    assert decisions[0]==decisions[1]==0
    direct=(u[:,0]*q[:,None]+u[:,1]*(1.-q[:,None])).max(-1)
    np.testing.assert_array_equal(direct,(u[:,0]*q[:,None]+u[:,1]*(1.-q[:,None]))[np.arange(len(u)),decisions])
    return dict(seed=390712,cases=len(u),direct_cases=len(ids),direct_error=numerical,
        derivative_cases=int(m.sum()),derivative_step=h,derivative_error=der,high_information_error=high,
        max_switches=int(a["switches"].max()),common_best=int((a["switches"]==0).sum()))


if __name__=="__main__":
    result=run()
    print(result)
    if len(sys.argv)==2:
        Path(sys.argv[1]).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
