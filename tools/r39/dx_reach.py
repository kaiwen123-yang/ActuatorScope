"""Can a time-varying orientation-free reach decrease loads at the same task point?
The direction uses only initial calibration, the requested reference and known geometry.
"""
import itertools
from dx_servo import *
REACHFILES=SFILES+("dx_reach.py",DIR/"dxgeocert/summary/done.json",DIR/"dxservotune/summary/done.json")
WEIGHTS_R=(1.2,.46,.6,0.)
RADIUS=(.012,.040,.090)
SLOTS_R=(11,15,20,27,34,42,49,54)
def plan_weight(k,style):
    ms=50.*np.asarray(k)
    if style=="late":return ramp(ms,550,900)-ramp(ms,2170,875)
    return ramp(ms,100,850)-ramp(ms,2320,760)

def near_hull(rows):
    # Minimum-norm point of a finite convex hull, including lower-dimensional faces.
    m,n=rows.shape
    best=rows[0].copy()
    bound=best@best
    for count in range(1,min(m,n+1)+1):
        for subset in itertools.combinations(range(m),count):
            X=rows[list(subset)]
            K=np.block([[X@X.T,np.ones((count,1))],
                        [np.ones((1,count)),np.zeros((1,1))]])
            rhs=np.r_[np.zeros(count),1.]
            a=np.linalg.lstsq(K,rhs,rcond=1.e-12)[0][:count]
            if a.min()<-1.e-8 or abs(a.sum()-1.)>1.e-7:continue
            w=np.maximum(a,0.);w/=w.sum()
            c=w@X
            if c@c<bound:best=c;bound=c@c
    mag=np.sqrt(bound)
    if mag<1.e-8:return 0.,np.zeros(n)
    u=best/mag
    if np.min(rows@u)<mag-1.e-6:raise ArithmeticError((mag,rows@u))
    return mag,u

class PosturePath:
    def __init__(self,tr,z):
        self.h=tr["geo"];self.ref=tr["ref"]
        self.q=self.ref["qr"]
        self.r=self.ref["request"][::50]
        self.mass=.39+.21*z[0]
        p=plant.robot(.3)
        self.pair=(p,mj.MjData(p))
        self.states=[self.terms(k,q)for k,q in enumerate(self.q)]
        self.xy=np.stack([v[2]for v in self.states])
        self.tau=np.stack([v[0]for v in self.states])
        self.shapes={}
    def terms(self,k,q):
        _,g,_,J,p=self.h.terms(q)
        loaded=plant.terms(*self.pair,q,np.zeros(6))[1]
        tau=g+(loaded-g)*self.mass/.3-J[2]*self.r[k,3]
        return tau,J,p
    def feasible_map(self,hold):
        # Exact first-order null space, optionally restrict first joint motion.
        co=(1 if hold else 0)
        J=self.states[30][1][:,co:]
        B=np.linalg.svd(J,full_matrices=True)[2][3:].T
        if hold:B=np.vstack([np.zeros((1,B.shape[1])),B])
        frames=[]
        for _,J,_ in self.states:
            d=J[:,co:]
            c=B[co:]-np.linalg.pinv(d,rcond=1.e-9)@(d@B[co:])
            y=np.vstack([np.zeros((1,B.shape[1])),c])if hold else c
            if np.max(abs(J@y))>1.e-8:raise ArithmeticError("null")
            frames.append(y)
        return np.stack(frames)
    def derivatives(self,hold):
        maps=self.feasible_map(hold)
        shape=plan_weight(np.arange(LC),"early")
        d=1.e-5
        rows=[]
        for k in SLOTS_R:
            q=self.q[k];N=maps[k]*shape[k]
            slope=np.stack([(self.terms(k,q+d*z)[0]-self.terms(k,q-d*z)[0])/(2*d)for z in N.T],1)
            rows.append(slope)
        t=self.tau[list(SLOTS_R)]
        # RMS of the nominal load, normalized by a positive reference to avoid singular yaw.
        sensitivity=(t[:,:,None]*np.stack(rows)).mean(0)
        scale=np.maximum(np.mean(t*t,axis=0),.02**2)
        return maps,-sensitivity[1:]/scale[1:,None]
    def direction(self,hold,reverse=False):
        if hold not in self.shapes:
            maps,rows=self.derivatives(hold)
            norm=np.linalg.norm(rows,axis=1)
            active=norm>1.e-9
            a=rows[active]/norm[active,None]
            rho,u=near_hull(a)
            if rho==0.:
                # Descriptive average branch for impossible common strict descent.
                u=a.mean(0)
                u/=max(1.e-9,np.linalg.norm(u))
            vec=maps@u
            assert np.max(np.linalg.norm(vec,axis=1))<=1.+1.e-7
            self.shapes[hold]=vec,rho,len(a),float((a@u).min())
        v,r,n,e=self.shapes[hold]
        return (-v if reverse else v),r,n,e
    def path(self,hold,radius,style="early",opposite=False):
        direction,rho,active,worst=self.direction(hold,opposite)
        shape=plan_weight(np.arange(LC),style)
        out=self.q.copy()
        co=int(hold)
        for k in np.flatnonzero(shape>0.):
            q=self.q[k]+radius*shape[k]*direction[k]
            for _ in range(9):
                _,_,_,J,p=self.h.terms(q)
                gap=self.xy[k]-p
                if np.linalg.norm(gap)<1.e-10:break
                q[co:]+=np.linalg.pinv(J[:,co:],rcond=1.e-9)@gap
            out[k]=q
        if hold:np.testing.assert_array_equal(out[:,0],self.q[:,0])
        changed=[self.terms(k,q)for k,q in enumerate(out)]
        q_delta=out-self.q
        position=np.stack([r[2]for r in changed])
        err=np.linalg.norm(position-self.xy,axis=1).max()
        bounds=self.h.model.jnt_range
        allowed=bool(err<=5.e-7 and abs(q_delta).max()<=.115 and
                  (out>bounds[:,0]).all()and(out<bounds[:,1]).all()and abs(out-self.ref["q"]).max()<=.12)
        tau=np.stack([r[0]for r in changed])
        delta=np.sqrt(np.mean(tau*tau,axis=0))-np.sqrt(np.mean(self.tau*self.tau,axis=0))
        result=dict(self.ref)
        if allowed:
            result.update(qr=out,base=self.ref["base"]+q_delta+COMPLIANCE*(tau-self.tau),
                          axis=np.stack([COMPLIANCE*r[1][2]for r in changed]))
        meta=np.r_[rho,active,worst,err,allowed,abs(q_delta).max(),delta]
        return result,meta
