"""Online decomposition of packet innovations under contact and a hidden drive change.
All columns are measured locally on the identified model. No fresh command, event index or true device parameter.
"""
from dx_servo import *

SPLIT_FILES=SFILES+("dx_split.py",)
PARAM_SCALE=np.r_[.22,np.full(6,.050)]
REG=np.sqrt(np.array([9.6,14.4]))
PERTURB=.1
MASKED=(*range(42,48),*range(51,54),60,61,64,66)
# Six measurements for each sensor, 2 independent contact-prior terms, 7 drive directions.
def eliminate(A,G,r):
    M=np.linalg.inv(A.T@A)
    C=M@A.T@G;f=M@A.T@r
    J=G-A@C;d=r-A@f
    information=J.T@J
    rhs=J.T@d
    stat=np.linalg.solve(information+np.eye(7),rhs)
    return f,C,information,rhs,stat

def split_terms(y,observed,js,base,b0,b1,gain,weight):
    # residual r = H * force increments + G * mechanism increments + error
    # reported current times (1+eta) is a nominal torque-equivalent current
    H=np.stack((b0-base,b1-base),1)/weight[:,None]
    A=np.vstack((H,np.diag(REG)))
    G=np.zeros((14,7))
    G[:12,0]=(gain-base)/PERTURB/weight
    G[6:12,1:]=-np.diag(y[6:]/weight[6:])
    linear=-js*plant.KT*y[6:]/(js@js+1.e-8)
    if 0.<observed[3]<9.:
        G[13,1:]=-REG[1]*linear
    G*=PARAM_SCALE[None,:]
    r=np.r_[(y-base)/weight,0.,REG[1]*(np.clip(observed[3],0.,9.)-observed[2])]
    f,C,I,b,theta=eliminate(A,G,r)
    # Check against the original unmodified observer before using the decomposition.
    knots=f+observed[2]
    exact=np.clip(knots,0.,9.)
    if np.max(abs(exact-observed[2]-observed[6:8]))>1.e-8:raise RuntimeError("nominal endpoints")
    physical=np.clip(knots-C@theta.clip(-3.,3.),0.,9.)
    diag=np.diag(I)
    denom=np.sqrt(1.+diag)
    score=b/denom
    coupling=I[0,1:]/(denom[0]*denom[1:])
    info=np.r_[np.log1p(diag)/4.,score,theta,coupling,C.ravel()/.30]
    aux=np.r_[knots,C.ravel(),linear*PARAM_SCALE[1:],physical,theta]
    return info.clip(-10.,10.),aux

class Replay:
    """Capture observer-only simulations without changing the frozen physics implementation."""
    def __init__(self,obj):
        self.device=obj
        self.frames=[]
    def __getattr__(self,name):return getattr(self.device,name)
    def step(self,u,e):
        a=self.device
        v=a.step(u,e)
        self.frames.append(a.x[OBS].copy())
        return v

N_AUX=31
N_SPLIT=41
class SplitObserver(Observer):
    def __init__(self,tr,z,j):
        super().__init__(tr,z,j)
        self.filter.obs=Replay(self.filter.obs)
    def read(self,k,y,last,integral):
        model=self.filter.obs
        model.frames.clear()
        state=model.state()
        v=super().read(k,y,last,integral)
        q=v["mechanics"]
        if k:
            if len(model.frames)!=4:raise RuntimeError("observer branch count")
            b,t0,t1,_=model.frames
            after=model.state()
            try:
                model.restore(state)
                e=self.filter.e.copy()
                e[:,1]=-q[2];e[:,14]=1.+PERTURB
                model.step(last,e)
                gain=model.frames[-1]
            finally:model.restore(after)
            # Use measured Jacobian, not its clipped neural embedding.
            js=self.filter.geo.terms(y[:6])[3][2]
            extra,aux=split_terms(y,q,js,b,t0,t1,gain,self.filter.weights)
        else:extra,aux=np.zeros(N_SPLIT),np.zeros(N_AUX)
        assert extra.shape==(N_SPLIT,)and aux.shape==(N_AUX,)
        v["split"]=extra;v["aux"]=aux
        return v

def normal_check():
    rng=np.random.default_rng(4018490)
    errs=[]
    for i in range(512):
        A=rng.normal(size=(14,2));G=rng.normal(size=(14,7));r=rng.normal(size=14)
        if i%3==0:G[:,0]=A[:,0]
        if i%5==0:G[:,-1]*=0.
        f,C,I,b,t=eliminate(A,G,r)
        ref=np.linalg.lstsq(np.vstack((np.c_[A,G],np.c_[np.zeros((7,2)),np.eye(7)])),np.r_[r,np.zeros(7)],rcond=None)[0]
        errs.append(abs(ref-np.r_[f-C@t,t]).max())
        if i%3==0:assert I[0,0]<1.e-20
    assert max(errs)<1.e-10
    return float(max(errs))
