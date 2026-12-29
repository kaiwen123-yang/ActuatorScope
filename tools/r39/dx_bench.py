"""Common error definitions. Independent unit = simulated parent.
Only this layer opens held-out development responses. No inference imports the labels.
"""
from mx_dxdata import BLOCK,SPLIT,groups
from dx_classic import *

VARS=("angle_mrad","current_A","velocity_rad_s","shaft_Nm","load_N","loadZ_N","peak_A","peak_Nm","rms_A","rms_Nm","tip_mm")
BANDS=((0,6),(6,12),(12,18),(18,24),(24,27),(26,27),(27,33),(33,39),(39,45),(45,51),(51,54))
UNITS=np.array([1000.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1000.])
QUESTIONS=("P1","P1_action","P2","P2_action","P2_joint")
PARENT_MODES=(0,0,1,2,3,4,3)
BENCH=ALL+("mx_dxdata.py","dx_classic.py","dx_bench.py",DIR/"dxdata/summary/done.json")
FAM=len(TRAINING)
SHIFT=SPLIT["check"][1]

def part(first,count,kind="packets",fields=None):
    p=verify(DIR/"dxdata"/f"check{first//BLOCK*BLOCK}",False)
    assert first%BLOCK+count<=BLOCK
    lo=(first%BLOCK)*FAM
    with np.load(p/(kind+".npz"))as a:
        return {k:a[k][lo:lo+count*FAM]for k in (fields if fields else a.files)}

def metrics(err):
    # Per-parent RMS across repetitions, ticks and components. Tip and force per Cartesian component.
    sq=np.square(err,dtype=np.float64)
    v=np.stack([sq[...,a:b].mean(-1)for a,b in BANDS],-1)
    # axis 2 = actions, 3 = future. Exclude committed interval.
    return np.stack([np.sqrt(v[:,:,:,1:w+1].mean((2,3)))*UNITS for w in WINS],axis=2)

def score(pred,target):
    assert pred.shape==target.shape and pred.shape[1:]==(8,T,54)
    assert np.isfinite(pred).all()
    a=(pred-target).reshape(-1,FAM,8,T,54)
    v=a[:,:,2:]
    inc=v[:,:,1:]-v[:,:,:1]
    mech=inc-inc[:,PARENT_MODES]
    return np.stack([metrics(x) for x in (a[:,:,:2],a[:,:,1:2]-a[:,:,:1],v,inc,mech)],axis=2)

class Continuation(Device):
    """Continuous delay approximation: interpolate adjacent credited 1-ms commands."""
    def __init__(self,q,z,mode,sub=2):
        m,d,p,delay=decode(z,int(mode))
        if mode:delay=BASE+2.+2.*z[25:31]
        base=np.floor(delay).astype(int)
        self.rem=delay-base
        super().__init__(q,d,m,(p,base),sub=sub)
        self.prev=q.copy()
    def step(self,u,e):
        if u.ndim==1:
            shaped=np.tile(u,(len(e),1))
            shaped[0]+=self.rem*(self.prev-u)
            self.prev=u.copy()
        else:
            shaped=u+(np.vstack((self.prev,u[:-1]))-u)*self.rem
            self.prev=u[-1].copy()
        return super().step(shaped,e)
    def state(self):return super().state(),self.prev.copy()
    def restore(self,z):
        super().restore(z[0]);self.prev=z[1].copy()

def operational(d,z,j):
    # Fixed estimated program for every fork, fresh nonlinear integration and own virtual feedback.
    q,u,_=inputs(d)
    obj=Continuation(q,z,j)
    obj.step(u,env_for(0,len(u)))
    s=obj.state()
    e=env_for(0,T*50+1)
    ys=[];us=[]
    for a,w in zip(d["changes"],d["gain"]):
        v,cmd,_=issue(d,obj,s,e,None,a,w)
        ys.append(labels(v));us.append(cmd)
    return np.stack(ys),np.stack(us)

def switch_floor(y):
    # Equal-mass twin futures. The best shared point forecast is the arithmetic mean.
    r=y.reshape(-1,FAM,8,T,54)
    v=.5*(r[:,3]-r[:,6])
    u=np.broadcast_to(v[:,None],r.shape)
    return score(u.reshape(y.shape),np.zeros_like(y))[:,3]

def pooled(A):
    # [parent, family, question, window, component].
    assert A.shape==(SHIFT,FAM,len(QUESTIONS),3,len(VARS))
    yield from zip(TRAINING,A.transpose(1,0,2,3,4))
    yield "catalog",A[:,:4].mean(1)
    yield "novel",A[:,4:].mean(1)
    yield "unswitched",A[:,4:6].mean(1)

def table(M):
    rows=[]
    for name,A in M.items():
        for family,a in pooled(A):
            for i,q in enumerate(QUESTIONS):
                if q=="P2_joint"and family=="nominal":continue
                # No mechanism contrast for nominal. Omit this aggregate.
                if q=="P2_joint"and family=="catalog":continue
                for j,w in enumerate(WINS):
                    means=np.mean(a[:,i,j],0)
                    rows.append(dict(estimator=name,family=family,metric=q,ms=w*50,parents=len(a),
                                     **dict(zip(VARS,np.round(means,9)))))
    return rows
