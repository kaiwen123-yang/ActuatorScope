"""Contact measurement and forks: estimate the normal force using q, i and sent commands.
Nominal geometry includes the unloaded arm. Never query the real material in the feedback path.
"""
from dx_contact import *
SURFILES=CF+("dx_surface.py",)
MOMENTS=(15,24,34,43)
DOSE=.40
OPTIONS=np.array([0.,DOSE,-DOSE])
NORMAL_GAIN=.28
RAW_SCALE=np.r_[np.full(6,.7),np.full(6,.035),np.full(6,.5),np.full(6,.035),np.full(6,.008),np.full(6,.20),
                np.full(6,.008),np.full(6,.015),np.full(3,.010),np.full(3,.006),np.full(6,.30),
                np.array([2.,1.,.4,.4,.25,1.,1.])]
PHYS_SCALE=np.r_[np.repeat([2.,2.,2.,2.,2.,2.],1),np.full(2,.4),np.full(2,.25),
                 np.full(12,3.),np.full(12,1.5),np.full(6,.8),np.full(6,.25)]
NREAD=len(RAW_SCALE)
NFILT=len(PHYS_SCALE)

def static_force(geo,weighted,m,y,vel=None):
    _,g,_,J,p=geo.terms(y[:6],vel)
    wt,wdata=weighted
    h=(plant.terms(wt,wdata,y[:6],np.zeros(6)if vel is None else vel)[1]-g)/.3
    j=J[2]
    a=j@(g+m*h-plant.KT*y[6:])/(j@j+1.e-8)
    return a,p

def compose(ref,g,y,prev,last,old,acc,k,phys,p,m):
    # Includes known task goal and nominal surface. Geometry is legitimate for all variants.
    pos=y[:6];cur=y[6:];r=ref["request"][50*k]
    dxy=p-ref["center"]
    _,_,_,J,_=g.terms(pos)
    raw=np.r_[ref["start"],pos-ref["start"],cur-ref["amp0"],last-ref["start"],
              y-prev,last-old,ref["qr"][k]-pos,dxy,r[:3]-p,J[2],
              r[3],acc,ref["m0"],m,(k/LC)*.25,max(0.,float(k>0)),float(k<54)]
    x=phys.copy()
    # Center the shaft estimate in the same frame as the initial measured current.
    x[34:40]-=plant.KT*ref["amp0"]
    assert raw.shape==RAW_SCALE.shape and x.shape==PHYS_SCALE.shape
    return np.r_[(raw/RAW_SCALE).clip(-10.,10.),(x/PHYS_SCALE).clip(-10.,10.)]

def base_state(ref,phys,estimate):
    return np.r_[phys[0],phys[1],phys[40:46],phys[34:40],estimate]

class Observer:
    def __init__(self,tr,z,j,anchor=.40):
        self.filter=ForceState(tr["ref"],z,j,tr["geo"],tr["tape"],anchor)
        self.ref=tr["ref"];self.m=self.filter.m
        self.prev=None;self.old=self.ref["last"].copy()
    def read(self,k,y,last,integral):
        phys,p=self.filter.observe(y,last,k)
        if self.prev is None:self.prev=y.copy()
        nominal=max(0.,900.*(self.ref["nominal"]-p[2]))
        x=compose(self.ref,self.filter.geo,y,self.prev,last,self.old,integral,k,phys,p,self.m)
        self.prev=y.copy();self.old=last.copy()
        return dict(x=x,mechanics=phys,p=p,base=base_state(self.ref,phys,nominal))

def true_point(tr,previous_mean,k):
    o=tr["sim"]
    f=force_label(tr["geo"],o.x,tr["real"][50*k])
    tau=plant.K*(o.x[:6]-o.x[12:18])+o.args[0][12:18]*(o.x[6:12]-o.x[18:24])
    return np.r_[f,previous_mean,o.x[18:24],tau]

def release(tr,state,last,integral,k,m):
    # One fully committed 50 ms, then four editable intervals. Every branch closes its own
    # position and gravity-projection feedback. All virtual reconstructions receive only
    # the same prespecified rule, not the measured command history of the tested future.
    o=tr["sim"];g=tr["geo"];ref=tr["ref"]
    wt=plant.robot(.3);weighted=(wt,mj.MjData(wt))
    first=np.copy(last)
    labels=[]
    for a in OPTIONS:
        o.restore(state)
        prev=first.copy()
        u=first.copy()
        z=integral
        trace=[]
        o.step(u,tr["real"][k*50:(k+1)*50])
        for h in range(1,5):
            ix=k+h
            y=o.x[OBS]+tr["noise"][ix]
            f,p=static_force(g,weighted,m,y)
            u,z,_=policy(ref,ix,y[:6],p,prev,f,z,NORMAL_GAIN,a)
            prev=u
            v=o.step(u,tr["real"][ix*50:(ix+1)*50])
            trace.append(v)
        v=np.concatenate(trace)
        label=force_label(g,o.x,tr["real"][(k+5)*50])
        labels.append(np.r_[label,v[:,50].mean(),v[:,57].max(),v[:,59:65].max(0),v[:,65:71].max(0)])
    o.restore(state)
    return np.stack(labels)

def contact_record(tr,z,j,teacher=True):
    est=Observer(tr,z,j)
    o=tr["sim"];o.restore(tr["initial"])
    ref=tr["ref"];last=ref["last"]
    integral=0.;prior=0.;x=[];phys=[];a=[];labels=[];post=[];quality=[];commands=[]
    gt=plant.robot(.3);wd=(gt,mj.MjData(gt))
    for k in range(LC):
        y=o.x[OBS]+tr["noise"][k]
        v=est.read(k,y,last,integral)
        x.append(v["x"]);phys.append(v["base"]);a.append(v["mechanics"][:6])
        labels.append(true_point(tr,prior,k))
        # Unsmoothed independent gravity projection, for the causal calibration policy.
        f,p=static_force(tr["geo"],wd,est.m,y)
        last,integral,flag=policy(ref,k,y[:6],p,last,f,integral,NORMAL_GAIN)
        if teacher and k in MOMENTS:
            post.append(release(tr,o.state(),last,integral,k,est.m))
        commands.append(last)
        step=o.step(last,tr["real"][50*k:50*k+50])
        assert abs(step[0,50]-labels[-1][0])<1.e-8
        np.testing.assert_allclose(step[0,32:38],labels[-1][8:14],rtol=1.e-10,atol=1.e-10)
        prior=step[:,50].mean()
        quality.append([flag,step[:,71].max(),step[:,57].max()])
    commands=np.stack(commands)
    assert abs(np.diff(commands,axis=0)).max()<=.02500001
    assert abs(commands-ref["q"]).max()<=.12000001
    return dict(x=np.stack(x),prior=np.stack(phys),baseline=np.stack(a)),dict(y=np.stack(labels),
            post=np.array(post),quality=np.array(quality))

def motion_info(seed,i,split):
    h=common(seed,i,0)
    strength=float(np.random.default_rng([seed,i,80]).uniform(1.4,2.6))
    if split=="check":strength=2.
    # Memory and rate for training; two previously untrained controller mechanisms in transfer.
    f=C_DRIVER[i%2] if split!="check"else C_DRIVER[i%4]
    return h,strength,f

def make_example(seed,i,split):
    h,strength,f=motion_info(seed,i,split)
    pair=C_MATERIALS if split=="check"else C_MATERIALS[:2]
    rows=[];targets0=[];z=j=None
    for material in pair:
        tr=trial(seed,i,f,material,shared=h,strength=strength)
        if z is None:z,j=calibrate(tr)
        s,t=contact_record(tr,z,j)
        rows.append(s);targets0.append(t)
    for u in rows[1:]:
        for key in rows[0]:np.testing.assert_array_equal(u[key][0],rows[0][key][0])
    return pack(rows),pack(targets0),dict(z=z,mode=np.asarray(j))
