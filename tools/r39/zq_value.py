"""Full-window mechanistic cost features with a single causal, candidate-independent anchor."""
import numpy as np
from dx_contactctl import joint_contact,DRY
from mx_zpgrade import data,GF,SF,sources
from mx_flow import DIR
from kv_learn import stats,standard
FIELDS=("history","info","move","angles","trace","corrected","base","zero","delta","past")
COST=np.r_[0:6,16:40]
PERF=("force","task","joint","over5","large")
ZQ_FILES=GF+SF+("mx_zpgrade.py","zq_value.py","dx_contactctl.py")
def feature_batch(d):
    q=d["move"].shape[-3]
    flat=lambda k,n:d[k].reshape(-1,*d[k].shape[-n:])
    hist=flat("history",2);aux=flat("info",1)
    m=flat("move",3);a=flat("angles",3)
    raw=flat("trace",3);corr=flat("corrected",3)
    b=flat("base",2)[...,:30];u=flat("zero",3)[...,:30];c=flat("delta",3)[...,:30]
    past=flat("past",1);n=len(hist)
    assert q==m.shape[1] and hist.shape==(n,25,197)and not m[:,0].any()
    # Past RMS computed from arrived motor packets, estimated force, torque and tip.
    # No realized suffix and no actuator truth.
    ports=hist[:,:,:72].reshape(n,25,6,12);obs=hist[:,:,72:]
    tr=np.concatenate([(obs[:,:,5:6]-obs[:,:,6:7]),np.linalg.norm(obs[:,:,1:3],axis=-1,keepdims=True),
                        ports[:,:,:,3],ports[:,:,:,9]],-1)
    tot=(tr**2).sum(1);sl=(tr[:,20:]**2).sum(1)
    pre=np.column_stack([tot[:,0],sl[:,0],tot[:,1],sl[:,1],np.zeros((n,2)),tot[:,2:],np.zeros((n,12))])
    L=np.r_[39.,21.,39.,21.,0.,0.,np.full(12,39.),np.zeros(12)]
    K=np.r_[64.,26.,64.,26.,1.,1.,np.full(12,64.),np.ones(12)]
    def combine(x):
        y=np.sqrt((L*x*x+pre[:,None,None])/K)
        y[...,4]=np.maximum(x[...,4],past[:,None,None,0])
        y[...,5]=x[...,5]
        y[...,18:]=np.maximum(x[...,18:],past[:,None,None,1:])
        return y
    base=combine(b[:,None]);change=combine(b[:,None]+u)-base
    assert np.max(abs(change[:,0]))<1.e-7
    scale=np.maximum(abs(m).max((2,3)),1.e-7)*1.e3
    # World-specific full-window deltas plus raw/suffix physics and the past-corrected margin.
    channel=np.concatenate([change,u,c],axis=2).transpose(0,1,3,2)
    # Time detail for motor and force changes. Only the first entry is an anchor.
    traj=np.concatenate((m,a,raw-raw[:,:1],corr-corr[:,:1]),-1)
    # Margin of the most competitive interval against the largest, for peak switching.
    peak=np.stack([raw[:,0,:,30:43],corr[:,0,:,30:43]],1)
    order=np.sort(peak,axis=2)
    margins=np.stack([order[:,:,-1]-order[:,:,-2],order[:,:,-1]-past[:,None,:]],2)
    kmax=peak.argmax(2).astype(float)/38.
    extra=np.concatenate([aux,past,margins.reshape(n,-1),kmax.reshape(n,-1),base[:,0].reshape(n,-1)],-1)
    anchor=.5*(base[:,0,0]+base[:,0,3])
    ref=.5*(change[:,:,0]+change[:,:,3])
    orbit=np.concatenate([raw[:,0],corr[:,0]-raw[:,0]],-1)
    return dict(h=hist,context=extra,channels=channel,traj=traj,anchor=anchor,ref=ref,orbit=orbit,scale=scale,
            central=change[:,:,0],tangent=change[:,:,3],triple=change[:,:,:3].mean(2))
def targets(y):
    n=y.shape[-2];v=y.reshape(-1,y.shape[-3],n,40)
    assert v.shape[1]==2
    b=v[:,:,:1]
    flags=joint_contact(v,b);delta=v[...,COST]-b[...,COST]
    rise=delta>DRY
    cls=np.stack([flags["force"],flags["task"],flags["joint"],flags["over5"],
            flags["joint"]&(-delta[...,1]>.01)],axis=-1)
    return dict(common=b[:,:,0,COST].mean(1),change=delta.mean(1),rise=rise.mean(1),
                label=cls.mean(1),both=cls.all(1).astype(float),any=cls.any(1).astype(float))
def rms(z):return np.sqrt((z.reshape(-1,z.shape[-1])**2).mean(0)).clip(1.e-7).astype("f")
def spec(f,y):
    out={}
    for k in ("h","context","orbit"):
        out[k+"0"],out[k+"1"]=stats(f[k])
    out["dt"]=rms(f["traj"])
    a=f["channels"];out["du"]=rms(a.reshape(*a.shape[:2],-1)).reshape(a.shape[2:])
    out["yc"]=rms(y["common"]-f["anchor"]);out["yd"]=rms(y["change"])
    return out
def inputs(f,s):
    std=lambda k:standard(f[k],s[k+"0"],s[k+"1"])
    rel=lambda x,z:(x/z).clip(-12.,12.).astype("f")
    size=np.clip(f["scale"],.02,4.)[...,None].astype("f")
    return (std("h"),std("context"),std("orbit"),rel(f["channels"],s["du"]),
           rel(f["traj"],s["dt"]),rel(f["ref"],s["yd"]),size,(f["scale"]>.0001001).astype("f")[...,None])
def labels(f,y,s):
    return ((y["common"]-f["anchor"])/s["yc"],y["change"]/s["yd"],y["rise"],y["label"])
def read(k,first=None):
    return feature_batch(data(k,fields=FIELDS,first=first)),targets(data(k,True,["y"],first=first)["y"])
