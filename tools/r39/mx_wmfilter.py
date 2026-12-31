"""Calibrate the contribution of each physically homogeneous correction on held calibration devices.
No controller or evaluation loss is used to fit these blockwise coefficients."""
from mx_wggrade import COMP,GROUP,prior,read,target,stages,Task,DIR,dep,result,export,np,Path,os,sys,json
from mx_flow import verify
PART=(("drive",0,6),("height",6,7),("log_k",7,8),("damping",8,9),("curvature",9,10),("spatial",10,11),
      ("rotor_q",11,17),("rotor_v",17,23),("joint_q",23,29),("joint_v",29,35),
      ("current",35,41),("reference",41,47),("memory",47,53),("pressure",53,54))
MF=COMP+("mx_wggrade.py","mx_wmfilter.py")
def signed(k):
    x=read(k);a=prior(x)
    t=target(x,read(k,True))
    b=np.load(verify(DIR/"wggrade"/k)/"posterior.npz")["joint"]
    assert a.shape==b.shape==t.shape
    return a,b,t
def fit(out):
    a,b,y=signed("cal")
    rows=[];coef=np.full(54,np.nan)
    for name,i,j in PART:
        d=(b-a)[...,i:j];t=(y-a)[...,i:j]
        den=(d*d).sum()
        num=(d*t).sum()
        z=float(np.clip(num/max(den,1.e-24),0.,1.));coef[i:j]=z
        rows.append(dict(block=name,begin=i,end=j,n=len(y),weight=z,prior_mse=(t*t).mean(),
              raw_mse=((t-d)**2).mean(),after_mse=((t-z*d)**2).mean()))
        assert rows[-1]["after_mse"]<=min(rows[-1]["raw_mse"],rows[-1]["prior_mse"])+1.e-14
    assert np.isfinite(coef).all();np.savez(out/"coefficients.npz",coef=coef)
    export(out/"weight.csv",rows);result(dict(n=len(a),groups=len(PART)))
def revise(d,mu,coef):
    # Surface estimate present at the early decision, based only on delivered readings.
    z=np.zeros(54);h,k,c,b=d["mat"]
    z[6:10]=[(h-d["nominal"])*1.e3,np.log(k/900.),(c-10.)/6.,b]
    return z+coef*(mu-z)
def grade(out):
    coef=np.load(dep("train")/"coefficients.npz")["coef"]
    a,b,y=signed("dev");q=a+(b-a)*coef
    rng=np.random.default_rng(63409)
    rows=[]
    for group,I in (("all",np.arange(len(y))),("novel",np.flatnonzero(np.arange(len(y))%4>=2))):
        w=rng.multinomial(len(I),np.full(len(I),1./len(I)),size=16000)/len(I)
        for name,i,j in PART:
            rms=lambda v:np.sqrt(((v[I,:,i:j]-y[I,:,i:j])**2).mean((1,2)))
            x,u,v=map(rms,(a,b,q));delta=v-x
            lo,hi=np.quantile(w@delta,[.025,.975])
            rows.append(dict(group=group,block=name,n=len(I),prior=x.mean(),raw=u.mean(),shrunk=v.mean(),
                   change=delta.mean(),low=lo,high=hi,won=(delta<0.).sum(),lost=(delta>0.).sum()))
    export(out/"held.csv",rows);result(dict(n=len(a),rows=len(rows)))
def plan():
    sources=lambda k:MF+stages(k)+(DIR/"wggrade"/k/"done.json",)
    return dict(train=Task("mx_wmfilter.py",("fit",),files=sources("cal")),
         summary=Task("mx_wmfilter.py",("grade",),("train",),files=sources("dev")))
if __name__=="__main__":dict(fit=fit,grade=grade)[sys.argv[1]](Path(os.environ["MX_OUT"]))
