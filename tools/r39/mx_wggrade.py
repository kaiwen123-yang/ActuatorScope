"""Estimate at the earlier instant. Calibration data set the residual multipliers, never training targets."""
from mx_wgstate import GROUP,KINDS,SEEDS,stages,SF,load,key,predict,read,target,DIR,Task,result,dep,export,Path,np,sys,os,json
COMP=SF+("mx_wggrade.py",DIR/"wgstate/summary/done.json",
      *tuple(DIR/"wgstate"/key(k,j)/"done.json"for j in SEEDS for k in KINDS))
METRICS={"gain":(slice(0,6),1.),"height_mm":(slice(6,7),1.),"log_stiff":(slice(7,8),1.),
         "damping":(slice(8,9),6.),"rotor_mrad":(slice(11,17),1000.),"rotor_speed":(slice(17,23),1.),
         "joint_mrad":(slice(23,29),1000.),"joint_speed":(slice(29,35),1.),"current_A":(slice(35,41),1.),
         "pressure_N":(slice(53,54),1.)}
def prior(d):
    shape=d["per"].shape[:2];t=np.zeros((*shape,54));m=d["mat"]
    t[...,6]=(m[...,0]-d["nominal"])*1000.
    t[...,7]=np.log(m[...,1]/900.);t[...,8]=(m[...,2]-10.)/6.;t[...,9]=m[...,3]
    return t
def generate(k,out):
    d=read(k);p={"prior":prior(d)};sig={}
    for name in KINDS:
        p[name],sig[name]=predict(d,load(name))
    assert all(np.isfinite(v).all()for v in (*p.values(),*sig.values()))
    np.savez(out/"posterior.npz",**p,**{"s_"+a:b for a,b in sig.items()})
    result(dict(split=k,n=len(d["per"])))
def grade(out):
    stats=[];interval=[];coverage=[]
    rng=np.random.default_rng(63009);scales={}
    for split in ("cal","dev"):
        y=target(read(split),read(split,True));v=dict(np.load(dep(split)/"posterior.npz"))
        n=len(y);groups={"all":np.arange(n)}
        if split=="dev":
            groups.update(known=np.flatnonzero(np.arange(n)%4<2),novel=np.flatnonzero(np.arange(n)%4>=2))
        for group,ix in groups.items():
            q=len(ix)
            w=rng.multinomial(q,np.full(q,1./q),size=16000)/q
            for label,(s,b)in METRICS.items():
                err={a:(v[a][ix,:,s]-y[ix,:,s])*b for a in ("prior",*KINDS)}
                vals={a:np.sqrt((t*t).mean((1,2)))for a,t in err.items()}
                for a,m in vals.items():
                    z=dict(part=split,group=group,metric=label,method=a,n=q)
                    stats.append(dict(**z,mean=m.mean(),median=np.median(m),peak=m.max()))
                    if a!="joint":
                        gap=vals["joint"]-m;lo,hi=np.quantile(w@gap,[.025,.975])
                        interval.append(dict(**z,joint_minus_ref=gap.mean(),low=lo,high=hi,
                            better=int((gap<0).sum()),worse=int((gap>0).sum())))
                # Per-parent all coordinates of the metric must be covered, independently by metric.
                ratio=(abs(err["joint"])/np.maximum(v["s_joint"][ix,:,s]*b,1.e-10)).max((1,2))
                if split=="cal":scales[label]=np.sort(ratio)[min(q,int(np.ceil(.9*(q+1))))-1]
                coverage.append(dict(part=split,group=group,metric=label,n=q,
                            multiplier=scales[label],covered=int((ratio<=scales[label]).sum())))
    export(out/"error.csv",stats);export(out/"paired.csv",interval);export(out/"coverage.csv",coverage)
    result(dict(cal=GROUP["cal"][1],diagnostic=GROUP["dev"][1],metrics=len(METRICS)))
def plan():
    jobs={t:Task("mx_wggrade.py",(t,),files=COMP+stages(t))for t in ("cal","dev")}
    jobs["summary"]=Task("mx_wggrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    else:generate(k,out)
