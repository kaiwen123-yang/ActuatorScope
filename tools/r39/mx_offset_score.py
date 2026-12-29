"""Pressure/source intervention audit. Compute every within-parent contrast before averaging."""
from mx_offset import *
from scipy.stats import t
def assess(out):
    y=np.concatenate([np.load(dep("run"+str(i))/"results.npz")["values"] for i in range(0,N_ID,PART)])
    assert y.shape==(N_ID,3,2,4,5,2,2,len(FIELDS))
    coarse=[];terms=[];pairs=[]
    for c,ctrl in enumerate(KERNEL):
        get=lambda act,ver:y[:,:,:,act,ver,c]
        avg=lambda array:array.reshape(N_ID,-1).mean(1)
        for j,p in enumerate(NAMES):
            for l,model in enumerate(VERSIONS):
                a=get(j,l)
                coarse.append(dict(policy=ctrl,prep=p,estimate=model,n=N_ID,
                    **{k:float(a[...,m].mean())for m,k in enumerate(FIELDS[:15])},
                    max_force=a[...,5].max()))
            for b,model in ((1,"algebra"),(2,"plain"),(3,"structured")):
                full=get(j,b)
                for baseline in ("build","masked"):
                    ref=get(0,b) if baseline=="build" else get(j,0)
                    if baseline=="build" and j==0:continue
                    for k in ("full","after","handover","peak","post_peak","xy_mm","zero_ms"):
                        col=FIELDS.index(k)
                        d=avg(full[...,col]-ref[...,col])
                        bad=(full[...,15:]>ref[...,15:]+1.e-7).any(-1)
                        win=(full[...,2]<ref[...,2]-1.e-7)&(full[...,5]<=ref[...,5]+1.e-7)&~bad
                        pairs.append(dict(ctrl=ctrl,prep=p,model=model,reference=baseline,n=len(d),metric=k,
                              difference=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)),lower=int((d<0).sum()),
                              extra=bad.mean(),strict=win.mean()))
            for b,model in ((2,"plain"),(3,"structured")):
                for k in ("full","after","handover"):
                    col=FIELDS.index(k)
                    def value(a,v):return avg(get(a,v)[...,col])
                    # The common early masked prior is the structured GRU. For plain this is a mixed contrast.
                    net=value(0,b)-value(j,b)
                    motion=value(0,0)-value(j,0)
                    read=value(j,0)-value(j,b)
                    inc=read-(value(0,0)-value(0,b))
                    np.testing.assert_allclose(net,motion+inc,atol=1.e-11)
                    terms.append(dict(ctrl=ctrl,model=model,prep=p,metric=k,n=N_ID,
                        total=net.mean(),info=inc.mean(),movement=motion.mean(),own_read=read.mean()))
    for r in pairs:
        bound=t.ppf(1-.025/len(pairs),r["n"]-1)*r["se"]
        r.update(low=r["difference"]-bound,high=r["difference"]+bound)
    export(out/"means.csv",coarse)
    export(out/"comparisons.csv",pairs)
    export(out/"balance.csv",terms)
    result(dict(roots=N_ID,scored=int(np.prod(y.shape[:-1])),comparisons=len(pairs),estimates=VERSIONS,policy=KERNEL))
if __name__=="__main__":assess(Path(os.environ["MX_OUT"]))
