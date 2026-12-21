"""D13. An interpretable transfer probe after partialling out current persistence."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from evidence import CI

def sample(tag,h):
    step=5 if tag=="K" else 2
    with np.load(DATA/(tag+".npz")) as f:
        x,u,y,r=[f[k] for k in ("x","u","y","rec")]
    span=step*h
    if tag=="K":
        check(np.array_equal(np.bincount(r),[2714]*3+[1714]*3),"source continuity")
        offsets=[np.arange(n) for n in np.bincount(r)]
    else:
        offsets=[]
        for f in sorted((DATA/"h/dev108"/tag[2:]).glob("*/command.npz")):
            with np.load(f) as a:
                offsets.append(windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                   a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)[3])
    use=[];off=0
    for j,ix in enumerate(offsets):
        check(len(ix)==np.count_nonzero(r==j),"input length")
        use.append(np.flatnonzero(ix[span-1:]-ix[:1-span]==span-1)+off)
        off+=len(ix)
    ix=np.concatenate(use)
    check((r[ix]==r[ix+span-1]).all(),"record")
    # alignment at the cut, 100 and 200 ms earlier, using nominal sample periods
    v=x[ix][:,:,[-1,-1-step,-1-2*step],:].astype(float)
    c=v[...,3]
    m=np.concatenate([v[...,1],-np.diff(v[...,5],axis=-1),u[ix,:,1,None]],axis=-1)
    y=(y[ix+span-1,:,1]+u[ix+span-1,:,2]).astype(float)-c[...,0]
    active=np.abs(m[...,3:]).max(2)>1e-6
    return c,m,y,r[ix],active

def remove(c,m,y,fit):
    c=np.asarray(c)
    def norm(x):
        return np.clip((x-x[fit].mean(0))/x[fit].std(0).clip(min=1e-6),-5,5)
    X=np.column_stack([np.ones(len(c)),norm(c)])
    M=norm(m)
    beta=np.linalg.lstsq(X[fit],np.column_stack([y,M])[fit],rcond=1e-9)[0]
    proj=X@beta
    return proj[:,0],M-proj[:,1:]

def kernel(M,y):
    a=M.T@M+np.eye(M.shape[1])*len(M)*.01
    return np.linalg.solve(a,M.T@y)

def error(y,z):
    return [float(np.mean(np.abs(y-z))*1e3),float(np.sqrt(np.mean((y-z)**2))*1e3)]

def source(h):
    c,m,y,ids,_=sample("K",h)
    c=c[:,0];m=m[:,0];y=y[:,0]
    order=np.arange(len(ids))
    for j in range(6):
        ix=np.where(ids==j)[0]
        order[ix]=np.roll(ix,len(ix)//2)
    results={}
    for name,fit in [("to_multisine",ids<3),("to_chirp",ids>=3)]:
        base,act=remove(c,m,y,fit)
        b=kernel(act[fit],(y-base)[fit])
        val=~fit
        anchor,w=remove(c[order],m,y[order],fit)
        wrong=kernel(w[fit],(y[order]-anchor)[fit])
        methods={"hold":np.zeros_like(y),"ar":base,"own":base+act@b,"rotate":base+act@wrong}
        results[name]=dict(n=int(val.sum()),means={k:[float(s) for s in np.mean(
            [error(y[ids==j],v[ids==j]) for j in np.unique(ids[val])],0)] for k,v in methods.items()})
    rng=np.random.default_rng(363022+h)
    cols=[*rng.normal(size=(32,m.shape[1]))]
    for ix in (np.arange(len(c)),order):
        base,a=remove(c[ix],m,y[ix],np.ones(len(c),bool))
        cols.append(kernel(a,y[ix]-base))
    b=np.array(cols).T
    return b/np.linalg.norm(b,axis=0),results

def evaluate(job):
    h,j,directions=job
    ct,mt,yt,rt,_=sample("H_train",h)
    cv,mv,yv,rv,av=sample("H_validation",h)
    tr=np.load(DATA/"families_train.npz")["family"]
    va=np.load(DATA/"families_validation.npz")["family"]
    use=tr[rt]!=j
    hold=va[rv]==j
    check(len(np.unique(rt[use]))==88 and len(np.unique(rv[hold]))==1,"H split")
    result=[];gains=[]
    for axis in range(6):
        c,m,y=[np.concatenate([a[use,axis],b[hold,axis]]) for a,b in ((ct,cv),(mt,mv),(yt,yv))]
        fit=np.arange(len(y))<use.sum()
        base,A=remove(c,m,y,fit)
        residual=(y-base)[fit]
        local=kernel(A[fit],residual)
        # Re-estimate a single scalar per direction on the target, including the two K probes.
        z=A@directions
        gain=(z[fit].T@residual)/((z[fit]**2).sum(0)+.01*fit.sum())
        pred=base[~fit,None]+z[~fit]*gain
        truth=y[~fit]
        methods={"hold":np.zeros(len(truth)),"ar":base[~fit],"own":base[~fit]+A[~fit]@local,
           "aligned":pred[:,-2],"rotate":pred[:,-1]}
        errors={k:np.abs(truth-v)*1e3 for k,v in methods.items()}
        errors["random"]=(np.abs(truth[:,None]-pred[:,:32])*1e3).mean(1)
        result.append(errors)
        gains.append(float(gain[-2]))
    out={}
    for k in result[0]:
        a=np.column_stack([v[k] for v in result])
        active=av[hold]
        out[k]=np.r_[a.mean(),a[active].mean() if active.any() else np.nan,a.mean(0)]
    return j,int(hold.sum()),int(av[hold].sum()),out,gains

def main():
    verify()
    status={}
    for h in (1,2):
        b,k=source(h)
        with ProcessPoolExecutor(int(os.environ.get('AS_WORKERS',12))) as pool:
            rows=list(pool.map(evaluate,[(h,j,b) for j in range(12)]))
        out={key:np.stack([v[3][key] for v in rows]) for key in rows[0][3]}
        good=np.array([v[2]>0 for v in rows])
        check(all(np.isfinite(v[:,[0,2,3,4,5,6,7]]).all() for v in out.values()),"finite")
        cols=[0,2,3,4,5,6,7]
        pairs={}
        for a,p in (("aligned","ar"),("aligned","rotate"),("aligned","random"),("own","ar"),("aligned","own")):
            v=out[p]-out[a]
            pairs[a+"_over_"+p]=CI(v[:,cols][None,:,:])
            pairs[a+"_over_"+p]["active_gain"]=float(v[good,1].mean())
        status[str(h*100)]=dict(K=k,total=sum(v[1] for v in rows),active=sum(v[2] for v in rows),files_active=int(good.sum()),
             means={k:np.nanmean(v,axis=0).tolist() for k,v in out.items()},pairs=pairs,
             negative_scalar=int((np.array([v[4] for v in rows])<0).sum()),
             by_task={k:v[:,0].tolist() for k,v in out.items()})
    report("d13",results=status,columns=["all_mA","active_mA"]+[f"J{i}_mA" for i in range(1,7)],
           paired_columns=["all_mA"]+[f"J{i}_mA" for i in range(1,7)],K_units=["MAE_mA","RMSE_mA"],random_directions=32)
if __name__=="__main__":main()
