"""Same controller gain. Do the two bands need different force readouts?"""
from dx_band import *
BN_SEED=4019301
BN_N=72
BN_BLOCK=2
BN_CASES=("steady","servo","meter","varying")
def band_model(first,out):
    models=read_models(verify(DIR/"dxphasecal/weights"))
    codes=[]
    for i in range(first,first+BN_BLOCK):
        tr,z,j=phase_trial(BN_SEED,i,False)
        for condition in BN_CASES:
            c=phase_condition(tr,BN_SEED,i,condition)
            for sub in (2,4):
                cases=[evaluate_band(tr,z,j,c,k,models,sub)for k in BAND_NAMES]
                codes.append(np.stack(cases))
            print(i,condition,flush=True)
        plant.robot.cache_clear()
    y=np.stack(codes).reshape(BN_BLOCK,len(BN_CASES),2,len(BAND_NAMES),50)
    assert np.isfinite(y).all()
    save(out/"metrics.npz",y=y)
    result(dict(first=first,n=BN_BLOCK,real=int(np.prod(y.shape[:-1]))))

def summarize_band(out):
    data=np.concatenate([np.load(dep(f"p{i}")/"metrics.npz")["y"]for i in range(0,BN_N,BN_BLOCK)])
    rows=[];tests=[];intervals=[]
    features=(*NAMES_C,*tuple(f"load_{k}"for k in range(24)),*BL_SIGNALS)
    for h,name in enumerate((*BN_CASES,"all")):
        v=data[:,h:h+1]if h<len(BN_CASES)else data
        for base in ("static","local"):
            b=v[:,:,:,BAND_NAMES.index(base),:40]
            for j,k in enumerate(BAND_NAMES):
                a=v[:,:,:,j]
                passed=joint_contact(a[...,:40],b)
                count={u:int(val.any(2).sum())if u in ("burden","over5")else int(val.all(2).sum())for u,val in passed.items()}
                avg=a.mean((0,1,2))
                rows.append(dict(method=k,baseline=base,group=name,n=len(a),conditions=len(a)*a.shape[1],
                           privileged=int(k in SECRET),**count,**dict(zip(NAMES_C,avg[:16])),
                           **dict(zip(BL_SIGNALS,avg[40:])),cost=preference(a).mean(),
                           max_pressure=a[...,4].max(),max_delta_current=(a[...,28:34]-b[...,28:34]).max(),
                           max_delta_shaft=(a[...,34:40]-b[...,34:40]).max()))
        for k in BAND_NAMES:
            if k=="correct20":continue
            q=v[:,:,:,BAND_NAMES.index("correct20")]
            u=v[:,:,:,BAND_NAMES.index(k)]
            for j in (0,1,3,4,7,41,43,-1):
                t=preference(q)-preference(u)if j<0 else (q-u)[...,j]
                tests.append((dict(group=name,baseline=k,metric="cost"if j<0 else features[j]),t.mean((1,2))))
    for meta,t in tests:
        r=student.ppf(1.-.025/len(tests),len(t)-1)*t.std(ddof=1)/np.sqrt(len(t))
        intervals.append(dict(**meta,n=len(t),diff=t.mean(),lo=t.mean()-r,hi=t.mean()+r,lower=int(sum(t<0))))
    export(out/"results.csv",rows);export(out/"pairs.csv",intervals)
    result(dict(seed=BN_SEED,n=BN_N,controllers=BAND_NAMES,cases=BN_CASES,
               simulations=int(np.prod(data.shape[:-1])),parameters=BASE_GAINS,tests=len(tests)))
def plan():
    verify_graph("dxphasecal",True)
    jobs={f"p{i}":Task("mx_dxband.py",(i,),files=BAND_FILES)for i in range(0,BN_N,BN_BLOCK)}
    jobs["summary"]=Task("mx_dxband.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":summarize_band(out)
    else:band_model(int(op),out)
