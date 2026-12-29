"""Fixed path local disturbance gains and paired nonlinear checks on 26 one-packet perturbations."""
from dx_response import *
LINEAR_N=96
BLOCK_R=4
LINEAR_SEED=4019311

def test_one(first,out):
    w=read_models(verify(DIR/"dxphasecal/weights"))[2]
    values=[];checks=[];sums=[];clips=[]
    for i in range(first,first+BLOCK_R):
        v,p,r,n=response_experiment(LINEAR_SEED,i,w)
        values.append(v);checks.append(p);sums.append(r);clips.append(n)
        print(i,flush=True)
    y=np.stack(values);val=np.stack(checks)
    assert np.isfinite(y).all()and np.isfinite(val).all()
    save(out/"response.npz",y=y,p=val,clips=np.array(clips))
    result(dict(first=first,n=BLOCK_R,identity=max(sums),limit=sum(clips)))

def finish_response(out):
    folders=[dep(f"p{i}")for i in range(0,LINEAR_N,BLOCK_R)]
    t=[dict(np.load(p/"response.npz"))for p in folders]
    y=np.concatenate([r["y"]for r in t]);audit=np.concatenate([r["p"]for r in t])
    clips=np.concatenate([r["clips"]for r in t])
    rows=[];tests=[];pairs=[];validation=[]
    for kk,gain in enumerate(KI_R):
        for j,name in enumerate(R_NAMES):
            r=y[:,j,kk]
            rows.append(dict(method=name,gain=gain,n=len(r),**dict(zip(STATE_R,r.mean(0))),
                  p95_maximum=np.quantile(r[:,1],.95),biggest=r[:,1].max(),over2=int((r[:,1]>2.).sum())))
            if name=="mixed":continue
            for h in (0,1,2,3,6):
                d=y[:,R_NAMES.index("mixed"),kk,h]-r[:,h]
                tests.append((dict(method="mixed",base=name,gain=gain,metric=STATE_R[h]),d))
    for name,d in tests:
        e=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**name,n=len(d),delta=d.mean(),lo=d.mean()-e,hi=d.mean()+e,lower=int(sum(d<0))))
    for j in range(audit.shape[1]):
        d=audit[:,j]
        ratio=d[:,1]/np.maximum(d[:,2],1.e-8)
        validation.append(dict(method=R_NAMES[int(d[0,0])],n=len(d),mean_signal_N=d[:,2].mean(),
             median_error_N=np.median(d[:,1]),q95_error_N=np.quantile(d[:,1],.95),
             max_error_N=d[:,1].max(),median_relative=np.median(ratio),q95_relative=np.quantile(ratio,.95),
             above10pct=int((ratio>.1).sum()),correction_clip=int(d[:,-1].sum())))
    export(out/"gain.csv",rows);export(out/"pairs.csv",pairs);export(out/"check.csv",validation)
    result(dict(seed=LINEAR_SEED,n=len(y),clipped_pulses=int(clips.sum()),clipped_parents=int((clips>0).sum()),
         identity=max(json.loads((p/"result.json").read_text())["identity"]for p in folders),
         comparisons=len(pairs),finite_difference=DOSE_R,nonlinear_checks=int(np.prod(audit.shape[:2])),
         pulse_sweeps=len(y)*COUNT_R*2))

def plan():
    verify_graph("dxphasecal",True)
    jobs={f"p{i}":Task("mx_dxresponse.py",(i,),files=R_FILES)for i in range(0,LINEAR_N,BLOCK_R)}
    jobs["summary"]=Task("mx_dxresponse.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1]
    if op=="summary":finish_response(Path(os.environ["MX_OUT"]))
    else:test_one(int(op),Path(os.environ["MX_OUT"]))
