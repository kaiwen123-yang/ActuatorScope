"""Clean replacement for the dxbalscore aggregation. Preserve seed and parent axes explicitly."""
from mx_dxbalscore import *

def jumps(data,y):
    true=np.take(y[...,0],LEAPS,axis=1).astype(float)
    pred=np.take(data[...,0],LEAPS,axis=2).astype(float)
    assert true.shape==(len(y),2,LC)and pred.shape==(len(data),len(y),2,LC)
    for j,k in enumerate(LEAPS):
        np.testing.assert_array_equal(true[:,j],y[:,k,:,0])
        np.testing.assert_array_equal(pred[:,:,j],data[:,:,k,:,0])
    rows=[]
    for r in range(-1,9):
        k=r+CH_AT
        d=pred[:,:,:,k]-true[None,:,:,k]
        expected=true[:,0,k]-true[:,1,k]
        model=pred[:,:,0,k]-pred[:,:,1,k]
        rows.append(dict(offset_ms=50*r,n=len(y),expected_delta_N=expected.mean(),
                 response_N=model.mean(),effect_RMS_N=np.mean(np.sqrt(((model-expected)**2).mean(1))),
                 force_RMS_N=np.mean(np.sqrt((d**2).mean((1,2)))),force_MAE_N=np.mean(abs(d))))
    return rows

def summary_corrected(out):
    v=read_conditions(True)["y"]
    data={};jump=[];allruns=[];gaps=[]
    for job in ("baselines",*OLD_NAMES,*BAL_MODELS):
        m=dep(job)
        gaps.append(json.loads((m/"result.json").read_text()))
        with np.load(m/"pred.npz")as z:
            for name,arr in z.items():
                x=np.stack([diagnostics(a,v)for a in arr])
                assert x.shape==(len(arr),CH_N,len(B_CASES),len(FIELDS))
                data[name]=x.mean(0)
                for j,a in enumerate(x):
                    if name in CLASSICAL:seed=0
                    else:seed=(NET_SEEDS if name in OLD_NAMES else BAL_SEED)[j]
                    record=dict(zip(FIELDS,a.mean((0,1))))
                    if name=="static":
                        for k in ("speed_rad_s","shaft_Nm","previous_N"):record[k]=""
                    allruns.append(dict(method=name,seed=seed,n=len(a),**record))
                for d in jumps(arr,v):jump.append(dict(method=name,**d))
    assert set(data)==set(BASE_SERIES)
    lim=json.loads((verify(DIR/"dxchallenge/summary")/"result.json").read_text())
    assert all(d["force_MAE_N"]>=lim["mae_lower_bound"]-5.e-5 and d["force_RMS_N"]>=lim["rms_lower_bound"]-5.e-5
               for d in jump if d["offset_ms"]==0)
    n=compare_states(data,out)
    export(out/"response.csv",jump);export(out/"seeds.csv",allruns)
    save(out/"individual.npz",**data)
    result(dict(seed=CH_SEED,n=CH_N,cases=B_CASES,net_seeds=BAL_SEED,earlier=NET_SEEDS,methods=BASE_SERIES,
           max_stream=max(g["stream"]for g in gaps),max_prefix_gap=max(g["same"]for g in gaps),
           conditions=len(B_CASES)*CH_N,intervals=n))

def plan():
    for k in ("dxchallenge","dxbalance","dxtouchscore"):verify_graph(k,True)
    files=BAL_FROZEN+("mx_dxbalscore.py",)
    jobs={k:Task("mx_dxbalfix.py",(k,),files=files)for k in ("baselines",*OLD_NAMES,*BAL_MODELS)}
    jobs["summary"]=Task("mx_dxbalfix.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":summary_corrected(out)
    else:predict(k,out)
