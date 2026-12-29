"""Each frozen prediction is signed before any challenge labels are passed to the scorer."""
from dx_balancescore import *
def predict(name,out):
    setup(41000)
    x=read_conditions()
    stream=[];same=[];methods={}
    if name=="baselines":
        path=verify(DIR/"dxtouchscore/ridge")
        models=classical(x,np.load(path/"ridge.npz")["state"])
        methods={k:v[None]for k,v in models.items()}
    else:
        old=name in OLD_NAMES
        seeds=NET_SEEDS if old else BAL_SEED
        v=[]
        for s in seeds:
            m=load_touch(name[4:],s)if old else balance_model(name,s)
            y,d=predict_model(m,x)
            v.append(y);stream.append(d)
        methods[name]=np.stack(v)
    for k,a in methods.items():
        assert np.isfinite(a).all()
        for t in a:same.append(paired_gap(t))
    save(out/"pred.npz",**methods)
    result(dict(method=name,stream=max(stream,default=0.),same=max(same),n=CH_N))

def score(out):
    v=read_conditions(True)["y"]
    data={};jump=[];allruns=[];gaps=[]
    for job in ("baselines",*OLD_NAMES,*BAL_MODELS):
        m=dep(job)
        gaps.append(json.loads((m/"result.json").read_text()))
        with np.load(m/"pred.npz")as z:
            for name,arr in z.items():
                x=np.stack([diagnostics(a,v)for a in arr])
                data[name]=x.mean(0)
                for j,a in enumerate(x):
                    if name in CLASSICAL:seed=0
                    else:seed=(NET_SEEDS if name in OLD_NAMES else BAL_SEED)[j]
                    allruns.append(dict(method=name,seed=seed,n=len(a),**dict(zip(FIELDS,a.mean((0,1))))))
                for d in fork_stats(arr,v):jump.append(dict(method=name,**d))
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
    jobs={k:Task("mx_dxbalscore.py",(k,),files=BAL_FROZEN)for k in ("baselines",*OLD_NAMES,*BAL_MODELS)}
    jobs["summary"]=Task("mx_dxbalscore.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":score(out)
    else:predict(k,out)
