"""Freeze all predictions before scoring. Reuse the exact DX38 baseline on its mature test split."""
from dx_wavefit import *
W_SCORE=W_FIT+("mx_dxwavefit.py",DIR/"dxwavefit/summary/done.json")
def retrieval(label,mode):
    if label=="old":return load_duet("test",mode)
    assert label=="wave"
    d,y,meta=combine_wave("test",mode)
    if meta is not None:
        meta=meta.copy();meta[...,0]=-1  # no missing-surface condition in this second test
    return d,y,meta

def code_w(a,b):return a+"_"+b

def forecast(style,kind,out):
    setup(41260);eps=0.
    for label in ("wave","old"):
        if style=="previous"and label=="old":continue
        data,_,_=retrieval(label,"features")
        if kind=="ridge_split":
            x,p=choose_channels(data,kind)
            w=wave_linear(style)
            h=block_lag(torch.as_tensor(x,dtype=torch.float64).flatten(0,1),3)
            s=p+(h.numpy()@w).reshape(p.shape)
            assert np.isfinite(s).all()
            save(out/(label+".npz"),state=s.astype("f"))
        else:
            for n,seed in enumerate(PSEED):
                model=wave_model(style,kind,seed)
                s,v,a,diff=emit_batch(model,data,check=True)
                eps=max(eps,diff)
                assert np.isfinite(s).all()and np.isfinite(a).all()and np.isfinite(v).all()
                save(out/(label+str(n)+".npz"),state=s,branch=a,theta=v)
    result(dict(style=style,method=kind,prefix=eps))

def collect_w(label,paths):
    d,y,m=retrieval(label,"both")
    target=2.*d["act"][...,32]
    del d
    values={};runs=[]
    if label=="old":
        with np.load(verify(DIR/"dxduoscore/summary")/"parents.npz")as h:
            for k in W_MODELS:values["previous",k]=h[k]
    for (style,kind),folder in paths.items():
        if style=="previous"and label=="old":continue
        if kind=="ridge_split":
            s=np.load(folder/(label+".npz"))["state"]
            e=s.astype(float)-y["state"]
            shape=s.shape[:2]
            record=np.zeros((*shape,len(FIELDS_D)))
            record[...,:5]=np.stack([rfinal(q)for q in (e[...,0],e[:,:,FOCUS,0],e[...,1],e[...,2:8],e[...,8:14])],-1)
        else:
            allseeds=[]
            for n,seed in enumerate(PSEED):
                with np.load(folder/(label+str(n)+".npz"))as p:
                    s,f,t=(p[k].astype(float)for k in ("state","branch","theta"))
                z=measure_d(s,f,t,y,m,target)
                allseeds.append(z)
                runs.append(dict(test=label,style=style,method=kind,seed=seed,n=len(z),
                        force_N=z[...,0].mean(),shaft_Nm=z[...,4].mean(),primary_effect_N=z[...,10].mean(),
                        regret=z[...,16].mean()))
            record=np.mean(allseeds,0)
        values[style,kind]=record
    return values,runs

def sections(label,v):
    keys=CASES_D if label=="old"else W_TEST
    for j,kind in enumerate(keys):yield kind,v[:,j]
    yield "all",v.mean(1)
    yield "nonbase",v[:,1:].mean(1)
    if label=="wave":
        yield "state_dependent",v[:,4:].mean(1)
        yield "analytic_time",v[:,2:4].mean(1)
    else:yield "electrical",v[:,[2,3]].mean(1)
    idx=np.arange(len(v))
    yield "both",v[(idx%4>=2)&((idx//4)%2==1)].mean(1)

def summary_wave(out):
    comparisons=[]
    for k in W_MODELS:
        for a,b in (("smooth","previous"),("smooth","plateau"),("plateau","previous")):
            comparisons.append(((a,k),(b,k)))
    for a in REGIMES:
        for k,q in (("gate_linked","gate_free"),("gate_linked","plain"),("gate_linked","filter"),
            ("gate_features","filter"),("gate_pair","gate_features"),("gate_linked","ridge_split"),
            ("gate_free","ridge_split"),("gate_free","plain")):
            comparisons.append(((a,k),(a,q)))
    paths={(a,k):dep(code_w(a,k))for a in REGIMES for k in W_MODELS}
    rows=[];tests=[];trials=[];reports=[]
    for label in ("old","wave"):
        values,seeds=collect_w(label,paths)
        trials.extend(seeds)
        for (a,k),v in values.items():
            for g,part in sections(label,v):
                card=recorded_metrics(k,part.mean(0))
                if k=="ridge_split":
                    # Ridge is trained on state only in these new comparisons.
                    for f in FIELDS_D[5:]:card[f]=""
                rows.append(dict(test=label,training=a,method=k,group=g,n=len(part),**card))
        for lhs,rhs in comparisons:
            u=values[lhs]-values[rhs]
            for g,part in sections(label,u):
                if g not in ("all","varying","electrical","state_dependent","analytic_time","steady","both"):continue
                for metric in ("force_N","shaft_Nm")if "ridge_split"in (lhs[1],rhs[1])else ("force_N","shaft_Nm","effect_force_N","regret"):
                    tests.append((dict(test=label,style=lhs[0],model=lhs[1],reference=rhs[0],base=rhs[1],group=g,metric=metric),
                                part[:,FIELDS_D.index(metric)]))
        save(out/(label+"_parent_metrics.npz"),**{code_w(a,k):v for (a,k),v in values.items()})
    for r,arr in tests:
        d=student.ppf(1.-.025/len(tests),len(arr)-1)*arr.std(ddof=1)/np.sqrt(len(arr))
        reports.append(dict(**r,n=len(arr),delta=arr.mean(),lo=arr.mean()-d,hi=arr.mean()+d,lower=int(sum(arr<0))))
    export(out/"performance.csv",rows);export(out/"contrasts.csv",reports);export(out/"seeds.csv",trials)
    result(dict(tests=len(tests),origins=[DATA_D["test"][0],W_CHECK],parents=[DATA_D["test"][1],W_TOTAL],
          variants=REGIMES,models=W_MODELS,seeds=PSEED,maximum_prefix_error=max(
            json.loads((f/"result.json").read_text())["prefix"]for f in paths.values())))

def plan():
    verify_graph("dxwavefit",True)
    jobs={code_w(a,k):Task("mx_dxwavescore.py",(a,k),files=W_SCORE)for a in REGIMES for k in W_MODELS}
    jobs["summary"]=Task("mx_dxwavescore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":summary_wave(out)
    else:forecast(op,sys.argv[2],out)
