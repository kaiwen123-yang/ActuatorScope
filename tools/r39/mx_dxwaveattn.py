"""Two causal attention baselines under the identical paired-data substitution.
Select neither model nor checkpoint from test data. Use both settings and all three seeds.
"""
from mx_dxwavecheck import *
from mx_dxattention import AttentionControl
WA_FILES=CHECK_F+("mx_dxwavecheck.py","mx_dxattention.py",
    DIR/"dxattention/summary/done.json",DIR/"dxwavecheck/summary/done.json")
WA_KINDS=("plain","gate_features")

def attention_name(style,kind,seed):
    return f"fit_{style}_{kind}_{seed}"
def attention_at(style,kind,seed,local=False):
    if style=="previous":
        path=verify(DIR/"dxattention"/f"{kind}_{seed}")
    else:
        name=attention_name(style,kind,seed)
        path=dep(name)if local else verify(DIR/"dxwaveattn"/name)
    return model_at(kind,path,AttentionControl)
def infer_attention(style,kind,out):
    setup(41500);gaps=[]
    for label in ("wave","old"):
        if style=="previous"and label=="old":continue
        x,_,_=retrieval(label,"features")
        for j,seed in enumerate(PSEED):
            model=attention_at(style,kind,seed,True)
            s,u,a,e=emit_batch(model,x)
            assert np.isfinite(s).all()and np.isfinite(a).all()
            save(out/(label+str(j)+".npz"),state=s,theta=u,branch=a)
            gaps.append(e)
    result(dict(style=style,kind=kind,max_prefix=max(gaps)))

def analyse_attention(out):
    rows=[];seeds=[];tests=[];reports=[];gaps=[]
    jobs={(a,k):dep("test_"+code_w(a,k))for a in REGIMES for k in WA_KINDS}
    for label in ("old","wave"):
        d,y,tags=retrieval(label,"both")
        goal=d["act"][...,32]*2.
        del d
        values={}
        with np.load(verify(DIR/"dxwavecheck/summary")/(label+"_parent_metrics.npz"))as table:
            for k in table:values[k]=table[k]
        for (style,k),directory in jobs.items():
            metrics=[]
            for i,s in enumerate(PSEED):
                if label=="old"and style=="previous":file=verify(DIR/"dxattention"/("infer_"+k))/f"s{s}.npz"
                else:file=directory/(label+str(i)+".npz")
                with np.load(file)as f:
                    state,pred,theta=[f[q].astype(float)for q in ("state","branch","theta")]
                v=measure_d(state,pred,theta,y,tags,goal)
                metrics.append(v)
                seeds.append(dict(test=label,style=style,method=k,seed=s,n=len(v),force_N=v[...,0].mean(),
                            shaft_Nm=v[...,4].mean(),effect_N=v[...,10].mean(),regret=v[...,16].mean()))
            key="attn_"+code_w(style,k)
            values[key]=np.mean(metrics,0)
            for name,z in sections(label,values[key]):
                rows.append(dict(test=label,model=key,group=name,n=len(z),**recorded_metrics(k,z.mean(0))))
            gaps.append(json.loads((directory/"result.json").read_text())["max_prefix"])
        pairs=[]
        for style in REGIMES:
            m="attn_"+code_w(style,"gate_features")
            for k in ("attn_"+code_w(style,"plain"),code_w(style,"gate_features"),code_w(style,"gate_free"),
                           code_w(style,"ridge_split")):pairs.append((m,k))
            pairs.append(("attn_"+code_w(style,"plain"),code_w(style,"plain")))
        for kind in WA_KINDS:
            for a,b in (("smooth","previous"),("smooth","plateau"),("plateau","previous")):
                pairs.append(("attn_"+code_w(a,kind),"attn_"+code_w(b,kind)))
        for lhs,rhs in pairs:
            for g,z in sections(label,values[lhs]-values[rhs]):
                if g not in ("all","varying","electrical","state_dependent","analytic_time","steady","both"):continue
                for m in ("force_N","shaft_Nm")if rhs.endswith("_ridge_split")else ("force_N","shaft_Nm","effect_force_N","regret"):
                    tests.append((dict(test=label,method=lhs,base=rhs,group=g,metric=m),z[:,FIELDS_D.index(m)]))
        save(out/(label+"_paired.npz"),**{k:v for k,v in values.items()if k.startswith("attn_")})
    for q,a in tests:
        r=student.ppf(1.-.025/len(tests),len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        reports.append(dict(**q,n=len(a),delta=a.mean(),lo=a.mean()-r,hi=a.mean()+r,lower=int(sum(a<0))))
    export(out/"models.csv",rows);export(out/"contrasts.csv",reports);export(out/"seeds.csv",seeds)
    result(dict(methods=WA_KINDS,tests=len(tests),seeds=PSEED,maximum_gap=max(gaps),
           fits={k:json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])if k.startswith("fit_")}))

def plan():
    verify_graph("dxattention",True);verify_graph("dxwavecheck",True)
    jobs={}
    for s in PSEED:
        for k in WA_KINDS:
            for a in W_TRAIN:
                jobs[attention_name(a,k,s)]=Task("mx_dxwaveattn.py",("fit",a,k,s),files=WA_FILES,gpu=5100)
    for k in WA_KINDS:
        for a in REGIMES:
            deps=tuple(attention_name(a,k,s)for s in PSEED)if a!="previous"else ()
            jobs["test_"+code_w(a,k)]=Task("mx_dxwaveattn.py",("infer",a,k),deps,files=WA_FILES)
    jobs["summary"]=Task("mx_dxwaveattn.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":analyse_attention(out)
    elif op=="fit":train_alternative(AttentionControl,input_loader(sys.argv[2]),sys.argv[3],int(sys.argv[4]),out)
    else:infer_attention(sys.argv[2],sys.argv[3],out)
