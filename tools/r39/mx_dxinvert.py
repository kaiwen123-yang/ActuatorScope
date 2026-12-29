"""Assess surface ordinate, local tangent and equilibrium response on disjoint physical parents."""
from dx_invert import *
SHAPE_FIELDS=("height_mm","k_Npm","c_NsPm","convexity","curve_mm","tangent_Npm","target_mm","at_2N_Npm")
S_BASE=("nominal","grid_mean","grid_mode")
def key_shape(kind,seed):return f"{kind}_{seed}"

@torch.no_grad()
def infer_shape(kind,out):
    setup(S_SEED[0])
    d=load_table("test",False,dep("test"))
    x=torch.as_tensor(d["data"]);s=torch.as_tensor(d["summary"])
    estimates=[];errors=[]
    for seed in S_SEED:
        model=open_shape(kind,dep(key_shape(kind,seed)))
        a=model(x,s)
        for j,k in enumerate(S_CUTS):
            b=model(x[:,:k+1],s[:,j:j+1],True)
            errors.append(float(((a[:,j]-b[:,0])/model.scale).abs().max()))
        estimates.append(a.numpy())
    v=np.stack(estimates)
    assert max(errors)<1.e-4 and np.isfinite(v).all()
    save(out/"estimate.npz",values=v)
    result(dict(kind=kind,prefix=max(errors),n=v.shape[1]))

def summary_shape(out):
    d=load_table("test",True,dep("test"))
    truth=d["true"];s=d["summary"]
    old=s[...,:4].copy();old[:]=[0.,900.,10.,0.]
    methods={"nominal":old[None],"grid_mean":s[None,...,:4],"grid_mode":s[None,...,8:12]}
    drifts=[];fits=[]
    for kind in S_KINDS:
        methods[kind]=np.load(dep("pred_"+kind)/"estimate.npz")["values"]
        drifts.append(json.loads((dep("pred_"+kind)/"result.json").read_text())["prefix"])
        for seed in S_SEED:fits.append(json.loads((dep(key_shape(kind,seed))/"result.json").read_text()))
    assert len(fits)==15 and all(q["n"]==S_N for q in fits)
    rows=[];comparisons=[];predictions=[];stored={}
    n=len(truth);idx=np.arange(n)
    by_surface=((idx//4)%2)==1
    groups=(("all",idx>=0),("same_drive",idx%4<2),("novel_drive",idx%4>=2),("linear",~by_surface),("spatial",by_surface))
    for name,a in methods.items():
        for j,cut in enumerate(S_CUTS):
            for slot,v in enumerate(("initial","moved")):
                measures=np.stack([shape_error(q[:,j].astype(float),truth[:,slot])for q in a])
                stats=measures.mean(0);stored[name,cut,v]=stats
                for label,keep in groups:
                    rows.append(dict(method=name,cut_ms=50*cut,point=v,group=label,n=int(sum(keep)),
                              **dict(zip(SHAPE_FIELDS,stats[keep].mean(0)))))
    for lhs,rhs in (("grid_curve","grid_mean"),("grid_curve","observer_label"),("grid_curve","grid_label"),
                    ("grid_curve","packet_curve"),("grid_label","observer_label"),
                    ("observer_label","packet_label"),("packet_curve","packet_label")):
        for cut in S_CUTS:
            for g,z,slot in (("all",idx>=0,"initial"),("novel_drive",idx%4>=2,"initial"),("spatial",by_surface,"moved")):
                d=(stored[lhs,cut,slot]-stored[rhs,cut,slot])[z]
                for i in (0,4,6,7):
                    comparisons.append((dict(method=lhs,base=rhs,cut_ms=50*cut,point=slot,group=g,
                                  score=SHAPE_FIELDS[i]),d[:,i]))
    for code,v in comparisons:
        pad=student.ppf(1.-.025/len(comparisons),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        predictions.append(dict(**code,n=len(v),delta=v.mean(),lo=v.mean()-pad,hi=v.mean()+pad,lower=int(sum(v<0.))))
    export(out/"surface.csv",rows);export(out/"diff.csv",predictions)
    result(dict(models=S_KINDS,seeds=S_SEED,cuts=S_CUTS,parents=n,root=C_FOLDS["test"][0],
           samples=C_FOLDS,comparisons=len(comparisons),maximum_gap=max(drifts),
           inputs={k:json.loads((dep(k)/"result.json").read_text())for k in C_FOLDS},fits=fits))

def plan():
    for name in ("dxwaveattn","dxcross"):verify_graph(name,True)
    jobs={k:Task("mx_dxinvert.py",("data",k),files=S_FILES)for k in C_FOLDS}
    for s in S_SEED:
        for k in S_KINDS:
            jobs[key_shape(k,s)]=Task("mx_dxinvert.py",("train_net",k,s),("train","tune"),gpu=1900)
    for k in S_KINDS:
        jobs["pred_"+k]=Task("mx_dxinvert.py",("predict",k),("test",*(key_shape(k,s)for s in S_SEED)))
    jobs["summary"]=Task("mx_dxinvert.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="data":prep_fold(sys.argv[2],out)
    elif op=="train_net":shape_train(sys.argv[2],int(sys.argv[3]),out)
    elif op=="predict":infer_shape(sys.argv[2],out)
    elif op=="summary":summary_shape(out)
    else:raise ValueError(op)
