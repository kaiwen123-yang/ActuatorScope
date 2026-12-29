"""Stress the linear baseline under a longer causal history and a wider regularization sweep."""
from dx_duoscore import *
LONG_FILES=D_FILES+("mx_dxduoscore.py",DIR/"dxduoscore/summary/done.json")
LENGTHS=(1,2,3,5,8,12)
ALPHAS=tuple(10.**p for p in range(-10,-1))
TYPES_L=("plain_lag","filter_lag","split_lag")
def block_lag(x,k):
    seq=torch.arange(x.shape[1],device=x.device)
    return torch.cat([torch.ones_like(x[...,:1])]+[x[:,torch.clamp(seq-i,min=0)]for i in range(k)],-1)
def choose_channels(d,kind):
    x=d["x"]
    observed=[x[...,:NREAD]if kind=="plain_lag"else x,d["signal"]*.25,d["tare"]*.25]
    prior=d["prior"].astype(float)
    if kind!="plain_lag":observed.insert(1,d["static"]*.5)
    else:prior=np.concatenate((np.zeros_like(prior[...,:2]),.16*x[...,24:30],d["signal"]*plant.KT),axis=-1)
    if kind=="split_lag":observed.extend((d["split"],d["aux"].clip(-6.,6.)))
    return np.concatenate(observed,-1),prior

def iter_records(split,kind,labels):
    for name in parts_d(split):
        p=verify(DIR/"dxduet"/name,False)
        with np.load(p/"legal.npz")as d:x,b0=choose_channels(dict(d),kind)
        y=None
        if labels:
            with np.load(p/"labels.npz")as d:y=d["state"]
        r=x.shape
        yield torch.as_tensor(x.reshape(-1,r[-2],r[-1]),device="cuda",dtype=torch.float64),b0,y

def solve_lag(kind,out):
    setup(41300)
    moment=0.;cross=0.;n=0
    for x,base,y in iter_records("train",kind,True):
        lag=block_lag(x,max(LENGTHS)).flatten(0,1)
        target=torch.as_tensor(y-base,dtype=torch.float64,device="cuda").reshape(-1,14)
        moment=moment+lag.T@lag
        cross=cross+lag.T@target;n+=len(lag)
    width=x.shape[-1]
    rows=[];criterion=[];parameters=[];gap=0.
    reference="ridge_split"if kind=="split_lag"else "ridge"if kind=="filter_lag"else None
    sample=[];targets=[]
    for x,base,y in iter_records("tune",kind,True):
        sample.append(x)
        targets.append(torch.as_tensor(y-base,device="cuda",dtype=torch.float64).reshape(-1,14))
    test=block_lag(torch.cat(sample),max(LENGTHS)).flatten(0,1)
    truth=torch.cat(targets)
    for t in LENGTHS:
        dim=int(1+width*t)
        M=moment[:dim,:dim];C=cross[:dim]
        coeff=[]
        for alpha in ALPHAS:
            fit=torch.linalg.solve(M+torch.eye(dim,device="cuda",dtype=torch.float64)*(n*alpha),C)
            coeff.append(fit)
            if reference and t==3 and alpha==1.e-6:
                file=verify(DIR/f"dxduoscore/fit_{reference}")
                prior=torch.as_tensor(np.load(file/"linear.npz")["state"],device="cuda",dtype=torch.float64)
                gap=float((test[:,:dim]@(fit-prior)).abs().max())
                assert gap<2.e-5,(kind,gap)
        pred=test[:,:dim]@torch.cat(coeff,1)
        err=(pred.reshape(len(test),len(ALPHAS),14)-truth[:,None,:]).square().mean(0).sqrt().cpu().numpy()
        for p,a,r in zip(coeff,ALPHAS,err):
            # Tune only the current pressure endpoint; secondary errors do not select the winner.
            criterion.append(float(r[0]));parameters.append(p)
            rows.append(dict(type=kind,taps=t,alpha=a,force_N=r[0],previous_N=r[1],
                        speed_rad_s=rms(r[2:8]),shaft_Nm=rms(r[8:14])))
    assert np.isfinite(criterion).all()
    pos=int(np.argmin(criterion))
    save(out/"fit.npz",state=parameters[pos].cpu().numpy())
    export(out/"tune.csv",rows)
    result(dict(training=n,tune=len(truth),index=pos,selected=rows[pos],width=width,grid=len(rows),
           previous_error=gap,memory_MB=torch.cuda.max_memory_reserved()/1.e6))

def fresh_lag(kind,out):
    d=dep("fit_"+kind)
    cfg=json.loads((d/"result.json").read_text())
    w=np.load(d/"fit.npz")["state"]
    y=[]
    for name in parts_d("test"):
        folder=verify(DIR/"dxduet"/name,False)
        with np.load(folder/"legal.npz")as v:x,prior=choose_channels(dict(v),kind)
        a=torch.as_tensor(x,dtype=torch.float64).flatten(0,1)
        z=block_lag(a,cfg["selected"]["taps"]).numpy()
        y.append(prior+(z@w).reshape(prior.shape))
    s=np.concatenate(y)
    save(out/"forecast.npz",est=s.astype("f"))
    result(cfg)

def finish_long(out):
    _,truth,tags=load_duet("test","labels")
    data=[];allrows={};configs=[]
    p=verify(DIR/"dxduoscore/summary")
    with np.load(p/"parents.npz")as f:
        for k in ("plain","filter","gate_features","gate_linked","gate_free","ridge","ridge_split"):
            allrows[k]=f[k][...,[0,1,2,3,4]]
    for k in TYPES_L:
        v=np.load(dep(k)/"forecast.npz")["est"].astype(float)-truth["state"]
        allrows[k]=np.stack([rfinal(a)for a in (v[...,0],v[:,:,FOCUS,0],v[...,1],v[...,2:8],v[...,8:14])],-1)
        configs.append(json.loads((dep(k)/"result.json").read_text()))
    names=FIELDS_D[:5]
    for k,v in allrows.items():
        for g,x in partitions(v):data.append(dict(method=k,group=g,n=len(x),**dict(zip(names,x.mean(0)))))
    tests=[];scores=[]
    for lhs,rhs in (("gate_linked","split_lag"),("gate_free","split_lag"),("gate_features","split_lag"),
          ("split_lag","ridge_split"),("filter_lag","ridge"),("plain_lag","plain"),("split_lag","plain_lag")):
        for g,x in partitions(allrows[lhs]-allrows[rhs]):
            if g in ("all","nonbase","varying","electrical","servo","simultaneous"):
                for j in (0,4):
                    tests.append((dict(method=lhs,base=rhs,metric=names[j],group=g),x[:,j]))
    for m,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        scores.append(dict(**m,n=len(d),diff=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0))))
    export(out/"performance.csv",data);export(out/"paired.csv",scores)
    result(dict(configs=configs,contrasts=len(scores),seed=DATA_D["test"][0]))

def plan():
    verify_graph("dxduoscore",True)
    jobs={"fit_"+k:Task("mx_dxlongridge.py",("fit",k),files=LONG_FILES,gpu=3800)for k in TYPES_L}
    for k in TYPES_L:jobs[k]=Task("mx_dxlongridge.py",("predict",k),("fit_"+k,))
    jobs["summary"]=Task("mx_dxlongridge.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":solve_lag(sys.argv[2],out)
    elif op=="predict":
        setup(41300);fresh_lag(sys.argv[2],out)
    else:finish_long(out)
