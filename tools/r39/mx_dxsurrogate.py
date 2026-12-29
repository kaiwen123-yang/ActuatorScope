"""Fit the inner-loop model, then independently compare directional derivatives with centered finite differences."""
from dx_surrogate import *
SUR_SEED=4019561
SUR_N=24
SUR_STEP=4

def fit_control(out):
    setup(41800)
    fits=infer_coefficients(surface_examples("fit"))
    save(out/"coefs.npz",**fits)
    fit_report(fits,surface_examples("check"),out)
    result(dict(train=512,check=384,fields=SUB_FIELDS,weights=[1,2,6,6],penalty=1.e-5,comparisons=12,
           targets="causal force feedback after B, labels in calibration only"))

def gradient_descriptor(m,direction):
    u=m["basis"]@direction
    act=.00006*u;eps=1.e-7
    p=replay_horizon(m,act,True,True)
    plus,minus=[replay_horizon(m,act+sign*eps*u,False,True)for sign in (1.,-1.)]
    finite=(plus["y"][:30]-minus["y"][:30])/(2.*eps)
    exact=p["g"]@direction.ravel()
    goal=m["inputs"][4]
    trace=(vectors(plus["history"],goal)-vectors(minus["history"],goal))/(2.*eps)
    dense=p["series"]@direction.ravel()
    def gap(a,b):return np.linalg.norm(a-b)/max(1.e-9,np.linalg.norm(a))
    return np.array([gap(finite[:4],exact[:4]),gap(finite[4:],exact[4:]),gap(trace,dense)])

def check_transfer(first,out):
    slopes=dict(np.load(dep("fit")/"coefs.npz"))
    funcs={k:new_kernel(tuple(v))for k,v in slopes.items()}
    stats=[];parity=[]
    for i in range(first,first+SUR_STEP):
        tr=trial(SUR_SEED,i,C_DRIVER[i%4],C_MATERIALS[i//4%3])
        z,j=calibrate(tr);p,r=initialize_h(tr,z,j,20)
        model=privileged_model(tr,p,r,False)
        model["basis"]=reserved_basis(5)
        rng=np.random.default_rng([SUR_SEED,i,184])
        v=rng.uniform(-1.,1.,(8,6))
        y0=replay_horizon(model,tangent=True)
        y1=replay_horizon(dict(model,fn=funcs["static"]),tangent=True)
        parity.append([abs(y0[k]-y1[k]).max()for k in ("y","g")])
        stats.append([gradient_descriptor(dict(model,fn=fn),v)for fn in funcs.values()])
        print(i,flush=True);plant.robot.cache_clear()
    assert np.isfinite(stats).all()and np.max(parity)<1.e-5,parity
    save(out/"gradient.npz",rows=np.array(stats),errors=np.array(parity))
    result(dict(n=SUR_STEP,maximum_gap=np.max(parity).item()))

def audit_surrogate(out):
    jobs=[dict(np.load(dep("p"+str(i))/"gradient.npz"))for i in range(0,SUR_N,SUR_STEP)]
    v=np.concatenate([q["rows"]for q in jobs]);err=np.concatenate([q["errors"]for q in jobs])
    assert v.shape==(SUR_N,4,3)
    rows=[]
    for j,k in enumerate(SUR_NAMES):
        for m,name in enumerate(("task","remaining","trace")):
            q=v[:,j,m]
            rows.append(dict(method=k,metric=name,n=len(q),median=np.median(q),p95=np.quantile(q,.95),
                             maximum=q.max(),above01=int((q>.01).sum())))
    export(out/"gradients.csv",rows)
    result(dict(seed=SUR_SEED,n=SUR_N,methods=SUR_NAMES,parity=err.max(0).tolist(),eps=1.e-7,
           fit=json.loads((dep("fit")/"result.json").read_text())))

def plan():
    verify_graph("dxheadscore",True);verify_graph("dxadvance",True)
    tasks={"fit":Task("mx_dxsurrogate.py",("fit",),files=FIT_SUR_FILES)}
    for i in range(0,SUR_N,SUR_STEP):tasks[f"p{i}"]=Task("mx_dxsurrogate.py",(i,),("fit",))
    tasks["summary"]=Task("mx_dxsurrogate.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="fit":fit_control(out)
    elif k=="summary":audit_surrogate(out)
    else:check_transfer(int(k),out)
