"""Fit a low-order, differentiable response of the B feedback law for C.
Ground-truth F is a label in simulation. Online it is replaced by candidate-specific virtual contact.
"""
from dx_bstream import *
from dx_future import *
FIT_SUR_FILES=FUT_FILES+BS_C_FILES+("mx_dxbstream.py","dx_surrogate.py",DIR/"dxheadscore/summary/done.json")
SUR_NAMES=("static","virtual","level","effects")
SUR_WINDOWS=("point","command","drive_command","external_command")
SUB_FIELDS=("intercept","static","contact","lag_static","lag_contact")

def sur_inputs(static,force):
    assert static.shape==force.shape and static.shape[-1]==34
    lag=lambda a:np.concatenate([a[...,:1],a[...,:-1]],axis=-1)
    return np.stack((np.ones_like(force),static,force,lag(static),lag(force)),-1)

@torch.no_grad()
def surface_examples(part):
    # Fit and check on the same histories as DX70. No weight is chosen using the check data.
    old,y,meta=collect_bs(part)
    motion=old["base"][...,4].astype(float)
    sensor=old["base"][...,0].astype(float)
    net=head_path("frozen","interaction",BS_SEED[0])
    x=torch.from_numpy(old["X"])
    r=torch.cat([net(p)for p in x.split(16,dim=0)]).numpy().astype(float)
    instant=due_bs(motion,r,.2)
    intended=sensor+slow_lp(instant-sensor)
    static=np.concatenate([branches_b(name)["static"][...,0]for name in fa_parts(part)]).astype(float)
    features=sur_inputs(static[...,20:54],y[...,20:54].astype(float))
    return features,intended[...,20:54]

def sur_views(z):
    # z is parent x eight cells x packet x coordinate.
    matrix=z.reshape(len(z),8,-1)
    diffs=(correction_contrasts()@matrix).reshape(len(z),16,34,-1)
    return (z,diffs[:,8:12],diffs[:,12:14],diffs[:,14:16])

def infer_coefficients(train):
    x,y=train
    q=sur_views(np.concatenate([x,y[...,None]],axis=-1))
    moments=[a.reshape(-1,6).T@a.reshape(-1,6)/(a.size//6)for a in q]
    fits=dict(static=np.array([0.,1.,0.,0.,0.]),virtual=np.array([0.,0.,1.,0.,0.]))
    gaps=[]
    for k,weights in (("level",(1.,0.,0.,0.)),("effects",(1.,2.,6.,6.))):
        matrix=sum(w*m for w,m in zip(weights,moments))
        a=matrix[:5,:5]+1.e-5*np.eye(5);b=matrix[:5,5]
        fits[k]=np.linalg.solve(a,b)
        gaps.append(float(abs(a@fits[k]-b).max()))
    assert max(gaps)<1.e-10
    return fits

def fit_report(fits,check,out):
    x,y=check;rows=[];tests=[];values={}
    for key,coef in fits.items():
        res=sur_views((x@coef-y)[...,None])
        estimates=np.stack([np.sqrt(np.mean(v*v,axis=(1,2,3)))for v in res],-1)
        rows.append(dict(method=key,n=len(y),**dict(zip(SUB_FIELDS,coef)),**dict(zip(SUR_WINDOWS,estimates.mean(0)))))
        values[key]=estimates
    pairs=[]
    for k in SUR_NAMES[:-1]:
        for j,m in enumerate(SUR_WINDOWS):
            q=values["effects"][:,j]-values[k][:,j]
            h=student.ppf(1.-.025/12,len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
            pairs.append(dict(method="effects",reference=k,metric=m,n=len(q),delta=q.mean(),lo=q.mean()-h,
                            hi=q.mean()+h,lower=int((q<0).sum())))
    export(out/"surrogate.csv",rows)
    export(out/"pairs.csv",pairs)

def controller_source(params):
    # The existing model already carries derivatives from the previously issued command.
    s=horizon_source(20)
    def change(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    coeff=",".join(format(float(v),".17g")for v in params)
    change("    double carry[6]={};","""    double carry[6]={};
    const double cw[5]={"""+coeff+"""};
    double old_static=0.,old_force=0.;
    alignas(64) double dstat0[48]={},dcontact0[48]={};""")
    change("        const double estimated=product(Jmeas,error)/den;","""        const double stat=product(Jmeas,error)/den;
        const Empirical present=applied_force(r,state,env);
        const double estimated=cw[0]+cw[1]*stat+cw[2]*present.f+
             cw[3]*(n?old_static:stat)+cw[4]*(n?old_force:present.f);
        old_static=stat;old_force=present.f;""")
    change("2.*estimated*Jmeas[s]","2.*stat*Jmeas[s]")
    change("                dI[l]=keep*dI[l]+slope*y;","""                double df=0.;
                for(int j=0;j<6;++j)df+=present.g[j]*v.x[12+j][l]+present.gw[j]*v.x[18+j][l];
                const double dem=cw[1]*y+cw[2]*df+cw[3]*(n?dstat0[l]:y)+cw[4]*(n?dcontact0[l]:df);
                dstat0[l]=y;dcontact0[l]=df;
                dI[l]=keep*dI[l]+slope*dem;""")
    return s

@lru_cache(None)
def new_kernel(params):
    source=controller_source(params)
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    p=root/("causal"+hashlib.sha256((source+str(flags)).encode()).hexdigest()[:22]+".so")
    with (root/"build.lock").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not p.exists():
            tmp=p.with_suffix(".tmp"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=source,text=True,check=True)
            tmp.replace(p)
    fn=ct.CDLL(str(p)).touchsolve
    fn.argtypes=[DBL]*9+[ct.c_double,ct.c_int,ct.c_int]+[DBL]*4
    fn.restype=ct.c_int
    return fn
