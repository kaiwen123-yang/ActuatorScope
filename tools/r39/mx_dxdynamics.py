"""Natural prehistories at 700 and 1600ms. Independent train, tune and out-of-law check."""
import json
from dx_latent import *
PARTS={"train":(4016101,2048),"tune":(4016102,160),"check":(4016103,192)}
CELL=16
def chunks(fold):
    return [f"{fold}{i}"for i in range(0,PARTS[fold][1],CELL)]

def numerical(i):
    seed=4016099
    shared=common(seed,i,0);g=shared[0]
    segments,o=obtain(seed,i,"curved",shared)
    d=segments[0][0];co=compile_geo(d)
    s=filter_bank(d,co,g,True)[-1][-1]
    z=s["z"].copy();z[25:31]=.16
    info=current_profile(d,co,g,z,2)
    w=np.random.default_rng([seed,i]).uniform(-1.,1.,4)
    dt=1.e-6
    def forecast(a):
        p=vector(g,z-info["profile"]@(a*w),2,a*w)
        tape=np.vstack([schedule_open(d["u"][:P]),next_law(d,d["changes"][1],.18)[:5]])
        return roll_dynamic(p,co[:P+5],tape,P+1,72)
    y0=forecast(0.)
    plus=forecast(dt);minus=forecast(-dt)
    fd=(plus["Y"]-minus["Y"])/(2.*dt)
    ref=(y0["D"][:,:,67:]-y0["D"][:,:,:67]@info["profile"])@w
    err=np.linalg.norm(fd-ref)/(np.linalg.norm(fd)+1.e-6)
    p=model_vector(g,z,2,True)
    a=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P,72)
    np.testing.assert_allclose(a["obs"],y0["obs"][:P],atol=1.e-11)
    np.testing.assert_allclose(a["H"],y0["H"][:P,:,:67],atol=1.e-10)
    from dx_ratemetrics import simulate_estimate
    actual0=simulate_estimate(d,z,2,True)
    fresh=dynamic_full(d,z,2,np.zeros(4))
    np.testing.assert_allclose(actual0,fresh,atol=1e-10)
    # Joint Schur solution must agree with full regularized least squares.
    F=y0["H"][:P]/TOL[:,None];A=F.reshape(-1,71)
    r=((d["obs"][1:]-y0["obs"][:P])/TOL).ravel()
    b=np.linalg.solve(A.T@A+3.*np.eye(71),A.T@r-3.*np.r_[z,np.zeros(4)])
    check=np.r_[info["step"]-info["profile"]@info["direct"],info["direct"]]
    np.testing.assert_allclose(b,check,atol=1e-8,rtol=1e-7)
    return [float(err),float(abs(b-check).max())]

def generate(folder,first,out):
    seed,n=PARTS[folder]
    data=[];g=TEST_LAWS if folder=="check"else LEARN_LAWS
    for i in range(first,first+CELL):
        h=common(seed,i,0)
        for law in g:data.append(collect(seed,i,law,h,folder!="check"))
        plant.robot.cache_clear()
        if i%4==3:print(folder,i,len(data),flush=True)
    x=pack(data)
    for key,a in x.items():assert np.isfinite(a).all(),key
    if folder!="check":x={k:v.astype("f")for k,v in x.items()}
    save(out/"samples.npz",**x)
    result(dict(first=first,fold=folder,records=len(data),laws=g))

def plan():
    verify_graph("dxshift",True)
    files=DEEPFILES+(DIR/"dxshift/summary/done.json",)
    jobs={f"test{i}":Task("mx_dxdynamics.py",("test",i),files=files)for i in range(0,64,4)}
    gates=tuple(jobs)
    for k in PARTS:
        for i,g in enumerate(chunks(k)):jobs[g]=Task("mx_dxdynamics.py",(k,i*CELL),gates)
    jobs["summary"]=Task("mx_dxdynamics.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":
        records=[json.loads((dep(g)/"result.json").read_text())for g in json.loads(os.environ["MX_DEPS"])]
        vals=np.array([x for v in records if "probe"in v for x in v["probe"]])
        result(dict(folds=PARTS,teacher=LEARN_LAWS,unseen=TEST_LAWS,times=SLOTS,tests=len(vals),
            fd_median=np.median(vals[:,0]),fd_p95=np.quantile(vals[:,0],.95),fd_max=vals[:,0].max(),schur_max=vals[:,1].max(),
            records={q:sum(v["records"]for v in records if v.get("fold")==q)for q in PARTS}))
    elif k=="test":
        i=int(sys.argv[2]);result(dict(first=i,probe=[numerical(j)for j in range(i,i+4)]))
    else:generate(k,int(sys.argv[2]),out)
