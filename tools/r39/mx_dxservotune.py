"""Equal-budget, closed-loop optimization of the low-level gains. No held-out programs used."""
from dx_servo import *

C_SEED=4018311
C_N=96
C_BLOCK=2
def calibrate_servo(start,out):
    weights=servo_models()
    values=[]
    for i in range(start,start+C_BLOCK):
        cases,z,j=common_task(C_SEED,i,C_DRIVER[i%2],C_MATERIALS[:2])
        for c in cases:
            rows=[]
            for method in MODELS_S:
                rows.append(np.stack([integrate_servo(c,z,j,weights,method,q)for q in SETTINGS]))
            values.append(np.stack(rows))
        plant.robot.cache_clear()
        print(i,len(values),flush=True)
    a=np.stack(values).reshape(C_BLOCK,2,len(MODELS_S),len(SETTINGS),40)
    assert np.isfinite(a).all()
    save(out/"full.npz",v=a)
    result(dict(start=start,parents=C_BLOCK,tests=int(np.prod(a.shape[:-1]))))

def freeze(out):
    data=np.concatenate([np.load(dep(f"p{i}")/"full.npz")["v"]for i in range(0,C_N,C_BLOCK)])
    # No cross-day check inputs or selected actor labels. First minimum in fixed order.
    loss=preference(data).mean(1)
    rows=[];selected={}
    for j,name in enumerate(MODELS_S):
        k=int(loss[:,j].mean(0).argmin())
        selected[name]=dict(index=k,parameters=SETTINGS[k],loss=float(loss[:,j,k].mean()))
        for idx,p in enumerate(SETTINGS):
            a=data[:,:,j,idx].mean((0,1))
            rows.append(dict(method=name,idx=idx,chosen=int(idx==k),**dict(zip(FFIELDS,p)),
                        utility=float(loss[:,j,idx].mean()),force_all_N=a[0],slide_N=a[1],xy_mm=a[2],
                        peak_N=a[4],loss_fraction=a[6],sensor_error_N=a[7],saturation=a[11]))
    export(out/"calibration.csv",rows)
    result(dict(seed=C_SEED,parents=C_N,conditions=2*C_N,programs=C_DRIVER[:2],profiles=C_MATERIALS[:2],
                settings=len(SETTINGS),normalizer=FFIELDS,selected=selected,trials=int(np.prod(data.shape[:-1]))))

def plan():
    verify_graph("dxtouchctl",True)
    jobs={f"p{i}":Task("mx_dxservotune.py",(i,),files=SFILES)for i in range(0,C_N,C_BLOCK)}
    jobs["summary"]=Task("mx_dxservotune.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":freeze(out)
    else:calibrate_servo(int(sys.argv[1]),out)
