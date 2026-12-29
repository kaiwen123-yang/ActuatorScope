"""Fixed versus individually tuned, all sent references use one-packet delay."""
from mx_dxservotune import *
TEST=4018312
TEST_N=256
TEST_BLOCK=4
VARIATIONS=("default","matched","tuned")
CODES=tuple(f"{k}_{m}"for k in VARIATIONS for m in MODELS_S)
def configuration():
    p=verify(DIR/"dxservotune/summary")
    record=json.loads((p/"result.json").read_text())
    return {k:tuple(v["parameters"])for k,v in record["selected"].items()}

def independent(first,out):
    param=configuration()
    weights=servo_models()
    dense=[]
    count=0
    for i in range(first,first+TEST_BLOCK):
        cases,z,j=common_task(TEST,i,C_DRIVER[i%4],C_MATERIALS)
        for tr in cases:
            for sub in (2,4):
                cache={};v=[]
                for style in VARIATIONS:
                    for kind in MODELS_S:
                        conf=DEFAULT_S if style=="default"else param["static"]if style=="matched"else param[kind]
                        key=(kind,conf)
                        if key not in cache:
                            cache[key]=integrate_servo(tr,z,j,weights,kind,conf,sub)
                            count+=1
                        v.append(cache[key])
                dense.append(np.stack(v))
        plant.robot.cache_clear()
        print(i,len(dense),flush=True)
    a=np.stack(dense).reshape(TEST_BLOCK,3,2,len(CODES),40)
    assert np.isfinite(a).all()
    save(out/"tests.npz",y=a)
    result(dict(first=first,parents=TEST_BLOCK,evaluations=count))

def reduce_servo(out):
    v=np.concatenate([np.load(dep(f"p{i}")/"tests.npz")["y"]for i in range(0,TEST_N,TEST_BLOCK)])
    total=sum(json.loads((dep(f"p{i}")/"result.json").read_text())["evaluations"]for i in range(0,TEST_N,TEST_BLOCK))
    default=comparison(v,CODES,"default_static")
    tuned=comparison(v,CODES,"tuned_static")
    export(out/"performance.csv",default+tuned)
    tests=[]
    comparisons=[("tuned_observer_pair","tuned_"+k)for k in MODELS_S[:-1]]
    comparisons.extend([("matched_observer_pair","matched_"+k)for k in MODELS_S[:-1]])
    comparisons.extend([("tuned_"+k,"default_"+k)for k in MODELS_S])
    for group,a in stratified(v):
        if group not in ("same","drive","surface","both","all"):continue
        for lhs,rhs in comparisons:
            x=a[:,:,:,CODES.index(lhs)];y=a[:,:,:,CODES.index(rhs)]
            for k in (0,1,2,3,4,7,9,-1):
                d=(preference(x)-preference(y))if k==-1 else x[...,k]-y[...,k]
                tests.append((dict(group=group,method=lhs,base=rhs,metric="utility"if k==-1 else NAMES_C[k]),d.mean((1,2))))
    rows=[]
    for z,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        rows.append(dict(**z,n=len(d),difference=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0))))
    export(out/"contrasts.csv",rows)
    result(dict(seed=TEST,n=TEST_N,materials=C_MATERIALS,programs=C_DRIVER,protocols=CODES,
               evaluations=total,conditions=int(np.prod(v.shape[:-1])),shared_results=int(np.prod(v.shape[:-1])-total),
               max_density_gap=float(abs(v[:,:,0,:,1]-v[:,:,1,:,1]).max()),comparisons=len(rows)))

def plan():
    verify_graph("dxservotune",True)
    f=SFILES+("mx_dxservotune.py",DIR/"dxservotune/summary/done.json")
    jobs={f"p{i}":Task("mx_dxservotest.py",(i,),files=f)for i in range(0,TEST_N,TEST_BLOCK)}
    jobs["summary"]=Task("mx_dxservotest.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":reduce_servo(out)
    else:independent(int(k),out)
