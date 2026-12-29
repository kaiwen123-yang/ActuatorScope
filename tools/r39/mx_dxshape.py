"""Paired root split for the second unknown-program study. Check program labels never reach predictors."""
import json
from dx_hidden import *

FOLDS={"train":(4014101,3072),"tune":(4014102,192),"cal":(4014103,192),"check":(4014104,192)}
CH=32
def programs(split,i):
    if split=="check":return EVAL_SHAPES
    if split=="train":
        k=np.random.default_rng([FOLDS[split][0],i,131]).integers(1,3)
        return ("memory",FAMILIES_TRAIN[k])
    return FAMILIES_TRAIN

def keys_shape(split):
    return [f"{split}{j}"for j in range(0,FOLDS[split][1],CH)]

def work(split,first,out):
    seed,n=FOLDS[split]
    inputs=[];labels=[];meta=[]
    for i in range(first,first+CH):
        shared=common(seed,i,i%2)
        options=programs(split,i)
        for j,f in enumerate(options):
            x,y=generate_new(seed,i,f,i%2,shared)
            inputs.append(x);labels.append(y);meta.append((seed,i,i%2,j))
        if split=="check":
            for k,v in inputs[-1].items():np.testing.assert_array_equal(v,inputs[-len(options)][k])
        plant.robot.cache_clear()
        if i%8==7:print(split,i,flush=True)
    a=pack(inputs);y=pack(labels)
    assert all(np.isfinite(v).all()for v in list(a.values())+list(y.values()))
    save(out/"packets.npz",**a)
    save(out/"labels.npz",**y,meta=np.array(meta))
    result(dict(fold=split,first=first,n=len(meta),saturation=int(y["saturated"].sum())))

def plan():
    verify_graph("dxgate",True)
    files=HIDDEN_FILES+(DIR/"dxgate/summary/done.json",)
    jobs={f"test{j}":Task("mx_dxshape.py",("test",j),files=files)for j in range(0,64,8)}
    deps=tuple(jobs)
    for split in FOLDS:
        for j,g in enumerate(keys_shape(split)):
            jobs[g]=Task("mx_dxshape.py",(split,j*CH),deps)
    jobs["summary"]=Task("mx_dxshape.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    kind=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if kind=="test":
        i=int(sys.argv[2])
        v=np.array([hidden_test(4014003,j)for j in range(i,i+8)])
        result(dict(minimum=v.min(),first=i))
    elif kind=="summary":
        d={}
        for k,(seed,n)in FOLDS.items():
            items=[json.loads((dep(g)/"result.json").read_text())for g in keys_shape(k)]
            count=sum(v["n"] for v in items)
            assert count==n*len(programs(k,0))
            d[k]=dict(root=seed,parents=n,records=count,branches=count*8,saturated=sum(v["saturation"]for v in items))
        result(dict(programs=FAMILIES_TRAIN,check=EVAL_SHAPES,tests=64,folds=d))
    else:work(kind,int(sys.argv[2]),out)
