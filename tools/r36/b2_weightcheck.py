"""ABC2 receipts for private, restartable fits. Does not retrain, select or load future folds."""
from common import *
import b2_model as m,b2_data as d,b2_plant as b,b2_features as f,b2_inverse as v,b2_tangent as g
import torch as t
from concurrent.futures import ThreadPoolExecutor
def check_point(pair):
    mode,s=pair;net=m.frozen(mode,s,"cpu")
    path=m.target(mode,s)
    x=t.load(path,map_location="cpu",weights_only=True)
    check([r[0] for r in x["hist"]]==list(range(128,m.STEPS+1,128)) and np.isfinite(x["hist"]).all(),"logs")
    check(all(t.isfinite(x).all() for x in net.parameters()),"model parameters")
    return dict(name=mode,seed=s,sha=sha(path),steps=x["step"],parameters=sum(x.numel() for x in net.parameters()),
                trainable=sum(x.numel() for x in net.parameters() if x.requires_grad),loss=x["hist"][-1][1])
def check_data(i):
    p=[d.data_path("fit",i),v.path("fit",i),f.path("fit",i),g.path(i)]
    ids=list(map(sha,p))
    for file,expected in zip(p,[d.sig(),[*v.source(),ids[0]],[*f.signature(),ids[0],ids[1]],[*g.sig(),ids[1],ids[0]]]):
        with np.load(file) as z:np.testing.assert_array_equal(z["sig"],expected)
    return ids
def main():
    verify();t.set_num_threads(1)
    with ThreadPoolExecutor(6) as pool:
        entries=list(pool.map(check_data,range(0,b.SPLITS['fit'][1],32)))
    checkpoints=[check_point((mode,seed)) for mode in m.MODES for seed in d.SEEDS]
    digest=hashlib.sha256(json.dumps(entries).encode()).hexdigest()
    report("b2_training",fit_digest=digest,blocks=len(entries),models=checkpoints,
           seeds=d.SEEDS,batch_pairs=m.BATCH,code=m.signature(),training_root=b.SPLITS['fit'][0])
if __name__=="__main__":main()
