"""Same paired rollout training on the new drive library. Only the dataset provider changes."""
import json
from mx_dxshape import *
import dx_fit as base

ALT=("gru_joint","joint","gru","raw")
SEEDS=(40301,40302,40303)
FILES_SHAPE=HIDDEN_FILES+("mx_dxshape.py","dx_belief.py","dx_fit.py",DIR/"dxshape/summary/done.json")

def read_shape(split,name,fields,small=False):
    arrays={}
    for k in (keys_shape(split)[:2]if small else keys_shape(split)):
        f=verify(DIR/"dxshape"/k,False)
        with np.load(f/(name+".npz"))as v:
            for field in fields:arrays.setdefault(field,[]).append(v[field])
    return {k:np.concatenate(v)for k,v in arrays.items()}

def begin_shape(split="train",small=False):
    assert split in ("train","tune")
    x=base.tens(read_shape(split,"packets",base.INPUTS,small))
    target=read_shape(split,"labels",("Y","meta"),small)
    z=target["meta"]
    if split=="train":
        assert np.array_equal(z[::2,:3],z[1::2,:3])
        assert np.all(z[::2,3]==0)and np.all(z[1::2,3]==1)
    return x,base.tens(dict(Y=target["Y"]))["Y"]

def plan():
    verify_graph("dxshape",True)
    jobs={f"w_{k}_{s}":Task("mx_dxshapefit.py",(k,s),files=FILES_SHAPE,gpu=5200)for s in SEEDS for k in ALT}
    jobs["summary"]=Task("mx_dxshapefit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":
        jobs=[json.loads((dep(i)/"result.json").read_text())for i in json.loads(os.environ["MX_DEPS"])]
        assert len(jobs)==12 and all(a["steps"]==base.STEPS for a in jobs)
        result(dict(runs=jobs,methods=ALT,seeds=SEEDS))
    else:
        base.begin=begin_shape
        base.train(k,int(sys.argv[2]),out)
