"""Eight matched recurrent methods and a three-tap mechanistic linear control."""
from dx_octfit import *

def name_oct(method,seed):return method+"_"+str(seed)
def plan():
    verify_graph("dxoctet",True)
    jobs={name_oct(k,s):Task("mx_dxoctfit.py",(k,s),files=OF_FILES,gpu=4600)for s in OCT_SEEDS for k in OCT_KIND}
    jobs[OCT_LIN]=Task("mx_dxoctfit.py",(OCT_LIN,),files=OF_FILES,gpu=2300)
    jobs["summary"]=Task("mx_dxoctfit.py",("summary",),tuple(jobs))
    return jobs

def finish_training():
    training=[json.loads((dep(name_oct(k,s))/"result.json").read_text())for s in OCT_SEEDS for k in OCT_KIND]
    assert len(set(x["params"]for x in training))==1
    assert all(t["updates"]==3072 and t["parents"]==1024 and t["parents_per_step"]==20 for t in training)
    result(dict(fits=training,regression=json.loads((dep(OCT_LIN)/"result.json").read_text()),
        training_order="random octet, all eight histories included",seeds=OCT_SEEDS,
        max_prefix=max(t["prefix"]for t in training),max_packet=np.max([t["packet"]for t in training],0).tolist()))

if __name__=="__main__":
    name=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if name=="summary":finish_training()
    elif name==OCT_LIN:oct_ridge(out)
    else:learn_oct(name,int(sys.argv[2]),out)
