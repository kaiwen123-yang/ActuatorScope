"""Matched-seed retraining for six constrained variants."""
from mx_tdfit import (SEEDS,STEPS,BATCH,MOVES,CONFIG,DIR,TOP,Task,verify,dep,result,setup,torch,np,Path,
                      os,sys,json,export,chunk,FIT,dataset,train,key)
from mx_yadirect import bound
from tk_order import Closed,MODES
from td_unit import causal
from td_twin import order,tensor
from td_data import stats
FITFN=bound(train,Twin=Closed)
KF=CONFIG+("tk_order.py","mx_tkfit.py","mx_yadirect.py","mx_tdcheck.py","td_unit.py",
           DIR/"tdcheck/cal/done.json",TOP/"experiments/r39/tk_model.md")
def paths(k):return [DIR/"tkfit"/key(k,s)for s in SEEDS]
def models(k,dev="cpu"):
    out=[]
    for path in paths(k):
        d=verify(path)
        with np.load(d/"stats.npz")as f:m=Closed(k,dict(f))
        m.load_state_dict(torch.load(d/"net.pt",map_location="cpu",weights_only=True))
        out.append(m.to(dev).eval().requires_grad_(False))
    return out
def plan():
    f=KF+tuple(DIR/"tdteach"/chunk(j)/"done.json"for j in range(len(FIT)))
    q={key(k,s):Task("mx_tkfit.py",(k,s),files=f,gpu=9200)for s in SEEDS for k in MODES}
    q["summary"]=Task("mx_tkfit.py",("summary",),tuple(q),files=(DIR/"tdfit/summary/done.json",))
    return q
def smoke(n=5):
    setup(84101);data=dataset(range(n));scale=stats(data)
    x=tensor(data,"cpu");d={k:order(v)for k,v in x.items()if k!="wire"}
    u=order(x["wire"][:,None].expand(-1,2,-1,-1))
    for k in MODES:
        net=Closed(k,scale).eval()
        print(k,causal(net,d,u))
    for k in ("cone","dispersion","fixed_mean"):print(k,FITFN(k,84101,data,None,10)["loss"])
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        import csv
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for s in SEEDS for k in MODES]
        prev=verify(DIR/"tdfit/summary")
        with (prev/"training.csv").open()as f:old={int(x["seed"]):x["order"]for x in csv.DictReader(f)}
        assert all(z["order"]==old[z["seed"]]and z["steps"]==STEPS for z in rows)
        export(out/"training.csv",rows)
        result(dict(n=len(rows),steps=sum(q["steps"]for q in rows),matched=True))
    else:result(FITFN(sys.argv[1],int(sys.argv[2]),dataset(range(len(FIT))),out))
