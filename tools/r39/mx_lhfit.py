"""Two disjoint sources: KV random paired branch training and LH policy-conditioned candidates."""
from lh_delta import *
from mx_flow import Task,dep,verify_graph,result
from pathlib import Path
import os,sys
STEPS=1536
def pool(part,label=False):
    from mx_lhpool import chunks
    items=[]
    for job in chunks(part):
        p=verify(DIR/"lhpool"/job,False)
        with np.load(p/("truth.npz"if label else"legal.npz"))as v:items.append(dict(v))
    q={k:np.concatenate([v[k]for v in items])for k in items[0]}
    if label:return q["trace"][:,None,:,20:,:43],q["y"][:,None,:,FIELDS]
    d=frame(q["obs"],q["hidden"],q["hyp"],np.roll(q["past"],-1,-1),q["prior"],q["trace"])
    return {k:v[:,None]for k,v in d.items()}
def fit(key,seed,out,data=kv):
    d=data("fit");z,y=data("fit",True)
    net,s,loss,gap,unchanged=train_delta(key,seed,d,z,y,STEPS)
    torch.save(net.state_dict(),out/"state.pt");save(out/"stats.npz",**s);save(out/"loss.npz",v=loss)
    result(dict(key=key,seed=seed,parents=len(y),steps=STEPS,zero=gap,permutation=unchanged,tail=float(loss[-60:,0].mean()),
           declared=sum(v.numel()for v in net.parameters())))
def task(k,s):return f"{k}_{s}"
def close():
    rows=[json.loads((dep(task(k,s))/"result.json").read_text())for k in VERSIONS for s in SEEDS]
    assert len(set(q["declared"]for q in rows))==1
    result(dict(fits=rows,count=len(rows)))
def graph(script,files):
    tasks={task(k,s):Task(script,("fit",k,s),files=files,gpu=3600)for s in SEEDS for k in VERSIONS}
    tasks["summary"]=Task(script,("summary",),tuple(tasks))
    return tasks
def plan():
    verify_graph("kvworld",True)
    return graph("mx_lhfit.py",FILES)
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:fit(sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
