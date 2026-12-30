"""Seal prefix-only previews, full observer streams and label-only arrays separately."""
from kv_feedback import *
from mx_flow import Task,dep,result,verify_graph
from pathlib import Path
import os,json,sys
NKV=4
def chunks(part):return [part+str(i)for i in range(0,KV_SPLITS[part][1],NKV)]
def collect(part,first,out):
    m=load_control(["fuse"]);a=[];b=[]
    for i in range(first,first+NKV):
        x,y=experiment(part,i,m);a.append(x);b.append(y)
    x=pack(a);y=pack(b)
    assert all(np.isfinite(v).all()for v in (*x.values(),*y.values()))
    # No telemetry after the selection instant in the forecast file.
    save(out/"prefix.npz",virtual=x["preview"].astype("f"),estimated=x["estimated"],moves=x["moves"],
         obs=x["obs"][:,:,0,:25].astype("f"),hidden=x["hidden"][:,:,0,:25].astype("f"),hyp=x["hyp"][:,:,0])
    save(out/"stream.npz",obs=x["obs"].astype("f"),hidden=x["hidden"].astype("f"))
    save(out/"targets.npz",trace=y["measured"].astype("f"),state=y["state"].astype("f"),metrics=y["values"],parent=y["parent"])
    result(dict(part=part,first=first,parents=y["parent"].tolist(),count=NKV,arms=len(KV_ARMS)))
def join():
    data={}
    for part,(seed,n)in KV_SPLITS.items():
        ids=sum([json.loads((dep(k)/"result.json").read_text())["parents"]for k in chunks(part)],[])
        assert len(set(ids))==len(ids)==n and ids==[kvid(part,i)for i in range(n)]
        data[part]=dict(seed=seed,n=n,family=np.bincount(np.array(ids)%4,minlength=4).tolist(),episodes=8*n,
            mechanism_prefix_checks=n,action_prefix_checks=6*n,ten_ms=320*n*8)
    result(dict(groups=data,moves=KV_ARMS,period_ms=50,first_edit_ms=1250))
def plan():
    verify_graph("jxfast",True)
    jobs={k:Task("mx_kvworld.py",(part,int(k[len(part):])),files=KV_SRC)for part in KV_SPLITS for k in chunks(part)}
    jobs["summary"]=Task("mx_kvworld.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":join()
    else:collect(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
