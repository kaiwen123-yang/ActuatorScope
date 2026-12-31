"""Recover a telemetry-only input stream from the legacy fitting and observer development records.
The current command is already committed before this interval. No other target field is exported."""
from mx_flow import DIR,Task,result,verify,dep
from kv_feedback import KV_SPLITS,kvid,KV_SRC
from mx_kvworld import chunks
from dx_contact import targets,MSEC
from qx_stats import export
import numpy as np,os,sys,json
from pathlib import Path
S=KV_SRC+("mx_kvworld.py","mx_wopackets.py","kv_learn.py","dx_contact.py",DIR/"kvworld/summary/done.json")
def request():
    f=targets(np.arange(MSEC),np.zeros(3),1)[:,3].reshape(64,50)
    return np.stack((f[:,0],f.mean(1)-f[:,0]),-1)
def load(k):
    return [verify(DIR/"kvworld"/t)for t in chunks(k)]
def labels(k):
    Y=[]
    r=request().sum(1)
    for p in load(k):
        with np.load(p/"targets.npz")as f:
            a=f["state"];x=f["trace"][...,np.r_[0,3:15]]
            b=x.reshape(*a.shape[:4],5,13).mean(-2)
            b[...,0]+=r
            Y.append(np.concatenate((a,b),-1))
    return np.concatenate(Y)
def data(k):
    with np.load(verify(DIR/"wopackets"/k)/"legal.npz")as f:return dict(f)
def prepare(k,out):
    vals=[];gap=0.;parents=[]
    for p in load(k):
        with np.load(p/"stream.npz")as x,np.load(p/"targets.npz")as y:
            a=x["obs"];h=x["hidden"]
            wire=y["trace"][...,43:49].reshape(*a.shape[:4],5,6)
            # Each command is a zero-order hold. Only the first copy is ever used as a feature.
            gap=max(gap,float(abs(wire-wire[...,:1,:]).max()))
            u=wire[...,0,:]
            for v in (a,h,u):
                assert np.array_equal(v[:,:,:,:25],np.broadcast_to(v[:,:,:1,:25],v[:,:,:,:25].shape))
                np.testing.assert_array_equal(v[:,0,:,:20],v[:,1,:,:20])
            vals.append((a,h,u));parents.extend(y["parent"].tolist())
    assert parents==[kvid(k,j)for j in range(KV_SPLITS[k][1])]and gap==0.
    raw,memory,cmd=map(np.concatenate,zip(*vals))
    assert all(np.isfinite(z).all()for z in (raw,memory,cmd))
    np.savez(out/"legal.npz",obs=raw,hidden=memory,cmd=cmd)
    result(dict(group=k,n=len(parents),commands=int(np.prod(cmd.shape[:-1])),gap=gap))
def plan():
    q={k:Task("mx_wopackets.py",(k,),files=S+tuple(DIR/"kvworld"/t/"done.json"for t in chunks(k)))for k in KV_SPLITS}
    q["summary"]=Task("mx_wopackets.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k!="summary":prepare(k,out)
    else:
        v=[json.loads((dep(k)/"result.json").read_text())for k in KV_SPLITS]
        export(out/"observations.csv",v)
        result(dict(n=sum(t["n"]for t in v),packets=sum(t["commands"]for t in v)))
