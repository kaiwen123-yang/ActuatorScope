"""Seal the causal estimates on the historical observation suite before reopening state labels."""
from wo_live import S,KINDS,Stream,load,data,design,features,torch,np,DIR,verify
from mx_wofit import setup,tensors
from mx_kvest import read_state,features as previous,nid
from kv_feedback import KV_SEEDS
from mx_flow import Task,result,dep
from qx_stats import export
from pathlib import Path
import os,sys,json,time
MODES=(*KINDS,"original","historical")
R=S+("mx_woread.py","mx_kvest.py",DIR/"wopackets/check/done.json",
       *tuple(DIR/"kvest"/nid("hybrid",j)/"done.json"for j in KV_SEEDS))
@torch.no_grad()
def run(k,out):
    setup(65010);d=data("check");x=features(d);gap=0.;timing=[]
    if k=="original":q=x["base"][None]
    elif k=="historical":
        y=[]
        for j in KV_SEEDS:
            m,s=read_state("hybrid",j);args=previous(d,s)[0]
            p=m(*tensors(args,"cpu")).numpy()
            y.append(np.concatenate((p,p[...,:1],x["base"][...,14:20],p[...,7:13]),-1))
        q=np.stack(y)
    else:
        nets=load(k,"cuda");args=tensors(design(x,nets[0][1]))
        q=np.stack([torch.cat([m(*(a[i:i+8]for a in args))for i in range(0,72,8)]).cpu().numpy()for m,s in nets])
        stream=Stream(k)
        for j in (0,7,23,46,61,71):
            i=j,j%2,j%4
            a=time.perf_counter();one=stream.play(*(d[t][i]for t in ("obs","hidden","cmd")))
            timing.append((time.perf_counter()-a)*1000./64)
            gap=max(gap,float(abs(one-q[(slice(None),*i)]).max()))
        assert gap<1.e-4,gap
    assert q.shape[1:]==(72,2,4,64,26)and np.isfinite(q).all()
    np.savez(out/"predicted.npz",y=q)
    result(dict(method=k,n=72,seeds=len(q),gap=gap,mean_ms=float(np.median(timing))if timing else 0.))
def plan():
    q={k:Task("mx_woread.py",(k,),files=R,gpu=4500 if k in KINDS else 0)for k in MODES}
    q["summary"]=Task("mx_woread.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in MODES]
        export(out/"stream.csv",rows);result(dict(n=72,methods=len(MODES),gap=max(a["gap"]for a in rows)))
    else:run(sys.argv[1],out)
