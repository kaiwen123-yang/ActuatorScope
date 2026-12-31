"""Sign simulation-based supervised targets for a single actuator with unknown apparatus and load."""
from we_bank import F,FOLDS,cuda,draw,PRE,GRID,bank,menus,integrate,NOISE,torch,DIR,params,result,Task,dep,export
from pathlib import Path
import numpy as np,os,sys,json
BATCH=128
def test():
    x=params(62909,8);p=PRE[menus()[0][::23]];err=[]
    for steps in (40,80):
        s,state,y=bank(x,p,GRID[[12,14]],steps)
        h,t=integrate(x,steps,p)
        err.extend([float((s-t.transpose(1,2).reshape(s.shape)).abs().max()),float((y-h.transpose(1,2)).abs().max())])
        assert torch.equal(s[:,:,:,6],state[:,:,:,0])and torch.equal(s[:,:,:,7],state[:,:,:,2])
    assert max(err)<1.e-10
    return max(err)
def generate(k,out):
    n=FOLDS[k][1];pinned=[];truth=[];counts=0;diff=[]
    def pack(rows):return {key:np.concatenate([v[key]for v in rows]).astype("f")for key in rows[0]}
    err=test()if k=="fit"else 0.
    for begin in range(0,n,BATCH):
        data,pre,w,eps=draw(k,begin,BATCH)
        signals,x,y=bank(data,pre,GRID,40)
        obs,real,cost=bank(data,pre,w,80)
        sensed=obs+cuda(eps)
        assert signals.shape==(BATCH,8,27,8)and cost.shape==(BATCH,8,4,49,4)
        # Same measurement noise across mechanisms within an apparatus and preparation.
        gap=((sensed-obs).std(2)).abs().max().item()
        assert gap<1.e-11;diff.append(gap)
        pinned.append(dict(settings=data,pre=pre,received=sensed.cpu().numpy(),signals=signals.cpu().numpy(),
                     states=x.cpu().numpy(),hypothesis=y[...,:3].cpu().numpy()))
        truth.append(dict(target=real.cpu().numpy(),metrics=cost[...,:3].cpu().numpy()))
        counts+=BATCH*8*(27+4)*49
    np.savez(out/"input.npz",**pack(pinned));np.savez(out/"labels.npz",**pack(truth))
    result(dict(root=FOLDS[k][0],part=k,n=n,profiles=8,nodes=27,laws=4,calls=counts,gap=err,shared=max(diff),
             memory_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={k:Task("mx_wedata.py",(k,),files=F,gpu=4600)for k in FOLDS}
    q["summary"]=Task("mx_wedata.py",("summary",),tuple(q))
    return q
def close(out):
    a=[json.loads((dep(k)/"result.json").read_text())for k in FOLDS]
    assert len(set(v["root"]for v in a))==3
    export(out/"splits.csv",a);result(dict(n=sum(v["n"]for v in a),calls=sum(v["calls"]for v in a),errors=max(v["gap"]for v in a)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:generate(sys.argv[1],out)
