"""Post-hoc replay of numerically sensitive groups. Store no replacement labels."""
import csv
import numpy as np
import p19_bench as b
import p19_reference as r
from p19_inputs import paths
from p19_quality import flags


def extended(e,d,steps):
    # Same physical ABI as the validated 8/16/32/64-step kernel, with a finer inner clock.
    b.require(steps in (128,256,512),"unsupported reference step")
    n=len(d["u"])
    def run(initial,u,gain,ext):
        _,k,t=u.shape
        x=[np.ascontiguousarray(a,np.float64) for a in
           (initial,d["params"],d["mech"],ext,u,gain)]
        b.require([a.shape for a in x]==[(n,19),(n,16),(n,4),(n,t),(n,k,t),(n,k)],"unsafe shape")
        b.require(np.isin(x[1][:,7],[1,2,3,4]).all(),"FIFO")
        b.require(not np.any((x[1][:,8]==2)&(x[1][:,9]==1)),"reserved family")
        trace=np.empty((n,k,t,6))
        end=np.empty((n,k,19))
        aux=np.empty((n,k,t,5))
        e.axis19(n,t,k,steps,*(a.ctypes.data for a in [*x,trace,end,aux]))
        b.require(np.isfinite(trace).all() and np.isfinite(end).all(),"divergent")
        return end,trace,aux
    cut,h,history_aux=run(b.initial(d["u"]),d["u"][:,None],np.zeros((n,1)),d["external"][:,:240])
    end,y,a=run(cut[:,0],d["plan"],d["gain"],d["external"][:,240:])
    return dict(y=y,cut=cut[:,0],terminal=end,h=h[:,0],mean_shaft=a[...,0],
                flags=a[...,2:].astype(np.uint8),history_flags=history_aux[:,0,:,2:].astype(np.uint8))


def audit(root,output):
    from scipy.io import loadmat
    selected=[]
    for name,first in b.jobs():
        folder,_=paths(root,name,first)
        z=loadmat(folder/"quality.mat")
        pick=z["refine64"].ravel().astype(bool)
        if np.any(pick):
            selected.append({k:x[pick] for k,x in b.batch(name,first).items()})
            selected[-1]["split"]=np.repeat(name,pick.sum())
    flat={k:np.concatenate([d[k] for d in selected]) for k in selected[0]}
    e=r.build(root,True)
    prior=b.simulate(e,flat,64)
    reports={}
    for step in (128,256,512):
        new=extended(e,flat,step)
        diff=r.sensitivity(flat,prior,new)
        reports[step]=diff
        print(step,len(flat["u"]),int(flags(diff).sum()),float(diff["dq"].max()),
              float(diff["di"].max()),float(diff["dtau"].max()),int(diff["changed"].sum()))
        prior=new
    rows=[]
    for i,key in enumerate(flat["key"]):
        for j in range(7):
            row=dict(split=flat["split"][i],parent=key[1],history=key[2],drive=key[3],action=j)
            for step,h in reports.items():
                for k in ("dq","di","dtau"):
                    row[f"{k}_{step}"]=format(h[k][i,j],".10g")
                row[f"changed_{step}"]=int(h["changed"][i])
                row[f"regret_{step}"]=format(h["regret"][i],".10g")
            rows.append(row)
    with output.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=b.Path,default=b.DEFAULT)
    cli.add_argument("--output",type=b.Path,default=b.OUT/"p19_refinement.csv")
    args=cli.parse_args()
    audit(args.root,args.output)
