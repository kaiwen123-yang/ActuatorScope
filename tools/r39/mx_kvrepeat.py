"""Require replication on the same parent across the two hidden futures and all three seeds."""
from mx_kvmatch import K_SIZE,LINKS,NAMES,K_ROOT
from mx_flow import Task,DIR,verify,verify_graph,result
from dx_contactctl import joint_contact
from base39 import export
from pathlib import Path
import os,numpy as np

def plan():
    verify_graph("kvmatched",True)
    files=("mx_kvmatch.py","mx_kvmatched.py","dx_contactctl.py","base39.py",DIR/"kvmatched/summary/done.json")
    return dict(summary=Task("mx_kvrepeat.py",("summary",),files=files+tuple(DIR/f"kvmatch/t{i}/done.json"for i in range(K_SIZE))))
def summarize(out):
    y=np.stack([np.load(verify(DIR/f"kvmatch/t{i}")/"t.npz")["y"]for i in range(K_SIZE)])
    rows=[];scores=[]
    for g,ix in (("all",np.arange(K_SIZE)),("unseen",np.arange(K_SIZE)[np.arange(K_SIZE)%4>=2])):
        z=y[ix]
        for j,key in enumerate(NAMES):
            a=z[:,:,:,:,j]
            scores.append(dict(group=g,method=key,n=len(ix),instant_N=a[...,40].mean(),full_N=a[...,0].mean(),
                slide_N=a[...,1].mean(),xy_mm=a[...,3].mean(),peak_N=a[...,4].mean()))
        for j,r in LINKS:
            a=z[:,:,:,:,j,:40];ref=z[:,:,:,:,r,:40]
            flags=joint_contact(a,ref)
            for name,v in (("force",flags["force"]),("task",flags["task"]),("joint",flags["joint"]),
                       ("large",flags["joint"]&((a-ref)[...,1]<-.01))):
                w=v.all(2)
                rows.append(dict(group=g,method=NAMES[j],reference=NAMES[r],metric=name,n=len(w),
                    any=int(w.any((1,2)).sum()),both_in_one_seed=int(w.all(1).any(1).sum()),
                    all_seeds_one_future=int(w.all(2).any(1).sum()),both_all_seeds=int(w.all((1,2)).sum())))
    export(out/"repeat.csv",rows);export(out/"means.csv",scores)
    result(dict(seed=K_ROOT,n=len(y),pairs=len(LINKS),seeds=3,noise=2,densities=2))
if __name__=="__main__":summarize(Path(os.environ["MX_OUT"]))
