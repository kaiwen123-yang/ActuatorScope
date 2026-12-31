"""Read 144 existing signed nodes from zkcone2. No simulation rerun."""
import sys,json,os
from pathlib import Path
import numpy as np
from mx_flow import DIR,Task,digest,verify,result
from qx_stats import export
from dx_contactctl import joint_contact
from mx_qymenu import GRID,name
import mx_zkcone as cone
def nodes():return [name(r,i)for r,i in GRID if i%2==0]
def inputs():
    d=DIR/"zkcone2"
    for k in nodes():
        for t in (k,"act"+k):
            p=d/t
            verify(p)
            j=json.loads((p/"done.json").read_text())
            if t!=k:assert j["deps"]=={k:digest(d/k/"done.json")}
            yield p/"done.json"
def plan():
    return {"results":Task("mx_zkconesum.py",files=tuple(inputs())+("mx_zkcone.py","mx_zkcone2.py","qx_stats.py"))}
def grade(out):
    cone.json=json
    cone.dep=lambda k:verify(DIR/"zkcone2"/k)
    cone.grade(out)
    y=np.concatenate([np.load(cone.dep("act"+k)/"truth.npz")["y"]for k in nodes()])
    assert y.shape==(144,2,len(cone.KEYS),40)
    f=joint_contact(y,y[:,:,:1])
    rows=[];cases=[]
    for j,k in enumerate(cone.KEYS):
        t=y[:,:,j];b=y[:,:,0];d=t-b
        a=(d[:, :,16:]>1.e-7).any(1)
        for ch in range(24):
            z=a[:,ch]
            rows.append(dict(mode=k,index=ch,n=len(a),failed=int(z.sum()),single=int((z&(a.sum(1)==1)).sum())))
        ok=f["joint"][:,:,j].all(1)
        for i in np.flatnonzero(ok):
            cases.append(dict(root=GRID[i][0],idx=GRID[i][1],mode=k,min_gain_N=-d[i,:,1].max(),large=int(-d[i,:,1].max()>.01)))
    export(out/"channels.csv",rows);export(out/"success.csv",cases)
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
