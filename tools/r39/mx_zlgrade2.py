"""Preserve every parent in the model tensor; primary generator returns no auxiliary tuple."""
from pathlib import Path
import os,sys,numpy as np,dataclasses
import mx_zlgrade as g
@g.torch.no_grad()
def forecast(nets,d,dev="cuda"):
    values=[]
    for net,s in nets:
        z=net(*g.tensors(g.design(d,s),dev)).cpu().numpy()
        assert z.shape==d["virtual"].shape
        values.append(z)
    return np.mean(values,axis=0)
def plan():
    return {k:dataclasses.replace(t,script="mx_zlgrade2.py",files=t.files+("mx_zlgrade.py",))
            for k,t in g.plan().items()}
if __name__=="__main__":
    g.forecast=forecast
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="grade":g.score(out)
    else:g.infer(k,out)
