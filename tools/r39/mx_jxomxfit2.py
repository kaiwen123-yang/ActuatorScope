"""Use finite, explicitly masked scale codes, retaining the original draws and training objective."""
import sys,os,json,dataclasses
from pathlib import Path
import numpy as np
import mx_jxomxfit as parent
from mx_flow import dep,result

def finite_center(x,scales=None):
    if scales is None:
        offset=x.astype(float).mean(0);std=x.astype(float).std(0)
        scales=(offset,np.where(std<1.e-5,0.,std))
    mu,sigma=scales
    raw=np.divide(x-mu,sigma,out=np.zeros_like(x,dtype=float),where=sigma>0.)
    return raw.clip(-8.,8.).astype("f"),scales

def plan():
    return {k:dataclasses.replace(t,script="mx_jxomxfit2.py",files=t.files+("mx_jxomxfit.py",))
        for k,t in parent.plan().items()}

if __name__=="__main__":
    parent.center=finite_center
    cmd=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if cmd=="fit":parent.learn_omx(sys.argv[2],int(sys.argv[3]),out)
    elif cmd=="test":parent.infer_omx(sys.argv[2],out)
    else:
        trials=[json.loads((dep(parent.jx_name(k,s))/"result.json").read_text())for s in parent.OMX_SEEDS for k in parent.OO]
        assert len(set(t["parameters"]for t in trials))==1 and len(trials)==15
        result(dict(methods=parent.OO,frames=9,features=36,batch=parent.OMX_BATCH,trials=trials))
