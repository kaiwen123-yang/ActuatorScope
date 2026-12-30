"""Real-time proposal from the learned row orientation. Multiple gain hypotheses are prepared in parallel."""
import time,numpy as np
from contextlib import contextmanager
from jx_angles import read_angle,corrected,unit,norm,ANG_FILES
from jx_project import search
from jx_transfer import featurize,observe_cut
from jx_control import HYPOTHESES,CausalArm
from mx_flow import DIR
import jx_episode

Z_FILES=ANG_FILES+("mx_jxangles.py","jx_tangent.py",DIR/"jxangles/summary/done.json")
Z_ROOT=4020063
Z_SIZE=72
Z_MAIN="memory50"
Z_EDITS={"model":("model",0.,False),"memory50":("memory",.5,False),"memory100":("memory",1.,False),
         "shared50":("shared",.5,False),"direct50":("direct",.5,False),"both":("memory",.5,True)}
def projected(d,model,alpha,weights):
    g=d["slope"]
    if model=="model":return np.zeros_like(g)
    p=corrected({k:v[None]for k,v in d.items()},weights[model],model).mean(0)[0]
    tangent=norm(g)*unit((1.-alpha)*unit(g)+alpha*unit(p))
    err=(tangent-g)/d["column"]
    err[norm(g)[...,0]<=1.e-10]=0.
    assert np.isfinite(err).all()
    return err

def make_bank(origin,ctx,kernel,rate,weights,styles,pool=None):
    virtual=(None,{"fuse":kernel},None,rate)
    def solve(label):
        d,info=featurize(origin,ctx,virtual,label)
        res=[]
        for tag in styles:
            key,a,both=Z_EDITS[tag]
            res.append(search(info,projected(d,key,a,weights),both))
        return np.stack([q[0]for q in res]),np.stack([q[1]for q in res])
    start=time.perf_counter()
    args=range(len(HYPOTHESES))
    table,info=zip(*(map(solve,args)if pool is None else pool.map(solve,args)))
    table=np.stack(table);info=np.stack(info)
    end=time.perf_counter()
    return table,info,end,1000.*(end-start)

class Oriented(CausalArm):
    def predict(self):return super().predict(),observe_cut(self)

@contextmanager
def linked_worker():
    # One stream per process. Restore the sealed baseline even on an exception.
    weights={"memory":read_angle("memory")}
    def solve(packet,kernel,rate,styles,pool=None):
        assert styles==(Z_MAIN,)
        return make_bank(*packet,kernel,rate,weights,styles,pool)
    before=jx_episode.CausalArm,jx_episode.compute_bank
    assert before[0] is CausalArm
    jx_episode.CausalArm,jx_episode.compute_bank=Oriented,solve
    try:yield
    finally:jx_episode.CausalArm,jx_episode.compute_bank=before
