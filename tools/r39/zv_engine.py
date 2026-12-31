"""Resident measured-state posterior and projected adjoint, with a second graph for the learned local map."""
import numpy as np
from kv_learn import torch
from zn_graph import Engine,FastLift
from zl_tangent import rows,pull_projection
from zs_basis import matrix
from zv_fast import build,design,VF
EF=VF+("zv_engine.py","zn_graph.py")
class Resident(Engine):
    def __init__(self,posterior,readers,map_models=None):
        super().__init__(posterior,readers)
        self.U=torch.tensor(matrix(),device="cuda",dtype=torch.double)
        self.local=[]if map_models is None else [(a.cuda().eval(),s)for a,s in map_models]
    @torch.no_grad()
    def pull60(self,H,mask,W):
        def run(F,M,B):
            z=(F@self.O[:,None])*M[:,None,:,96:]
            t=torch.einsum("hts,vnthe->vnshe",self.K,z.reshape(-1,30,39,4,24)).flatten(-2)
            j=(t*M[:,None,:,:96])@self.D[:,None]
            v=(j[:,:,:,:49]+F).flatten(2)@B.reshape(-1,60)+j[:,:,:,49:].flatten(2)@self.U
            return (v.mean(0),)
        return self.call("grad60",run,[H,mask,W])[0]
    @torch.no_grad()
    def estimate(self,x):
        inputs=design(build(x),self.local[0][1])
        def forward(*args):
            r=[m(*args)for m,s in self.local]
            G=torch.stack([z[2]for z in r])
            return G.mean(0)[0,0],torch.stack([z[3]for z in r]).mean(0)[0,0],torch.stack([z[4]for z in r]).mean(0)[0,0]
        G,sd,P=self.call("risk60",forward,[z.astype("f")for z in inputs])
        assert np.isfinite(G).all()and np.isfinite(sd).all()and abs(P.sum(-1)-1.).max()<1.e-5
        return dict(G=G.astype(float),sd=sd,prob=P)
def lift60(ctx,b,W,engine):
    lift=FastLift(ctx,b,engine)
    R=rows(lift.base);H=np.stack([pull_projection(lift.ref+e,R)for e in lift.offset])
    return lift,engine.pull60(H,lift.mask,W)
