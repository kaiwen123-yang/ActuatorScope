"""Exact adjoint of the new conditional memory kernel at the hold trajectory."""
import numpy as np
from mx_zpdecay import group,DF,KINDS,SEEDS,torch,tensors,design,DIR,label
from zl_tangent import project,rows,pull_projection,cost,tostatic
from zl_path import matrix
from zp_move import ZP_FILES
FAMILIES=("decay","curved")
L_FILES=ZP_FILES+DF+("zq_lift.py",)+tuple(DIR/"zpdecay"/label(k,j)/"done.json"for k in FAMILIES for j in SEEDS)
class Recurrence:
    @torch.no_grad()
    def __init__(self,d,raw,W,reader):
        self.values=[];self.ref=raw["trace"];levels=[]
        dd=dict(tostatic(d),virtual=self.ref[None,None,None],moves=np.zeros((1,1,39,6)))
        for m,s in reader:
            assert m.key in FAMILIES
            h,p,v,u=tensors(design(dd,s),"cpu")
            z=m.memory(m.hist(h.flatten(0,1)),m.seed(p.flatten(0,1))[None].contiguous())[1]
            o=m.orbit(((v[0,0]-m.s0)/m.s1).clamp(-9.,9.),z)[0]
            shift=(m.common(o)*m.err)[0].numpy().astype(float)
            a,b=(1.+m.mask(o)[0].tanh()).chunk(2,-1)
            unit=np.r_[s["signal"],s["mv"]].astype(float)
            D=m.incoming.weight.numpy()/unit
            O=m.outgoing.weight.numpy().astype(float)*s["extra"][:,None]
            V=m.nonlin.weight.numpy()/unit if m.key=="curved"else None
            K=m.kernel(o)[0].numpy().astype(float)
            self.values.append((a.numpy().astype(float),b.numpy().astype(float),D,O,V,K,shift))
            levels.append(project(self.ref+shift))
        self.base=np.mean(levels,0)
        C=rows(self.base);grad=[]
        for a,b,D,O,V,K,e in self.values:
            F=pull_projection(self.ref+e,C)
            z=(F@O)*b
            u=np.einsum("hts,nthe->nshe",K,z.reshape(30,39,8,12)).reshape(30,39,96)
            q=(u*a)@D
            grad.append((q[:,:,:49]+F).reshape(30,-1)@W.reshape(-1,234)+q[:,:,49:].reshape(30,-1))
        self.approx=dict(raw,G=matrix(np.mean(grad,0)),y=np.r_[cost(self.base),raw["y"][-1]])
    def forecast(self,x,u):
        delta=np.concatenate((x-self.ref,u),-1)
        pred=[]
        for a,b,D,O,V,K,e in self.values:
            drive=(delta@D.T)*a
            if V is not None:drive*=1.+.75*np.tanh(delta@V.T)
            y=np.einsum("hts,nshe->nthe",K,drive.reshape(-1,39,8,12)).reshape(-1,39,96)
            pred.append(project(x+e+(y*b)@O.T))
        return np.mean(pred,0)
