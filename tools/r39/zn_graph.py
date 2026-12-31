"""Resident posterior, adjoint and response inference for a bounded feedback latency.
Timing excludes first-use graph capture and loading, includes actual feature transfers.
"""
import numpy as np
import torch
from kv_learn import setup,tensors
from mx_zkstate import inputs
from mx_zlfit import design
from zl_tangent import rows,project,pull_projection,tostatic
from zk_io import state
from zk_solve import support,make,surface
from zl_path import matrix
class Fixed:
    def __init__(self,fn,args):
        self.args=[torch.tensor(v,device="cuda")for v in args]
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):fn(*self.args)
            with torch.cuda.graph(self.graph,stream=stream):
                self.out=fn(*self.args)
        torch.cuda.current_stream().wait_stream(stream)
    def __call__(self,args):
        for buf,x in zip(self.args,args,strict=True):
            a=torch.as_tensor(np.ascontiguousarray(x))
            assert a.shape==buf.shape and a.dtype==buf.dtype
            buf.copy_(a,non_blocking=True)
        self.graph.replay()
        return [t.cpu().numpy()for t in self.out]
class Engine:
    def __init__(self,observer,readers):
        setup(49101)
        self.beliefs=[(net.eval().cuda(),s)for net,s in observer]
        self.readers=[(net.eval().cuda(),s)for net,s in readers]
        self.cache={}
        self.D=torch.stack([net.incoming.weight.detach().double()/torch.cat((net.signal,net.mv)).double()
                             for net,s in self.readers])
        self.O=torch.stack([net.outgoing.weight.detach().double()*net.extra[:,None].double()for net,s in self.readers])
        self.K=self.readers[0][0].fir.double()
    def call(self,key,fn,args):
        if key not in self.cache:self.cache[key]=Fixed(fn,args)
        return self.cache[key](args)
    @torch.no_grad()
    def measure(self,d):
        dd={k:v[None,None]for k,v in d.items()if k in ("obs","per","diag","memory")}
        arr=[inputs(dd,s)[0]for net,s in self.beliefs]
        def run(*inputs0):
            q=[net(*(x[j]for x in inputs0))for j,(net,s)in enumerate(self.beliefs)]
            return tuple(torch.stack([x[i]for x in q])for i in (0,1))
        m,s=self.call("belief",run,[np.stack(z).astype("f")for z in zip(*arr)])
        means=[p[0,0]*stats["unit"]+stats["center"]for p,(_,stats) in zip(m,self.beliefs)]
        sig=[p[0,0]*stats["unit"]for p,(_,stats) in zip(s,self.beliefs)]
        return np.mean(means,0).astype(float),np.sqrt(np.mean(np.square(sig),0)+np.var(means,axis=0)).astype(float)
    @torch.no_grad()
    def coefficients(self,d,v):
        dd=tostatic(d);dd.update(virtual=v[None,None,None],moves=np.zeros((1,1,39,6)))
        arr=[design(dd,s)[:2]for _,s in self.readers]
        def evaluate(h,p,x):
            values=[]
            for j,(net,_)in enumerate(self.readers):
                z=net.memory(net.hist(h[j].flatten(0,1)),net.seed(p[j].flatten(0,1))[None].contiguous())[1]
                ctx=net.orbit(((x-net.s0)/net.s1).clamp(-9.,9.)[None],z)[0][0]
                values.append((net.common(ctx)*net.err,1.+net.mask(ctx).tanh()))
            return torch.stack([q[0]for q in values]).double(),torch.stack([q[1]for q in values]).double()
        return self.call("coeff",evaluate,[np.stack(z).astype("f")for z in zip(*arr)]+[v.astype("f")])
    @torch.no_grad()
    def gradients(self,H,mask,W):
        def compute(F,M,B):
            z=(F@self.O[:,None])*M[:,None,:,96:]
            u=torch.einsum("hts,vnthe->vnshe",self.K,z.reshape(-1,30,39,4,24)).flatten(-2)
            j=(u*M[:,None,:,:96])@self.D[:,None]
            val=(j[:,:,:,:49]+F).flatten(2)@B.reshape(-1,234)+j[:,:,:,49:].flatten(2)
            return (val.mean(0),)
        return self.call("gradient",compute,[H,mask,W])[0]
    @torch.no_grad()
    def correct(self,drive,mask):
        def compute(r,M):
            z=(r[None]@self.D.transpose(1,2)[:,None])*M[:,None,:,:96]
            a=torch.einsum("hts,vnshe->vnthe",self.K,z.reshape(len(self.readers),-1,39,4,24)).flatten(-2)
            return ((a*M[:,None,:,96:])@self.O.transpose(1,2)[:,None],)
        return self.call("action"+str(len(drive)),compute,[drive,mask])[0]
class FastLift:
    def __init__(self,ctx,w,engine):
        self.engine=engine;self.ref=w["trace"]
        self.offset,self.mask=engine.coefficients(ctx,self.ref)
        self.base=project(self.offset+self.ref[None]).mean(0)
    def gradients(self,W):
        C=rows(self.base)
        H=np.stack([pull_projection(self.ref+q,C)for q in self.offset])
        return self.engine.gradients(H,self.mask,W)
    def forecast(self,v,u):
        drive=np.concatenate((v-self.ref,u),-1)
        delta=self.engine.correct(drive,self.mask)
        return project(v[None]+self.offset[:,None]+delta).mean(0)
def snapshot(a,obs,cmd,engine):
    d=state(a,obs,cmd);p,s=engine.measure(d)
    co=a.context_table()[5:].copy()
    v=make(a,d,p[:6],surface(a,d),p,co)
    ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
             diag=np.r_[d["diag"],p[:11],s[:11]])
    return v,ctx,support(a,d),a.geom.q0.copy(),a.ref["qr"][25:].copy()
def attach(w,ctx,b,W,engine):
    from zl_tangent import cost
    t=FastLift(ctx,b,engine);G=t.gradients(W)
    return t,dict(b,G=matrix(G),y=np.r_[cost(t.base),b["y"][-1]]),[]
