"""Chain the identified plant and state-conditioned response into an action Jacobian.
Rows/columns are SI, except lateral errors (mm) and aggregate command diagnostics (mrad).
"""
import numpy as np
from zk_solve import sim,spline,wave,PEAK,DRY,flags,scale_for
from mx_zlfit import design,torch,tensors,Impulse,models,FL,SEEDS,label
from mx_flow import DIR
FILES=FL+("zl_tangent.py",)
def tostatic(d):
    return {k:v[None,None]for k,v in d.items()if k in ("past","diag","ports")}
def linearize(w):
    # Full-resolution time basis in five groups of eight. The final column is padding.
    B=spline();chunks=[];grads=[]
    for i in range(0,40,8):
        a=sim(w,basis=np.ascontiguousarray(B[:,i:i+8]),log=True)
        z=a["h"];goal=w["args"][4]
        if not i:
            v=wave(z,goal);y=a["y"]
            raw=np.column_stack((z[:,0]-goal[:,3],(z[:,3:5]-goal[:,:2])*1000.,z[:,12:24]))
            raw=raw.reshape(39,50,15)
            extremes=np.column_stack([z[:,0],abs(z[:,12:24])]).reshape(39,50,13)
            top=extremes.argmax(1)
        else:assert abs(y-a["y"]).max()<1.e-9
        j=a["jac"].reshape(39,50,21,48)
        base=j.mean(1)
        second=np.einsum("ntj,ntjk->njk",raw,j[:,:,:15])/(50.*np.maximum(1.e-12,v[:,15:30,None]))
        q=np.r_[0,3:15]
        extremum=j[np.arange(39)[:,None],top,q]
        sign=np.sign(raw[np.arange(39)[:,None],top,q]);sign[:,0]=1.
        chunks.append(np.concatenate((base[:,:15],second,sign[:,:,None]*extremum,base[:,15:]),1))
        grads.append(a["G"])
    assert np.isfinite(chunks).all()
    x=dict(v=w,y=y,G=np.hstack(grads),trace=v,end=a["segments"][:,:,0])
    return x,np.ascontiguousarray(np.concatenate(chunks,2)[:,:,:234])
def project(y):
    # The same three physical bounds as the torch readout in kv_predict.
    z=y.copy()
    z[...,15:30]=np.maximum(y[...,15:30],abs(y[...,:15]))
    z[...,30]=np.maximum(0.,z[...,30])
    z[...,31:43]=np.maximum(z[...,31:43],z[...,18:30])
    return z
def cost(z):
    rms=lambda t:np.sqrt((t*t).mean(-1))
    xy=(z[...,16]**2+z[...,17]**2)
    return np.concatenate([np.stack([rms(z[...,15]),rms(z[...,:21,15]),np.sqrt(xy.mean(-1)),
        np.sqrt(xy[...,:21].mean(-1)),z[...,30].max(-1),z[...,33:,30].max(-1)],axis=-1),
        np.sqrt((z[...,18:30]**2).mean(-2)),z[...,31:43].max(-2)],axis=-1)
def rows(z):
    # Derivatives of the binned objectives wrt the projected means/RMS/peaks.
    m=cost(z);L=np.zeros((30,39,49))
    for k,n in enumerate((39,21,39,21)):
        t=slice(15,16)if k<2 else slice(16,18)
        L[k,:n,t]=z[:n,t]/(max(1.e-12,m[k])*n)
    L[4,np.argmax(z[:,30]),30]=1.
    if m[5]>0:L[5,33+np.argmax(z[33:,30]),30]=1.
    for j in range(12):
        L[6+j,:,18+j]=z[:,18+j]/(39*max(1.e-12,m[6+j]))
        L[18+j,np.argmax(z[:,31+j]),31+j]=1.
    return L
def pull_projection(q,L):
    # Propagate the subgradient through RMS >= |mean| and peak >= RMS.
    v=L.copy()
    v[:,:,30]*=(q[:,30]>0.)
    mask=q[:,31:43]<np.maximum(q[:,18:30],abs(q[:,3:15]))
    v[:,:,18:30]+=v[:,:,31:43]*mask
    v[:,:,31:43]*=~mask
    mask=q[:,15:30]<abs(q[:,:15])
    v[:,:,:15]+=v[:,:,15:30]*mask*np.sign(q[:,:15])
    v[:,:,15:30]*=~mask
    return v
class Lift:
    """Freeze the history and the hold orbit. There is no cross-candidate inference."""
    @torch.no_grad()
    def __init__(self,d,v,nets):
        self.ref=v;self.nets=[];dd=tostatic(d)
        dd.update(virtual=v[None,None,None],moves=np.zeros((1,1,39,6)))
        raw=[]
        for net,s in nets:
            assert net.key in ("tangent","pooled","nodual","noenergy")
            h,p,x,mv=tensors(design(dd,s),"cpu")
            z=net.memory(net.hist(h.flatten(0,1)),net.seed(p.flatten(0,1))[None].contiguous())[1]
            ctx=net.orbit(
                    ((x[0,0]-net.s0)/net.s1).clamp(-9.,9.),z)[0][0]
            offset=(net.common(ctx)*net.err).numpy().astype(float)
            a,b=net.mask(ctx).chunk(2,-1)
            true=lambda t:t.numpy().astype(float)
            before=true(1.+a.tanh());after=true(1.+b.tanh())
            D=true(net.incoming.weight)/np.r_[s["signal"],s["mv"]][None]
            O=true(net.outgoing.weight)*s["extra"][:,None]
            F=true(net.fir)
            self.nets.append((before,after,D,O,F,offset))
            raw.append(project(self.ref+offset))
        self.base=np.mean(raw,0)
    def forecast(self,v,mv):
        # v is virtual trajectory per action, mv is planned correction. No recomputation of history.
        r=np.concatenate((v-self.ref,mv),-1);res=[]
        for before,after,D,O,F,off in self.nets:
            q=(r@D.T)*before
            f=np.einsum("hts,nshe->nthe",F,q.reshape(-1,39,4,24)).reshape(-1,39,96)
            res.append(project(v+off+(f*after)@O.T))
        return np.mean(res,0)
    def gradients(self,W):
        # Adjoint of the time-varying shared response map, then chain the physical sensitivities.
        C=rows(self.base);result=[]
        for before,after,D,O,F,off in self.nets:
            H=pull_projection(self.ref+off,C)
            z=(H@O)*after
            u=np.einsum("hts,nthe->nshe",F,z.reshape(-1,39,4,24)).reshape(-1,39,96)
            j=(u*before)@D;j[:,:,:49]+=H
            d=j[:,:,:49].reshape(30,-1)@W.reshape(-1,234)+j[:,:,49:].reshape(30,234)
            result.append(d)
        return np.mean(result,0),np.stack(result)
    def validate(self,d,w,N,step=1.e-7):
        m=np.zeros((3,39,6));u=np.random.default_rng(49311).normal(size=(39,6))
        m[1]=step*u;m[2]=-m[1]
        v=np.stack([wave(sim(w,move,log=True)["h"],w["args"][4])for move in m])
        fit=self.forecast(v,m)
        yp=[]
        for net,s in N:
            dd=tostatic(d);dd.update(virtual=v[None,None],moves=m[None])
            with torch.no_grad():
                value=net(*tensors(design(dd,s),"cpu")).numpy()[0,0]
                assert value.shape==fit.shape
                yp.append(value)
        ref=np.mean(yp,0)
        return float(abs(fit-ref).max()),(cost(fit)[1]-cost(fit)[2])/(2*step),u.ravel()
