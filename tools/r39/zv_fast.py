"""Compute only the 60 needed sensitivities, preserving the original nonlinear trajectories.
The initial time profile, packet prefix and number of physical scenarios are fixed."""
import numpy as np
from zs_basis import full,basis,matrix,PEAK
from zp_move import sim,worlds,scale_for
from zm_live import compress
from zl_tangent import Lift,pull_projection,rows,cost
from zu_search import UF
from zt_input import encode,design
from mx_core import Geometry
from zk_io import state
from zk_solve import make,surface,support,belief
VF=UF+("zv_fast.py","zm_live.py")
BASIS=tuple(np.ascontiguousarray(np.pad(basis(),((0,0),(0,6)))[:,j:j+8])for j in (0,8))
def packet(a,d,nets,device=False):
    m,s=nets.measure(d)if device else belief(d,nets)
    W=make(a,d,m[:6],surface(a,d),m,a.context_table()[5:].copy())
    ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
             diag=np.r_[d["diag"],m[:11],s[:11]])
    # Send a geometry initialization vector rather than sharing a mutable geometry object with the lower loop.
    return W,ctx,support(a,d),a.geom.q0.copy(),a.ref["qr"][25:].copy(),d["meas"][-1,:6]-a.ref["qr"][24]
def section(w,B,central):
    a=sim(w,basis=B,log=central)
    if not central:return a["y"],a["G"]
    v,W=compress(a,w)
    z=a["segments"].reshape(39,5,13,49)
    pk=z[np.arange(39)[:,None],z[:,:,:,0].argmax(1),np.arange(13)]
    return a["y"],a["G"],v,W,pk
def unpack(parts,w,main):
    G=np.ascontiguousarray(np.hstack([q[1]for q in parts])[:,:60])
    b=dict(v=w,y=parts[0][0],G=G)
    if not main:return b
    b["trace"]=parts[0][2]
    W=np.ascontiguousarray(np.concatenate([p[3]for p in parts],2)[:,:,:60])
    peak=parts[0][4][:,:,0]
    J=np.ascontiguousarray(np.concatenate([p[4][:,:,1:]for p in parts],2)[:,:,:60])
    assert abs(b["y"][PEAK]-peak.max(0)).max()<1.e-8
    return b,W,peak,J
def adjoint(model,W):
    # Pull the direct action derivative through the same 60-coordinate basis as the physical term.
    R=rows(model.base);out=[]
    for pre,post,D,O,F,e in model.nets:
        H=pull_projection(model.ref+e,R)
        z=(H@O)*post
        v=np.einsum("hts,nthe->nshe",F,z.reshape(30,39,4,24)).reshape(30,39,96)
        j=(v*pre)@D
        out.append((j[:,:,:49]+H).reshape(30,-1)@W.reshape(-1,60)+j[:,:,49:].reshape(30,-1)@matrix())
    return np.mean(out,0)
def compute(pt,reader,pool=None,accelerated=None):
    v,ctx,past,q0,qr,offset=pt
    cases=worlds(v)
    if pool:
        works=[[pool.submit(section,w,B,i==0)for B in BASIS]for i,w in enumerate(cases)]
    else:works=[[section(w,B,i==0)for B in BASIS]for i,w in enumerate(cases)]
    def take(j):return unpack([t.result()for t in works[j]]if pool else works[j],cases[j],j==0)
    geo=Geometry(q0)
    root,W,pk,J=take(0)
    if accelerated is None:
        lift=Lift(ctx,root["trace"],reader)
        G=adjoint(lift,W)
    else:lift,G=accelerated(ctx,root,W,reader)
    b=[root]+[take(j)for j in (1,2)]
    n=dict(y=np.r_[cost(lift.base),root["y"][-1]],G=G)
    h=np.column_stack((ctx["ports"].reshape(25,-1),ctx["past"]))
    base,g=map(np.stack,zip(*(full(h,past,z["y"],z["G"])for z in b+[n])))
    integrated=root["trace"].copy();integrated[:,30:43]=pk
    jt=W.copy();jt[:,30:43]=J
    x=dict(h=h,aux=ctx["diag"],ref=root["trace"],corrected=lift.base,
          past=past,base=base,response=g,scale=scale_for(root),pkgrad=J,
          q=qr+np.exp(-np.arange(1,40)[:,None]/8.)*offset[None,:],W=jt,integrated=integrated)
    return (v,ctx,past,geo,qr,offset),b,W,lift,n,x
def build(x,frame=False):
    if frame:raise ValueError("the runtime uses the aligned substep variant")
    return encode({k:v[None,None]for k,v in x.items()})
