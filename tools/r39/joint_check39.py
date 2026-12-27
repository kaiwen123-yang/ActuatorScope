"""Counterexamples, causal cuts, exposure and intervention checks for R39."""
from base39 import *
from objective39 import config,one,objective,teach,model
from latent_predict38 import setup
import torch as t


def algebra():
    t.manual_seed(3900200)
    s=t.randn(256,12,5,dtype=t.double)
    s[:40,:,1]=s[:40,:,0]
    s[40:80,:,2:4]=0
    s[80:120,:,3]=1.01*s[80:120,:,1]+.00001*s[80:120,:,3]
    r=t.randn(256,12,1,dtype=t.double)
    g,b=s.transpose(-2,-1)@s,(s.transpose(-2,-1)@r).squeeze(2)
    cond=model.conditioned(g,b)
    schur=cond[:,:5]
    recovered=cond[:,10:15]
    assert (schur>=-1.e-9).all() and (schur<=g.diagonal(dim1=-2,dim2=-1)+1.e-9).all()
    assert not recovered[40:80,2:4].any()
    values=[]
    for j in range(5):
        alt=t.cat([s[:,:,:j],s[:,:,j+1:]],2)
        def residual(a):
            z=r-a*s[:,:,j:j+1]
            beta=t.linalg.solve(alt.transpose(-2,-1)@alt+t.eye(4),alt.transpose(-2,-1)@z)
            return (z-alt@beta).square().sum((1,2))+beta.square().sum((1,2))
        values.append(residual(0)-residual(1))
    err=abs(t.stack(values,1)-recovered).max().item()
    assert err<1.e-9
    return dict(contrasts=recovered.numel(),max_gap=err)


@t.inference_mode()
def check(method):
    net=model.start(method,6101).eval()
    full=one(teach.PILOT,64)
    x,u,y=full[:3]
    end=x.size(1)-8
    raw=net.posterior(x,u,y,True)
    cut=net.posterior(x[:,:end],u[:,:end],y[:,:end],False)
    late=[a.clone()for a in (x,u,y)]
    for v in late:
        v[:,end:]*=-.53
    alt=net.posterior(*late,True)
    errors=[]
    for a,b,c in zip(raw,cut,alt,strict=True):
        t.testing.assert_close(a[:,:-2],c[:,:-2],atol=0.,rtol=0.)
        t.testing.assert_close(a[:,-3],b[:,-1],atol=.0005,rtol=.0001)
        errors.append(float(abs(a[:,-3]-b[:,-1]).max()))
    state=tuple(v[:,-3]for v in raw[:3])
    t.testing.assert_close(state[0].sum(1),t.ones(len(x),device=x.device),atol=3.e-6,rtol=0.)
    offset=full[11].clone()
    offset[:,1]=offset[:,0]
    ref=full[10][:,:20]
    p=net.roll(state,u[:,-9],y[:,-9],ref,offset,config())
    assert t.isfinite(p).all() and (p[:,1]==p[:,0]).all() and (p[:,:,:,0]==p[:,:1,:,0]).all()
    c,logits,_=net.assess(state,p,ref,offset)
    assert not c[:,:2].count_nonzero() and (logits[:,:2]==-30.).all()
    change=offset.clone()
    change[:,:,11:]*=-1.
    path=net.roll(state,u[:,-9],y[:,-9],ref,change,config())
    assert (p[:,:,:,:11]==path[:,:,:,:11]).all()
    if method!="neural":
        assert (p[...,7]>=abs(p[...,6])).all() and (p[...,9]>=abs(p[...,5])).all()
    return dict(method=method,rows=len(x),cut=end,worlds=p.size(2),prefix=11,cut_max=errors)


if __name__=="__main__":
    setup()
    values=[]
    for m in model.METHODS:
        v=check(m)
        values.append(v)
        print(m,v["cut_max"],flush=True)
    out=dict(rows=values,derivation=algebra(),version=signed(__file__,model.__file__))
    print(out["derivation"])
    write(OUT/"audit/joint_check.json",out)
