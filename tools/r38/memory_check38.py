"""Independent state, packet and backward checks for history and forecast continuity."""
import numpy as np
import torch as t
import memory_physics38 as h
from core38 import signed,write
from program_data38 import PILOT,data
from latent_predict38 import tensor,setup


def reference(z,prev,cmd):
    a,v,q,w,i,r,z1,z2=z[...,:8].unbind(-1)
    param=z[...,8:].unbind(-1)
    mass,stiff,gap,damp,dry,release,tx,rx,eta,asym,hard,coup,pole,lim,drag,ext,kp,kd,k,e,ratio,band,mix=param

    def rhs(state,u):
        a,v,q,w,i,r,z1,z2=state
        j=a-q
        g=j-t.clamp(j,-gap*(1.-asym),gap*(1.+asym))
        torque=stiff*g*(1+hard*(1.e4*g.square()).clamp_max(4.))+damp*(g.abs()/.0006).clamp_max(1.)*(v-w)
        req=(kp*(r-a)-kd*v)/.6
        req=req-t.clamp(req,-band,band)
        clipped=t.clamp(req,-lim,lim)
        demand=clipped+mix*(req/t.sqrt(1.+(req/lim)**2)-clipped)
        fric=dry*((1.-eta)*z1+eta*z2)*(1+coup*abs(torque).clamp_max(2.))
        lm=release/(1.+100*w*w)
        return (v,(.60*i-torque-.025*v)/.00145,w,(torque-.055*w-fric-drag*w*abs(w)-ext)/mass,
               k*(demand-i)-e*v,ratio*pole*(u-r),(w-abs(w)*z1)/.014-lm*z1,
               (w-abs(w)*z2)/.045-.13*lm*z2)

    state=(a,v,q,w,i,r,z1,z2)
    previous=prev[:,None]
    for command in cmd.unbind(1):
        u=command[:,None]
        for j in range(20):
            applied=previous+(u-previous)*(j+1-tx).clamp(0.,1.)
            mid=tuple(a+.0005*b for a,b in zip(state,rhs(state,applied)))
            state=tuple(a+.001*b for a,b in zip(state,rhs(mid,applied)))
        previous=u
    return t.stack(state,-1)


def main():
    setup()
    g=data(PILOT,True)
    v=data(PILOT)
    rng=np.random.default_rng(3806601)
    a=np.concatenate([g["target"][:72,-1],g["program"][:72,-1]],1).reshape(12,6,31)
    a[...,14]+=.211
    a[...,15]+=.328
    a[...,29]=.023
    a[...,30]=.47
    a[...,0]+=rng.normal(0,.00035,(12,6))
    z=tensor(a).requires_grad_(True)
    last=tensor(v["cmd"][:12,-1])
    cmd=tensor(v["open"][:12,2,:8])
    q=h.end(z,last,cmd[:,:4])
    weight=tensor(rng.normal(size=q.shape))
    (q*weight).sum().backward()
    b=z.detach().cpu().requires_grad_(True)
    truth=reference(b,last.cpu(),cmd[:,:4].cpu())
    (truth*weight.cpu()).sum().backward()
    gap=abs(q.detach().cpu()-truth.detach()).amax((0,1))
    norms=b.grad.norm(dim=(0,1))
    active=norms>1.e-7
    relative=(b.grad-z.grad.cpu()).norm(dim=(0,1))/norms.clamp_min(1.e-7)
    assert not active[15] and active.sum()==30
    assert gap.max()<1.e-4 and relative.max()<.003
    source=z.detach()
    first=h.forward(source,last,cmd[:,:4])
    resume=t.cat([first[:,:,-1,3:],source[:,:,8:]],2)
    rest=h.forward(resume,cmd[:,3],cmd[:,4:])
    whole=h.forward(source,last,cmd)
    t.testing.assert_close(whole,t.cat([first,rest],2),rtol=0.,atol=0.)
    out=h.physics.solve(source,last,cmd[:,None])[:,0]
    t.testing.assert_close(whole[...,:3],out[...,1:4],rtol=0.,atol=0.)
    t.testing.assert_close(whole[...,5],out[...,4],rtol=0.,atol=0.)
    t.testing.assert_close(whole[...,7],out[...,6],rtol=0.,atol=0.)
    print("checked",list(q.shape),float(gap.max()),float(relative.max()),flush=True)
    write(h.S/"history_check.json",dict(signature={**h.signature(),**signed(__file__)},
        sample_count=12,worlds=6,derivative_ticks=4,packet_ticks=8,
        error_by_state=gap.tolist(),relative_by_coordinate=relative.tolist(),
        active=active.tolist(),split_exact=True,packet_exact=True))


if __name__=="__main__":
    main()
