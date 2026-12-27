"""Check forty-eight physical-state trials and both clocks with an independent tensor integrator."""
from base39 import *
import torch as t
import servo39 as flow
import teacher39 as teach
from latent_predict38 import setup,tensor
import laws37 as law


def shaft(x,p):
    a,v,q,w=x[:4]
    J,k,b,c,_,_,_,_,_,asy,h,*_=p
    e=(a-q-b*(1+asy)).relu()-(q-a-b*(1-asy)).relu()
    return k*e*(1.+h*t.clamp(1.e4*e*e,max=4.))+c*(v-w)*t.clamp(abs(e)/.0006,max=1.)


def rhs(x,p,u):
    a,v,q,w,i,r,dry,slow=x
    J,_,_,_,mu,r0,_,_,eta,_,_,drag,pole,limit,d,ext,kp,kd,speed,back,gain,band,shape=p
    s=shaft(x,p)
    e=(kp*(r-a)-kd*v)/.60
    e=(e-band).relu()-(-band-e).relu()
    f=t.maximum(-limit,t.minimum(limit,e))
    req=(1.-shape)*f+shape*e/t.sqrt(1.+(e/limit)**2)
    resist=mu*((1.-eta)*dry+eta*slow)*(1.+drag*t.clamp(abs(s),max=2.))
    relax=r0/(1.+100.*w*w)
    return (v,(.60*i-s-.025*v)/.00145,w,(s-.055*w-resist-d*w*abs(w)-ext)/J,
            speed*(req-i)-back*v,gain*pole*(u-r),
            (w-abs(w)*dry)/.014-relax*dry,(w-abs(w)*slow)/.045-.13*relax*slow)


def reference(z,last,cmd):
    p=z[:,None,:,8:].unbind(-1)
    x=z[:,None,:,:8].expand(-1,cmd.size(1),-1,-1).unbind(-1)
    prev=last[:,None,None]
    rows=[]
    for a in cmd.unbind(-1):
        tape=[x]
        for j in range(20):
            u=prev+(a-prev)*(j+1-p[6]).clamp(0.,1.)
            first=rhs(x,p,u)
            mid=tuple(v+.0005*d for v,d in zip(x,first))
            second=rhs(mid,p,u)
            x=tuple(v+.001*d for v,d in zip(x,second))
            tape.append(x)
        pulses=t.stack([v[4]for v in tape],-1)
        torque=t.stack([shaft(v,p)for v in tape],-1)
        def pair(raw):
            return [abs(raw).max(-1).values,t.trapezoid(raw.square(),dim=-1)/20.]
        sample=(1.-abs(t.arange(21)-(20.-p[7])[...,None])).relu()
        received=[(t.stack([v[i]for v in tape],-1)*sample).sum(-1)for i in (0,1,4)]
        rows.append(t.stack([a,*received,x[2],torque[...,-1],x[4],*pair(pulses),*pair(torque)],-1))
        prev=a
    return t.stack(rows,3)


def test():
    setup()
    v,g=(teach.u.data(teach.PILOT,b)for b in (False,True))
    rng=np.random.default_rng(3900198)
    z=np.concatenate([g["target"][:48,-1],g["program"][:48,-1]],1).reshape(8,6,31)
    z[:,:,14]+=.217
    z[:,:,15]+=.307
    z[:,:,0]+=rng.normal(0,.0005,(8,6))
    z[:,:,29]=.018
    z[:,:,30]=.54
    z=tensor(z).requires_grad_(True)
    last=tensor(v["cmd"][:8,-1])
    before=tensor(v["packet"][:8,-1])
    goal=tensor(v["ref"][:8,:5])
    offset=tensor(teach.branch(teach.PILOT)["a"][:8,:4,:5])
    coeff=law.config((law.CONTINUE,)*4,z.device)
    a=flow.branch(z,last,before,goal,offset,coeff)
    assert t.equal(a,flow.dyn.solve(z,last,offset,before,goal,coeff))
    assert t.equal(a[:,:, :,0],a[:,:1,:,0].expand(-1,4,-1,-1))
    w=tensor(rng.normal(size=a.shape))
    (a*w).sum().backward()
    cpu=z.detach().cpu().double().requires_grad_(True)
    ref=reference(cpu,last.double().cpu(),a[...,0].detach().double().cpu())
    (ref*w.cpu()).sum().backward()
    gap=(ref.detach()-a.detach().cpu()).abs().amax((0,1,2,3))
    grad=(cpu.grad-z.grad.cpu()).norm(dim=(0,1))/cpu.grad.norm(dim=(0,1)).clamp_min(1e-8)
    print("outputs",gap.tolist(),"grad",grad.tolist(),flush=True)
    assert (cpu.grad.norm(dim=(0,1))>1.e-6).all()
    assert gap.max()<.0002 and grad.max()<.006
    w[...,7:]=0.
    with t.no_grad():
        # If all candidates supply a constant fixed set of commands, old and new VJP coincide.
        u=tensor(v["open"][:8,:4,:5])
        b=flow.vjp(z,last,u[:,:,None,:].expand(-1,-1,6,-1),w)
        same=flow.dyn.solve(z,last,u,adj=w[...,1:7].contiguous())
        diff=abs(b-same).max().item()
        assert diff==0.
        zero=w.zero_()
        zero[...,0]=1.
        assert not flow.vjp(z,last,a[...,0],zero).count_nonzero()
    write(OUT/"audit/servo_check.json",dict(source=flow.source(),audit=sha(__file__),
        axes=31,states=48,branches=4,horizon=5,output_max_abs_by_signal=gap.tolist(),
        vjp_relative_by_axis=grad.tolist(),old_vjp_gap=diff,device=t.cuda.get_device_name(0)))


if __name__=="__main__":
    test()
