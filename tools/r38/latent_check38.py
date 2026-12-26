"""Check the reduced integrator using tensor arithmetic, NumPy control and actual sub-steps."""
import time
import numpy as np
import torch as t
from core38 import SRC,checked,write,load,sha,signed
from latent_data38 import N
import latent_mechanics38 as dyn
import laws37
from base37 import UNIT


def reference(z,previous,actions):
    def mesh(x,b):
        a,v,q,w=x[:4]
        k,clear,c,asy,hard=b[1],b[2],b[3],b[9],b[10]
        gap=a-q
        e=gap-t.maximum(-clear*(1-asy),t.minimum(gap,clear*(1+asy)))
        return k*e*(1+hard*(1.e4*e**2).clamp_max(4))+c*(e.abs()/.0006).clamp_max(1)*(v-w)
    def derivative(x,b,u):
        a,v,q,w,i,r,fast,slow=x
        j,_,_,_,f,l,_,_,eta,_,_,coupling,pole,limit,drag,ext=b
        torque=mesh(x,b)
        dry=f*((1-eta)*fast+eta*slow)*(1+coupling*abs(torque).clamp_max(2))
        cmd=t.clamp((22*(r-a)-.17*v)/.6,-limit,limit)
        rate=l/(1+100*w*w)
        return (v,(.6*i-torque-.025*v)/.00145,w,(torque-.055*w-dry-drag*w*abs(w)-ext)/j,
            800*(cmd-i)-12*v,pole*(u-r),(w-abs(w)*fast)/.014-rate*fast,(w-abs(w)*slow)/.045-.13*rate*slow)
    b=z[:,None,:,8:].unbind(-1)
    s=z[:,None,:,:8].expand(-1,actions.shape[1],-1,-1).unbind(-1)
    prev=previous[:,None,None]
    data=[]
    for j in range(actions.shape[-1]):
        command=actions[:,:,j,None]
        tape=[s]
        for m in range(20):
            u=prev+(command-prev)*(m+1-b[6]).clip(0,1)
            first=derivative(s,b,u)
            mid=tuple(a+.0005*f for a,f in zip(s,first))
            second=derivative(mid,b,u)
            s=tuple(a+.001*f for a,f in zip(s,second))
            tape.append(s)
        obs=[]
        for i in (0,1,4):
            line=t.stack([x[i] for x in tape],-1)
            at=20-b[7]
            k=t.arange(21,device=at.device)
            obs.append((line*(1-(at[...,None]-k).abs()).relu()).sum(-1))
        y=t.stack((*obs,s[2],mesh(s,b),s[4]),-1)
        data.append(y)
        prev=command
    return t.stack(data,3)


def test():
    t.set_num_threads(1)
    rng=np.random.default_rng(3802701)
    b=checked("pilot",fields=("cmd","packet","ref","plans"))
    sample=load(N/"blocks/pilot.npz","target")["target"][:48,-1].reshape(8,6,-1).copy()
    # Avoid integer delay kinks in the derivative comparison.
    sample[:,:,14]+=.287
    sample[:,:,15]+=.391
    sample[:,:,0]+=rng.normal(0,.0003,(8,6))
    last=b["cmd"][:8,-1]
    plan=b["plans"][:8,:3]
    def gpu(x,grad=False):
        return t.tensor(x,dtype=t.float32,device="cuda",requires_grad=grad)
    z=gpu(sample,True)
    prev,u=gpu(last),gpu(plan)
    full=dyn.predict(z,prev,u)
    expected=reference(z.detach().cpu(),prev.cpu(),u.cpu())
    gap=abs(expected-full.detach().cpu()).amax((0,1,2,3))
    print("output max",gap,flush=True)
    assert float(gap.max())<3.e-4
    # Independent tensor reverse differentiation, including all three timesteps.
    zs=z.detach().clone().requires_grad_(True)
    a=dyn.predict(zs,prev,u[:,:,:3])
    weights=gpu(rng.normal(size=tuple(a.shape)))
    (a*weights).sum().backward()
    ref=zs.detach().cpu().clone().requires_grad_(True)
    e=reference(ref,prev.cpu(),u[:,:,:3].cpu())
    (e*weights.cpu()).sum().backward()
    def compare(gold,pred):
        rel=((gold-pred).norm(dim=(0,1))/gold.norm(dim=(0,1)).clamp_min(1.e-6))
        print("relative gradient errors",rel,flush=True)
        return rel
    rel=compare(ref.grad,zs.grad.cpu())
    assert rel.max()<.005
    # Identical first two instants for identical commands, arbitrary order of candidate branches.
    alt=u.clone()
    alt[:,:,2:]=-.6*alt[:,:,2:]
    np.testing.assert_array_equal(dyn.predict(z,prev,alt)[:,:,:,:2].detach().cpu(),full[:,:,:,:2].detach().cpu())
    np.testing.assert_array_equal(dyn.predict(z,prev,u.flip(1)).flip(1).detach().cpu(),full.detach().cpu())
    coeff=(laws37.CONTINUE,laws37.HELD[0],laws37.HELD[2])
    aim=gpu(b["ref"][:8,:20])
    packet=gpu(b["packet"][:8,-1])
    offsets=gpu(rng.uniform(-.025,.025,(8,3,20)))
    path=dyn.feedback(z,prev,offsets,packet,aim,laws37.config(coeff,"cuda"))
    assert t.isfinite(path).all() and (abs(path[...,0])<=.150001).all()
    path=path.cpu().numpy()
    max_control=0.
    for j,law in enumerate(coeff):
        old=prev.cpu().numpy()[:,None]
        mem=0.
        y=packet.cpu().numpy()[:,None,:]
        for k in range(20):
            cmd,mem=laws37.reference_action(law,y,aim.cpu().numpy()[:,k,None],mem,old,
                                         offsets.cpu().numpy()[:,j,k,None])
            r=path[:,j,:,k]
            max_control=max(max_control,float(abs(r[...,0]-cmd).max()))
            old=r[...,0]
            y=np.rint(r[...,1:4]/UNIT.astype("f"))*UNIT.astype("f")
    assert max_control<2.e-6,max_control
    assert np.all(abs(path[...,6])<=path[...,7]+1.e-6) and np.all(abs(path[...,5])<=path[...,9]+1.e-6)
    # Compare the zero-order hold of the given actions with closed-loop commands replayed open-loop.
    events=t.tensor(path[...,0].copy(),device="cuda")
    opened=dyn.predict(z.detach().reshape(48,1,24),prev.repeat_interleave(6),
        events.transpose(1,2).reshape(48,3,20)).reshape(8,6,3,20,6).transpose(1,2)
    gap2=float((opened.cpu()-t.tensor(path[...,1:7])).abs().max())
    assert gap2<1.e-6
    result=dict(code=signed(__file__,dyn.__file__,SRC/"latent38.cu"),open_trajectories=144,
        peak_error=gap.tolist(),gradient_by_coordinate=rel.tolist(),max_control_difference=max_control,
        closed_steps=2880,feedback_opened_max=gap2)
    write(N/"results/integrator.json",result)
    print("passed",max_control,gap2)


if __name__=="__main__":
    test()
