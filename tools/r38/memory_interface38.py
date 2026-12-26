"""Check the causal block boundary, local evidence algebra, interventions, and recurrence."""
import torch as t
import numpy as np
from core38 import sha,signed,write,read
from program_data38 import PILOT,TRAIN,data
import memory_observer38 as net
import program_train38 as prior
from latent_predict38 import setup,tensor
import laws37


def algebra():
    t.manual_seed(3806711)
    a=t.randn(19,6,12,9,dtype=t.double)
    a[0,:,:,1]=a[0,:,:,2]
    a[1,:,:,3]=0.
    a[2,:,:,5]=a[2,:,:,0]*1.8
    a[3,:,:,6]=a[3,:,:,8]
    y=a[...,:6]
    nuisance=a[...,6:]
    eye=t.eye(3,dtype=t.double)
    lhs=nuisance.transpose(-2,-1)@nuisance+eye
    def residual(alpha):
        v=y[...,5:]-y[...,:5]@alpha
        eta=t.linalg.solve(lhs,nuisance.transpose(-2,-1)@v)
        return (v-nuisance@eta).square().sum((-1,-2))+eta.square().sum((-1,-2))
    h=net.absorb_nuisance(a)
    rate=t.rand(19,6,5,1,dtype=t.double)
    reduction=residual(rate*0.)-residual(rate)
    formula=(2.*rate.transpose(-2,-1)@h[...,:5,5:]-rate.transpose(-2,-1)@h[...,:5,:5]@rate)[...,0,0]
    diff=(formula-reduction).abs().max()
    root=t.linalg.eigvalsh(h)[...,0].min()
    assert diff<1.e-10 and root> -1.e-10
    assert not h[1,:,:,3].any()
    t.testing.assert_close(h[0,:,:,1],h[0,:,:,2])
    return dict(tests=19*6,worst=float(diff),eigen_min=float(root))


def signature():
    return {**net.version(),**signed(__file__,prior.__file__)}


@t.inference_mode()
def verify(m,method,v):
    x=t.from_numpy(net.base.features(v)).cuda()
    u=tensor(v["cmd"])
    y=tensor(v["packet"])
    n,L=u.shape
    before=m.observe((x,u),y,True)
    choice=m.choice((x,u),y)
    z,p,program=choice
    w,worlds,hidden=z
    assert all(t.isfinite(b).all()for b in (*before,*z,p,program))
    assert t.equal(worlds[:,:,24:],worlds[:,:1,24:].expand_as(worlds[:,:,24:]))
    t.testing.assert_close(p,before[0][:,-1].softmax(-1),atol=2.e-5,rtol=2.e-5)
    t.testing.assert_close(program,before[3][:,-1],atol=5.e-5,rtol=2.e-5)
    t.testing.assert_close(w.sum(1),t.ones_like(w[:,0]),atol=1.e-6,rtol=0.)
    if method in net.REVISE:
        states=[]
        m.observe((x,u),y,True,states)
        prefix=L-8
        first=m.choice((x[:,:prefix],u[:,:prefix]),y[:,:prefix])
        for j,(value,q,*other)in enumerate(states):
            t.testing.assert_close(before[1][:,j],value[...,:24],atol=0.,rtol=0.)
            t.testing.assert_close(before[0][:,j],q,atol=0.,rtol=0.)
            assert (value[:,:,8]>0).all()and (value[:,:,21]>0).all()
        # Perturb both future commands and packets. Their encoded causal prefix must be unchanged.
        changed={k:a.copy()for k,a in v.items()}
        changed["packet"][:,prefix:]*=-.1
        changed["cmd"][:,prefix:]*=-.1
        x2=t.from_numpy(net.base.features(changed)).cuda()
        alt=m.observe((x2,tensor(changed["cmd"])),tensor(changed["packet"]),True)
        for a,b in zip(before,alt,strict=True):
            t.testing.assert_close(a[:,:-2],b[:,:-2],atol=0.,rtol=0.)
        t.testing.assert_close(first[0][1][...,:24],states[-3][0][...,:24],atol=1.e-4,rtol=1.e-5)
        # Replaying the last block in isolation must carry the posterior, except in reset.
        prop,logp,context=net.propose(m,x,y)
        old,wp=(prop[:,-2],logp[:,-2])if method=="reset"else states[-2][:2]
        repeated=m.revise(old,wp,prop[:,-1],logp[:,-1],context[:,-1],u[:,-5],u[:,-4:],y[:,-4:])
        for a,b in zip(states[-1],repeated,strict=True):
            t.testing.assert_close(a,b,rtol=0.,atol=0.)
        if method=="direct":
            assert not states[-1][-1].count_nonzero()
    actions=tensor(v["open"])
    weight,branches=m.given(*z,u[:,-1],y[:,-1],actions)
    _,swapped=m.given(*z,u[:,-1],y[:,-1],actions.flip(1))
    t.testing.assert_close(branches,swapped.flip(1),rtol=1.e-5,atol=2.e-5)
    ref=tensor(v["ref"][:,:20])
    shifts=ref.new_zeros((n,3,20))
    law=laws37.config(laws37.HELD[:3],"cuda")
    _,old=m.control(*z,u[:,-1],y[:,-1],ref,shifts,law)
    t.testing.assert_close(old[:,:,:,0,0],old[:,:,:1,0,0].expand_as(old[:,:,:,0,0]),atol=1.e-6,rtol=0.)
    changed=ref.clone()
    changed[:,12:]+=.04
    _,other=m.control(*z,u[:,-1],y[:,-1],changed,shifts,law)
    t.testing.assert_close(old[...,:12,:],other[...,:12,:],rtol=0.,atol=0.)
    return dict(method=method,histories=n,ticks=L,worlds=worlds.shape[1],parameters=sum(p.numel()for p in m.parameters()))


def main():
    setup()
    stats=algebra()
    rows=[]
    for method in net.METHODS:
        t.manual_seed(6101)
        m=net.Observer(method).cuda().eval()
        for tag in (PILOT,TRAIN[13]):
            v={k:a[:16]for k,a in data(tag).items()}
            row=verify(m,method,v)
            rows.append(row)
            print(row,flush=True)
    write(net.S/"interface.json",dict(source=signature(),algebra=stats,methods=rows))


if __name__=="__main__":
    main()
