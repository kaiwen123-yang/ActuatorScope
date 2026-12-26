"""Check the 31-coordinate forward sensitivities and all six algorithm interfaces."""
import time
import numpy as np
import torch as t
from core38 import SRC,signed,sha,read,write
from program_data38 import S,U,PILOT,INITIAL,data
import program_observer38 as model
import program_mechanics38 as dyn
import latent_mechanics38 as earlier
import laws37
from latent_predict38 import tensor,setup


def reference(z,previous,actions):
    def mesh(x,b):
        a,v,q,w=x[:4]
        k,clear,c,asy,hard=b[1],b[2],b[3],b[9],b[10]
        gap=a-q
        e=gap-t.maximum(-clear*(1-asy),t.minimum(gap,clear*(1+asy)))
        return k*e*(1+hard*(1.e4*e**2).clamp_max(4))+c*(e.abs()/.0006).clamp_max(1)*(v-w)
    def derivative(x,b,u):
        a,v,q,w,i,r,fast,slow=x
        j,_,_,_,f,l,_,_,eta,_,_,coupling,pole,limit,drag,ext,kp,kd,speed,emf,ratio,band,shape=b
        torque=mesh(x,b)
        dry=f*((1-eta)*fast+eta*slow)*(1+coupling*abs(torque).clamp_max(2))
        request=(kp*(r-a)-kd*v)/.6
        request=request-t.clamp(request,-band,band)
        hard=t.clamp(request,-limit,limit)
        cmd=hard+shape*(request/t.sqrt(1.+(request/limit).square())-hard)
        rate=l/(1+100*w*w)
        return (v,(.6*i-torque-.025*v)/.00145,w,(torque-.055*w-dry-drag*w*abs(w)-ext)/j,
            speed*(cmd-i)-emf*v,ratio*pole*(u-r),(w-abs(w)*fast)/.014-rate*fast,(w-abs(w)*slow)/.045-.13*rate*slow)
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


def sign():
    return signed(__file__,model.__file__,dyn.__file__,SRC/"latent38.cu",SRC/"latent_observer38.py")


def derivatives():
    g=data(PILOT,True)
    v=data(PILOT)
    rng=np.random.default_rng(3804525)
    z=np.concatenate((g["target"][:48,-1],g["program"][:48,-1]),1).reshape(8,6,31)
    z[:,:,14]+=.259
    z[:,:,15]+=.348
    z[:,:,29]=.022
    z[:,:,30]=.55
    z[:,:,0]+=rng.normal(0,.0005,(8,6))
    z=tensor(z).requires_grad_(True)
    last=tensor(v["cmd"][:8,-1])
    actions=tensor(v["open"][:8,:3,:3])
    y=dyn.predict(z,last,actions)
    weights=tensor(rng.normal(size=y.shape))
    (y*weights).sum().backward()
    cpu=z.detach().cpu().requires_grad_(True)
    a=reference(cpu,last.cpu(),actions.cpu())
    (a*weights.cpu()).sum().backward()
    error=abs(a.detach()-y.detach().cpu()).amax((0,1,2,3))
    relative=(cpu.grad-z.grad.cpu()).norm(dim=(0,1))/cpu.grad.norm(dim=(0,1)).clamp_min(1.e-6)
    print("error",error.tolist(),"relative",relative.tolist(),flush=True)
    assert float(error.max())<1.e-4 and float(relative.max())<.003
    assert (cpu.grad.norm(dim=(0,1))>1.e-6).all()
    original=z.detach().clone()
    original[...,24:]=tensor(INITIAL)
    actions=tensor(v["open"][:8])
    before=earlier.launch(original[:,:,:24].contiguous(),last,actions)
    after=dyn.solve(original,last,actions)
    t.testing.assert_close(before,after,rtol=0.,atol=0.)
    return dict(batch=8,branches=3,hypotheses=6,frames=3,error=error.tolist(),
                relative=relative.tolist(),nominal_identity=True)


@t.inference_mode()
def interfaces():
    v=data(PILOT)
    x=t.from_numpy(model.features(v)).cuda()
    raw=tensor(v["packet"])
    last=tensor(v["cmd"][:,-1])
    plans=tensor(v["open"])
    plan2=plans.clone()
    plan2[:,:,4:]*=-.5
    goal=tensor(v["ref"][:,:20])
    offsets=t.zeros_like(plans[:,:3,:1]).expand(-1,3,20).contiguous()
    laws=laws37.config(laws37.HELD[:3],"cuda")
    count=[]
    for method in model.METHODS:
        t.manual_seed(6101)
        network=model.Joint(method).eval().cuda()
        p,_,drive=network.choice(x,raw)
        a=network.observe(x,raw,True)
        q=network.collapse(a[0][:,-1].softmax(-1),a[1][:,-1],a[2][:,-1],a[3][:,-1])
        for j in (0,1,2):
            t.testing.assert_close(p[j],q[j],rtol=3.e-5,atol=5.e-5)
        m,y=network.given(*p,last,raw[:,-1],plans)
        _,alt=network.given(*p,last,raw[:,-1],plan2)
        t.testing.assert_close(y[:,:,:,:4],alt[:,:,:,:4],rtol=0.,atol=0.)
        _,flipped=network.given(*p,last,raw[:,-1],plans.flip(1))
        t.testing.assert_close(y,flipped.flip(1),rtol=1.e-5,atol=2.e-5)
        d,history=network.control(*p,last,raw[:,-1],goal,offsets,laws)
        t.testing.assert_close(m,d,atol=0.,rtol=0.)
        assert t.isfinite(history).all()
        # Each world must agree on the first command for any fixed feedback law.
        t.testing.assert_close(history[:,:,:,0,0],history[:,:,:1,0,0].expand(-1,-1,history.size(2)),atol=2.e-7,rtol=0.)
        changed=goal.clone()
        changed[:,10:]+=.02
        _,other=network.control(*p,last,raw[:,-1],changed,offsets,laws)
        t.testing.assert_close(history[:,:,:,:10],other[:,:,:,:10],atol=0.,rtol=0.)
        # Project only the four-arm common ancestry for states before the altered program starts.
        b=data(PILOT,True)
        initial=np.flatnonzero(b["program"][2::4,0,6]==0)
        i=4*initial
        assert len(i)>0
        eligible=np.array([j for j in i if np.array_equal(v["packet"][j,:52],v["packet"][j+2,:52])])
        assert len(eligible)>0
        for k in a[:4]:
            t.testing.assert_close(k[eligible,0],k[eligible+2,0],atol=1.e-6,rtol=0.)
        count.append(dict(version=method,params=sum(t.numel(q)for q in network.parameters()),identical=len(eligible),
                        forecast_branches=int(history.size(2)),time=20))
        print(method,count[-1],flush=True)
    return count


if __name__=="__main__":
    setup()
    results=derivatives()
    tests=interfaces()
    write(S/"precision.json",dict(gradients=results,interfaces=tests,code=sign()))
