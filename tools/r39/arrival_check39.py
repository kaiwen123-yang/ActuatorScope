"""Separate float64 integrator, forward/VJP checks and within-interval counterfactual timing."""
from base39 import *
import torch as t
import arrival_step39 as kernel
import branch_predict39 as old
import peak_data39 as peak
from peak_data39 import data,pr,lab,fit,net,TEST,TIER,K,PHASE,C,u
from latent_predict38 import tensor,setup
from servo_check39 import shaft
import servo_check39 as ref
from jobs39 import job,run

ROOT=kernel.ROOT
R=kernel.R
MATH=R/"arrival_math.json"
MODES=("inside","clock","before","arrival")


def source():
    return {**kernel.source(),**old.source(),**signed(__file__,peak.__file__,ref.__file__)}


def reference(state,previous,cmd):
    # Float64 independent mechanics, no CUDA function in the reference graph.
    x=state[:,:8].unbind(-1)
    p=list(state[:,8:32].unbind(-1))
    late=state[:,32:].unbind(-1)
    sample=[]
    def rhs(x,q,drive):
        a,v,b,w,iq,r,z,h=x
        j,_,_,_,mu,L,_,_,eta,_,_,factor,pole,limit,drag,load,kp,kd,rate,emf,gain,band,shape,dry=q
        tau=shaft(x,q)
        error=(kp*(r-a)-kd*v)/.60
        dead=(error-band).relu()-(-band-error).relu()
        request=(1.-shape)*t.maximum(-limit,t.minimum(limit,dead))+shape*dead/(1.+(dead/limit).square()).sqrt()
        resistance=mu*((1-eta)*z+eta*h)*(1.+factor*abs(tau).clamp_max(2.))
        decay=L/(1.+100.*w*w)
        return (v,(.60*iq-tau-.025*v)/.00145,w,
               (tau-.055*w-resistance-drag*w*abs(w)-load-dry*(w/.04).clamp(-1.,1.))/j,
               rate*(request-iq)-emf*v,gain*pole*(drive-r),
               (w-abs(w)*z)/.014-decay*z,(w-abs(w)*h)/.045-.13*decay*h)
    history=[x]
    for r in range(20):
        a=(1.+r-p[6]).clamp(0.,1.)
        drive=(1.-a)*previous+a*cmd
        q=p.copy()
        for k,b in zip(kernel.LATE_ID,late,strict=True):
            q[k-8]=(1.-a)*p[k-8]+a*b
        k1=rhs(x,q,drive)
        mid=tuple(o+.0005*b for o,b in zip(x,k1))
        k2=rhs(mid,q,drive)
        x=tuple(o+.001*b for o,b in zip(x,k2))
        history.append(x)
        sample.append(t.stack((x[4],shaft(x,q),x[2],x[5]),-1))
    weights=(1.-abs(t.arange(21)-(20.-p[7])[:,None])).relu()
    packet=[(t.stack([v[j] for v in history],-1)*weights).sum(-1) for j in (0,1,4)]
    current=t.stack([v[4]for v in history],-1)
    torque=t.stack([shaft(v,p)for v in history],-1)
    def peaks(v):
        return [abs(v).max(-1).values,t.trapezoid(v.square(),dim=-1)/20.]
    return t.stack([cmd,*packet,x[2],torque[:,-1],x[4],*peaks(current),*peaks(torque),*x],-1),t.stack(sample,1)


def numeric():
    setup()
    import program_data38 as program
    x,h=program.data(program.PILOT),program.data(program.PILOT,True)
    rng=np.random.default_rng(392112)
    n=192
    z=np.concatenate([h["target"][:n,-1],h["program"][:n,-1],rng.uniform(.01,.15,(n,1))],-1)
    z[:,14]=np.arange(n)%18+.465
    z[:,15]+=.275
    z[:,0]+=rng.normal(0,.00025,n)
    z[:,29]=.023
    z[:,30]=.43
    past=tensor(x["cmd"][:n,-1])
    cmd=tensor(x["open"][:n,0,0])
    early=tensor(z)
    after=tensor(z)
    ids=list(kernel.LATE_ID)
    after[:,ids]*=tensor(rng.uniform(.90,1.11,(n,9)))
    packed=kernel.join(early,after).requires_grad_()
    result=kernel.Phase.apply(packed,past,cmd)
    w=tensor(rng.normal(size=(n,19)))
    (result*w).sum().backward()
    cpu=packed.detach().cpu().double().requires_grad_()
    v,path=reference(cpu,past.double().cpu(),cmd.double().cpu())
    (v*w.cpu()).sum().backward()
    gap=abs(v-result.detach().cpu()).amax(0).detach().numpy()
    scale=cpu.grad.norm(dim=0)
    derivative=((cpu.grad-packed.grad.cpu()).norm(dim=0)/scale.clamp_min(1.e-7)).numpy()
    with t.no_grad():
        act,body=kernel.step(early,after,past,cmd,True)
        assert t.equal(act,result)
        detail=abs(path.detach()-body.cpu()).amax((0,1)).numpy()
        oldout=kernel.old.step(early,past,cmd)
        same=kernel.step(early,early,past,cmd)
        assert t.equal(oldout,same)
        # Zero delay must equal changing the coefficients at the beginning.
        z0=early.clone()
        z0[:,14]=0.
        z1=z0.clone()
        z1[:,ids]=after[:,ids]
        instant=kernel.step(z0,z1,past,cmd)
        clear=kernel.old.step(z1,past,cmd)
        zero=float(abs(instant-clear).max())
        # Also exercise an exact integer clock, including a full nineteen-step prefix.
        z0[:,14]=(t.arange(n,device="cuda")%20).float()
        a=kernel.step(z0,z1,past,cmd,True)[1]
        b=kernel.step(z0,z0,past,past,True)[1]
        mask=t.arange(1,21,device="cuda")[None]<=z0[:,14:15]
        assert t.equal(a[mask],b[mask])
        support=int(mask.sum())
    print("states",n,"gap",gap.max(),"trace",detail.max(),"zero",zero,
          "vjp",derivative.max(),"min_norm",float(scale.min()),"prefix",support,flush=True)
    print("relative vjp",derivative.tolist(),flush=True)
    assert gap.max()<2.e-4 and detail.max()<2.e-4 and zero<2.e-4 and float(scale.min())>1.e-6
    assert derivative.max()<.006
    write(MATH,dict(source=source(),states=n,same=True,prefix_tics=support,outputs=gap.tolist(),
          trajectory=detail.tolist(),gradient=derivative.tolist(),no_delay=zero,reference=program.PILOT))


def advance(actor,state,h,prev,seen,cmd):
    start,mem=actor.update_coefficients(state,prev,prev,seen,h)
    actual,end=actor.update_coefficients(state,cmd,prev,seen,h)
    clock=t.cat((actual[...,:14],start[...,14:15],actual[...,15:]),-1)
    legs={"inside":(actual,actual),"clock":(clock,clock),"before":(start,start),"arrival":(start,actual)}
    result={}
    for name,(a,b)in legs.items():
        finish,record=kernel.step(a,b,prev,cmd,True)
        result[name]=record
        if name=="inside":
            npref=kernel.old.step(actual,prev,cmd)
            assert t.equal(finish,npref)
    return result,actual[...,14],start[...,14]


@t.inference_mode()
def batch(tag,seed):
    actor=pr.get_model("inside",seed)
    info=data.features(tag,seed)
    x=tuple(pr.flatten(a)for a in net.columns(info))
    tape=fit.tape(data.get(tag))
    side={}
    timings=[]
    for j in range(0,len(tape),192):
        row=tuple(tensor(a[j:j+192])for a in x)
        real=tensor(tape[j:j+192])
        def reverse(q):
            return q.view(-1,3,2,*q.shape[1:])[:,C].flatten(0,1)
        z,h,mass,*_=actor.stacked(row,real)
        z,h,mass=map(reverse,(z,h,mass))
        prev=reverse(row[3])[:,None].expand(-1,2)
        seen=reverse(row[4])[:,None].expand(-1,2,3)
        lower=(prev-.02).clamp(-.15,.15)
        upper=(prev+.02).clamp(-.15,.15)
        assert ((upper-lower)>0.).all()and ((prev-lower)<=.047).all()and ((upper-prev)<=.047).all()
        a,low,s=advance(actor,z,h,prev,seen,lower)
        b,high,q=advance(actor,z,h,prev,seen,upper)
        assert t.equal(s,q)
        available=t.minimum(t.minimum(low,high),s)
        valid=t.arange(1,21,device=z.device)<=available[...,None]
        for m in MODES:
            err=(b[m]-a[m]).abs()
            if m in ("arrival","before"):
                assert t.equal(err[valid],t.zeros_like(err[valid]))
            v=err.masked_fill(~valid[...,None],0.)
            # Per-history and per-hypothesis peak absolute difference before input arrival.
            side.setdefault(m,[]).append(v.amax(-2).cpu().numpy())
        timings.append(t.stack([available,low,high,s,mass],-1).cpu().numpy())
    return {**{k:np.concatenate(v)for k,v in side.items()},"clocks":np.concatenate(timings)}


def files(tag):
    return ROOT/"pilot"/(tag+"_compare.npz"),ROOT/"pilot"/(tag+"_compare.json")


def evaluate(tag):
    setup()
    ids=u.assign(tag)
    out={}
    for s in SEEDS:
        x=batch(tag,s)
        for k,v in x.items():
            if k not in out:
                out[k]=np.empty_like(v)
            out[k][ids==s]=v[ids==s]
    assert len(ids)==1024
    f,r=files(tag)
    save(f,**out)
    write(r,dict(tag=tag,source=source(),cert=sha(MATH),data=sha(f),prior=sha(pr.LOCK)))
    print(tag,out["clocks"].shape,flush=True)


def summary():
    records=[]
    grouped={}
    for tag in TEST:
        f,r=files(tag)
        assert read(r)==dict(tag=tag,source=source(),cert=sha(MATH),data=sha(f),prior=sha(pr.LOCK))
        grouped[tag]=load(f)
    for keys in [[k]for k in TEST]+[list(TEST[:4]),list(TEST[4:]),list(TEST)]:
        x={k:np.concatenate([grouped[t][k]for t in keys])for k in grouped[TEST[0]]}
        stamp=x.pop("clocks")
        for scope in ("both","dominant"):
            main=stamp[...,4].argmax(1)
            def pick(a):
                return a if scope=="both"else a[np.arange(len(a)),main][:,None]
            v=pick(stamp)
            ok=v[...,0]>=1.
            assert ok.any()
            for m,value in x.items():
                a=pick(value)[ok]
                for j,field in enumerate(("current_A","shaft_Nm","angle_rad","internal_rad")):
                    q=a[:,j]
                    records.append(dict(model=m,signal=field,scope=scope,
                      program=K[keys[0]]if len(keys)==1 else "all",tier=TIER[keys[0]]if len(keys)<8 else "all",
                      parents=len(v)//2,branches=ok.size,comparable=len(q),substeps=int(np.floor(v[...,0][ok]).sum()),
                      unequal=int((q>0.).sum()),over_micro=int((q>1.e-6).sum()),
                      mean=q.mean(),p50=np.median(q),p90=np.quantile(q,.9),p99=np.quantile(q,.99),
                      maximum=q.max(),clock_change=int((v[...,1][ok]!=v[...,2][ok]).sum())))
    export(R/"arrival_contrast.csv",records)
    write(R/"arrival_contrast.json",dict(source=source(),prior=sha(pr.LOCK),math=sha(MATH),
              rows=len(records),tags={k:sha(files(k)[1])for k in TEST}))


def graph():
    ex=[Path(kernel.__file__),Path(peak.__file__),Path(old.__file__),Path(net.__file__),Path(ref.__file__)]
    yield job("kernel",["arrival_check39.py","numeric"],[MATH],sources=ex,pool="gpu")
    for tag in TEST:
        yield job(tag,["arrival_check39.py","evaluate",tag],files(tag),pool="gpu",deps=["kernel"],
              inputs=[pr.LOCK,fit.LOCK,data.FEATURES],sources=ex)
    yield job("all",["arrival_check39.py","summary"],[R/"arrival_contrast.csv",R/"arrival_contrast.json"],
          deps=TEST,sources=ex)


if __name__=="__main__":
    k=sys.argv[1]
    if k=="queue":
        run("arrivalcheck",graph(),dict(cpu=2,gpu=3),reserve=18000,check="--check"in sys.argv)
    elif k=="evaluate":
        evaluate(sys.argv[2])
    else:
        {"numeric":numeric,"summary":summary}[k]()
