"""Differentiable actuator. Residuals change the continuous generator before numerical integration."""
from common import *
import torch as t
import plantdata as pd
import observer as ob

def generator(p,correction):
    """Continuous state [drive angle,drive velocity,load angle,load velocity,current,constant target]."""
    ja,jl,k,c,ba,bl,kt,kp,kd,alpha,beta=p.unbind(1)
    drive,shaft=correction.unbind(1)
    kp=kp*(1.+drive)
    c=c*(1.+shaft)
    o=t.zeros_like(k);one=t.ones_like(o)
    M=t.stack([o,one,o,o,o,o,
               -k/ja,-(ba+c)/ja,k/ja,c/ja,kt/ja,o,
               o,o,o,one,o,o,
               k/jl,c/jl,-k/jl,-(c+bl)/jl,o,o,
               -alpha*kp/kt,-alpha*kd/kt-beta,o,o,-alpha,alpha*kp/kt,
               o,o,o,o,o,o],1).reshape(-1,6,6)
    return M

def transition(p,correction,dt=pd.STEP):
    """State scaling plus fixed order Taylor and squaring for small matrices in the registered range."""
    scale=p.new_tensor([.1,4.,.1,4.,2.,.1])
    a=generator(p,correction)*(scale[None,:]/scale[:,None])*(dt/16.)
    eye=t.eye(6,dtype=p.dtype,device=p.device).expand_as(a)
    w=eye
    for j in range(10,0,-1):
        w=eye+t.bmm(a,w)/j
    for j in range(4):w=t.bmm(w,w)
    return w[:,:5,:5],w[:,:5,5],scale

def scan(A,b,goals,start=None):
    """Inclusive affine recurrence, batched doubling with no reset between samples."""
    z=goals[...,None]*b[:,None,:]
    if start is not None:
        first=z[:,:1]+t.bmm(A,start[:,:,None]).transpose(1,2)
        z=t.cat([first,z[:,1:]],1)
    n=1
    while n<goals.size(1):
        z=t.cat([z[:,:n],z[:,n:]+t.bmm(z[:,:-n],A.transpose(1,2))],dim=1)
        n*=2
        if n<goals.size(1):A=t.bmm(A,A)
    return z

def branch(p,correction,hist,plan):
    # All candidate actions share the same physical state at the cut.
    A,b,s=transition(p,correction)
    past=scan(A,b,hist.repeat_interleave(pd.SAMPLES,1)/s[5])
    cut=past[:,-1]
    batch,count,_=plan.shape
    fwd=scan(A.repeat_interleave(count,0),b.repeat_interleave(count,0),
          plan.flatten(0,1).repeat_interleave(pd.SAMPLES,1)/s[5],cut.repeat_interleave(count,0))
    state=fwd.view(batch,count,-1,5)*s[:5]
    k=p[:,2,None,None]
    c=(p[:,3]*(1+correction[:,1]))[:,None,None]
    shaft=k*(state[...,0]-state[...,2])+c*(state[...,1]-state[...,3])
    return t.stack([state[...,2],state[...,4],shaft],-1),cut*s[:5]

def outcome(traces,reference):
    e=traces[...,0]-reference.repeat_interleave(pd.SAMPLES,dim=1)[:,None,:]
    return t.cat([1e3*(e.square().mean(-1,keepdim=True)+1.e-16).sqrt(),
                  traces[...,1:].abs().amax(2)],2)

def price(y):
    return y[...,0]+2*(y[...,1]+y[...,2])

def effects(cost):
    return cost[:,1:]-cost[:,:1]

def verify_integrator(device="cpu"):
    from scipy.linalg import expm
    import synthetic
    errors={}
    for tag in pd.SPLITS:
        args=pd.inputs(tag,0,16)
        p,d,hist,plan,_=args
        params=[t.tensor(x,dtype=t.float64,device=device) for x in args[:4]]
        tp,td,th,tu=params
        for suffix,corr in [("zero",np.zeros_like(d)),("true",d)]:
            _,ref,cut=pd.reference(p,corr,hist,plan,np.zeros((len(p),pd.FUTURE)))
            delta=t.tensor(corr,device=device)
            out,z=branch(tp,delta,th,tu)
            err=np.abs(out.detach().cpu().numpy()-ref).max((0,1,2))
            f32,_=branch(tp.float(),delta.float(),th.float(),tu.float())
            err32=np.abs(f32.cpu().numpy()-ref).max((0,1,2))
            errors[tag+"_"+suffix]=[err.tolist(),err32.tolist()]
            check((err<1e-8).all() and (err32<[5e-5,.002,.002]).all(),"ref mismatch "+str((tag,suffix,err,err32)))
            np.testing.assert_allclose(z.cpu().numpy(),cut,atol=1.e-8)
            if suffix=="zero":
                np.testing.assert_allclose(generator(tp,delta).cpu().numpy(),np.stack([synthetic.matrix(*a) for a in p]),atol=1.e-10)
        # The cut and all unaffected branches must be invariant to another plan.
        full,cut=branch(*params)
        alt=tu.clone();alt[:,1,5:]+=.01
        other,z=branch(tp,td,th,alt)
        t.testing.assert_close(z,cut,atol=0.,rtol=0.)
        t.testing.assert_close(other[:,[0,2]],full[:,[0,2]],atol=0.,rtol=0.)
        t.testing.assert_close(other[:,1,:20],full[:,1,:20],atol=0.,rtol=0.)
        zero=t.zeros_like(td)
        V=generator(tp,zero)
        D=generator(tp,t.stack([td[:,0],zero[:,1]],1))-V
        G=generator(tp,t.stack([zero[:,0],td[:,1]],1))-V
        check(D[:,:4].abs().max()==0 and D[:,4].abs().max()>0,"drive port")
        check(G[:,[0,2,4,5]].abs().max()==0 and G[:,1].abs().max()>0,"shaft port")
        t.testing.assert_close(tp[:,0,None]*G[:,1]+tp[:,1,None]*G[:,3],t.zeros_like(G[:,1]),atol=1.e-11,rtol=0)
        check((tp[:,3]*(1+td[:,1])>0).all(),"positive dissipation")
    # Both parameter derivatives must agree with finite differences off the peak ties.
    td=td[:2].clone().requires_grad_()
    delta=tu[:2].clone().requires_grad_()
    def test(corr,commands):
        tr,z=branch(tp[:2],corr,th[:2],commands)
        return t.cat([tr[:,:,13:67:9].reshape(2,-1),z],1)
    check(t.autograd.gradcheck(test,(td,delta),eps=1e-6,atol=2.e-6,rtol=2.e-4,fast_mode=True),"gradcheck")
    objective=price(outcome(branch(tp[:2],td,th[:2],delta)[0],tu[:2,0])).mean()
    g1,g2=t.autograd.grad(objective,(td,delta))
    check((g1.abs().sum(0)>0).all() and g2.abs().sum()>0,"zero gradient")
    return errors

def data(tag,device="cuda"):
    info=json.loads((OUT/"e2.json").read_text())["splits"][tag]
    f=pd.PATH/f"{tag}.npz"
    check(sha(f)==info["sha"],"parent identity")
    with np.load(f) as a, np.load(ob.BANK/f.name) as b:
        check(a["sig"][0]==sha(Path(pd.__file__)) and list(b["sig"])==[info["sha"],sha(Path(ob.__file__))],"bank")
        as_tensor=lambda z:t.as_tensor(z,dtype=t.float32,device=device)
        return {**{k:as_tensor(a[k]) for k in ("p","hist","plan","y","latent")},
                **{k:as_tensor(b[k]) for k in ("tokens","gn1","gn3","message")}}

def evaluate(z,ref,out,true,params,latent):
    """One row per parent. The last two columns diagnose hidden coefficients only after prediction."""
    target=price(true);pred=price(out)
    ix=t.arange(len(z),device=z.device);chosen=pred.argmin(1)
    loss=target[ix,chosen]-target.amin(1)
    miss=true[ix,chosen,2]-out[ix,chosen,2]
    e=(z-ref).abs().mean((1,2))
    e[:,0]*=1000
    return t.cat([t.stack([loss,(effects(target)-effects(pred)).abs().mean(1),miss.clamp_min(0),
           (miss>.1).float(),(chosen!=target.argmin(1)).float()],1),
           (out-true).abs().mean(1),e,(params-latent).abs()],1)

COLUMNS=["regret","effect_mae","under_Nm","miss_fraction_0p1Nm","wrong_fraction","tracking_err_mrad",
         "peak_err_A","peak_err_Nm","trajectory_mrad","trajectory_A","trajectory_Nm","drive_error","damping_error"]

def summarize(x):
    a=x.mean(0)
    return dict(means=a.mean(0).tolist(),tail=float(np.sort(a[:,0])[-int(np.ceil(.05*len(a))):].mean()),
                by_seed=x.mean(1)[:,0].tolist(),parents=len(a))

def baseline():
    verify();t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
    audit={k:verify_integrator(k) for k in ("cpu","cuda")}
    rows={}
    for tag in ("nominal","load","stress"):
        a=data(tag)
        true=outcome(a["y"],a["plan"][:,0])
        results={}
        for name,corr in [("zero",t.zeros_like(a["gn1"])),("gn1",a["gn1"]),("gn3",a["gn3"]),("hidden",a["latent"])]:
            z,cut=branch(a["p"],corr,a["hist"],a["plan"])
            y=outcome(z,a["plan"][:,0])
            results[name]=evaluate(z,a["y"],y,true,corr,a["latent"]).cpu().numpy().astype(float)
            check(np.isfinite(results[name]).all(),"scores")
        rows[tag]={k:summarize(v[None]) for k,v in results.items()}
        save(ob.BANK/f"est_{tag}.npz",**results,code=np.array(sha(Path(__file__))))
        print(tag,{k:round(v["means"][0],7) for k,v in rows[tag].items()},flush=True)
    report("e3",audit=audit,cols=COLUMNS,scores=rows)
if __name__=="__main__":baseline()
