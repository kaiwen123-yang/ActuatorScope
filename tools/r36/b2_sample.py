"""Continuous physical causes: density-corrected sampling under a shared hybrid prior."""
from common import *
import b2_model as bm,b2_plant as b,b2_cuda as gpu,b2_data as data,b2_features as feat,b2_inverse as inv
import torch as t
import torch.nn.functional as F
import math,sys

def device_views(tag,i,indices=None):
    raw=data.readpath(data.data_path(tag,i))
    f=feat.path(tag,i)
    with np.load(f) as v,np.load(inv.path(tag,i)) as g:
        np.testing.assert_array_equal(v["sig"],[*feat.signature(),sha(data.data_path(tag,i)),sha(inv.path(tag,i))])
        d=raw["d"].reshape(-1,13)
        take=slice(None) if indices is None else indices
        read=lambda x:gpu.tensor(x[take])
        inputs=[read(v[k]) for k in ("token","meta","local")]
        z=read(g["z8"]);cov=read(g["cov"])
    n=raw["c"].shape[1]
    return dict(features=inputs,d=read(d),c=read(raw["c"].reshape(-1,60)),y=read(raw["h"].reshape(-1,36,2)),
        sd=read(raw["sd"].repeat(n,0)),z=z,cov=cov,step=read(raw["step"].repeat(n)))
def bits(device):
    return t.as_tensor(bm.active(),device=device),t.as_tensor(bm.GAP,device=device)
def mask_logits(stream):
    cat=t.arange(6,device=stream.device)[None]
    return t.where(stream[:,None]==(cat==5),0.,-1.e6).log_softmax(1)
def prior_log(v,modes,stream,active):
    # A uniform signed coordinate transformed by atanh, with a possible jump gap removed.
    lp=math.log(2.)-2*(v+F.softplus(-2*v))
    return (lp*active[modes]).sum(2)+mask_logits(stream).gather(1,modes)
def sample_modes(logp,r):
    return (logp.softmax(-1).cumsum(-1)[:,None,:]<r[:,:,None]).sum(-1).clamp_max(logp.size(1)-1)
def laplace(z,cov,stream,active,gap):
    # Approximate a local proposal conditional on each subset's zero coordinates.
    # Use double precision for the normal matrices and unit variance for inactive dimensions.
    scale=active.double()
    r=z.double()
    H=t.linalg.inv(cov.double())
    H=(H+H.transpose(-1,-2))*.5
    I=t.eye(16,device=z.device,dtype=t.float64)
    A=H[:,None]*scale[None,:,:,None]*scale[None,:,None,:]+I*(1-scale+.0002)[None,:,None,:]
    rhs=(H@r[:,:,None])[:,None]*scale[None,:,:,None]
    C=t.linalg.inv(A)
    C=(C+C.transpose(-1,-2))*.5
    center=(C@rhs).squeeze(3).clamp(-.96,.96).float()
    loc=bm.natural(center,gap)
    dz=(1.-gap)*(1-t.tanh(loc)**2)
    mult=(scale[None]*1.20/dz.clamp_min(.20)+(1-scale[None]))
    var=mult[:,:,:,None]*C*mult[:,:,None,:]+I*.0016
    L=t.linalg.cholesky(var).float()
    return mask_logits(stream),loc,L

def density_lap(v,m,law,active):
    lp,mu,L=law
    ix=t.arange(len(v),device=v.device)[:,None]
    mask=active[m]
    err=(v-mu[ix,m])*mask
    # Batched triangular solve using one inverse per mode, not one per particle.
    Linv=t.linalg.solve_triangular(L,t.eye(16,device=v.device),upper=False)
    u=(Linv[ix,m]@err[...,None]).squeeze(-1)
    logdet=L.diagonal(dim1=-2,dim2=-1).log()
    cost=((.5*(u.square()+math.log(2*math.pi))+logdet[ix,m])*mask).sum(-1)
    return lp.gather(1,m)-cost

def density_net(v,m,law,active):
    logp,mu,logs=law
    ix=t.arange(len(v),device=v.device)[:,None]
    s=logs[ix,m]
    a=(v[:,:,None]-mu[ix,m])*(-s).exp()
    nll=((.5*(a.square()+math.log(2*math.pi))+s)*active[m][:,:,None]).sum(-1)
    return t.logsumexp(logp[ix,m]-nll,dim=-1)
def entropy(w):return -(w*w.clamp_min(1e-35).log()).sum(1)
def normalize(z):return z-z.logsumexp(1,keepdim=True)

def evidence(obs,measured,sd,robust=False):
    std=sd[:,None,None,:]
    scale=obs.new_tensor(b.QUANT)[None,None,None,:]
    if robust:
        r=(obs-measured[:,None])/(std.square()+scale.square()/12).sqrt()
        return (-2.5*t.log1p(r.square()/4)).sum((-1,-2))
    # Probability integrated over quantization cells. Symmetric tail in log space.
    r=-((obs-measured[:,None])/std).abs()
    w=scale/(2*std)
    a=t.special.log_ndtr(r+w);b0=t.special.log_ndtr(r-w)
    return (a+t.log(-t.expm1((b0-a).clamp_max(-1.e-7)))).sum((-1,-2))
def draws(n,w,seed,device):
    gen=t.Generator(device=device).manual_seed(seed)
    u=t.rand((n,w,19),device=device,generator=gen)
    return u[:,:,0],u[:,:,1],u[:,:,2],t.special.ndtri(u[:,:,3:].clamp(1e-7,1.-1e-7))
def sample(d,z,cov,law=None,number=128,seed=0,latent=None,net_fraction=.72,defense=.04):
    device=z.device;n=len(d);ix=t.arange(n,device=device)[:,None]
    active,gap=bits(device);stream=d[:,-1]>.5
    r,rm,rk,e=draws(n,number,seed,device) if latent is None else latent
    prior_m=sample_modes(mask_logits(stream),rm)
    prior_v=t.atanh((t.special.ndtr(e)*2-1).clamp(-.9999998,.9999998))
    prop=laplace(z,cov,stream,active,gap)
    l0,mu,L=prop
    m=sample_modes(l0,rm)
    v=mu[ix,m]+(L[ix,m]@e[...,None]).squeeze(-1)
    f=0. if law is None else net_fraction
    if law is not None:
        prob,center,logs=law
        m1=sample_modes(prob.logsumexp(2),rm)
        k=(prob[ix,m1].softmax(-1).cumsum(-1)<rk[:,:,None]).sum(2).clamp_max(bm.K-1)
        value=center[ix,m1,k]+logs[ix,m1,k].exp()*e
        m=t.where(r<f,m1,m);v=t.where((r<f)[:,:,None],value,v)
    guard=r>=1.-defense
    m=t.where(guard,prior_m,m);v=t.where(guard[:,:,None],prior_v,v)
    # Keep masses distinct from the sampling distribution. Disabled coordinates are atoms at zero.
    u=(bm.physical(v,gap)*active[m]).contiguous()
    lp=prior_log(v,m,stream,active)
    terms=[]
    if defense>0:terms.append(lp+math.log(defense))
    if 1.-defense-f>1e-6:terms.append(density_lap(v,m,prop,active)+math.log(1.-defense-f))
    if f>0:terms.append(density_net(v,m,law,active)+math.log(f))
    q=t.logsumexp(t.stack(terms),dim=0)
    return u,m,lp-q
def posterior(ctx,law,count,seed,robust=False,direct=False):
    cond=dict(net_fraction=1.,defense=0.) if direct else {}
    z,m,ratio=sample(ctx["d"],ctx["z"],ctx["cov"],law,count,seed,**cond)
    x,h=gpu.advance(ctx["d"],z,ctx["c"])
    loglike=evidence(h,ctx["y"],ctx["sd"],robust)
    logw=normalize(t.zeros_like(ratio) if direct else loglike+ratio)
    return z,m,x,logw,loglike,ratio

def check_density():
    # Independent normalization and physical support checks on a small mixed batch.
    from scipy.special import logsumexp
    import scipy.stats as st
    bm.setup(4101)
    ctx=device_views("pilot",0,np.arange(0,108,3))
    model=bm.frozen("plain",4101)
    with t.inference_mode():
        law=model(*ctx["features"])
        for net in (None,law):
            z,m,x,lw,lh,ratio=posterior(ctx,net,64,170)
            check(bool(t.isfinite(lw).all()) and bool((z.abs()<=1.).all()),"density")
            t.testing.assert_close(lw.exp().sum(1),t.ones(len(z),device=z.device),atol=.0002,rtol=.0002)
            # Compare log-ratios at fluid coordinates, avoiding tanh endpoint rounding.
            A,G=bits(z.device);stream=ctx["d"][:,-1]>.5
            lp,mu,L=laplace(ctx["z"],ctx["cov"],stream,A,G)
            vals=t.randn_like(z)*.45
            la=density_lap(vals,m,(lp,mu,L),A)
            lb=density_net(vals,m,law,A)
            for i in range(len(z)):
                j=int(m[i,0]);d=A[j].cpu().numpy().astype(bool)
                y=vals[i,0].cpu().numpy()[d]
                mean=mu[i,j].cpu().numpy()[d];factor=L[i,j].double().cpu().numpy()
                cov=(factor@factor.T)[d][:,d]
                exact=st.multivariate_normal.logpdf(y,mean,cov)+float(lp[i,j])
                a,b0,s=[v[i,j].double().cpu().numpy() for v in law]
                exact2=logsumexp(a+st.norm.logpdf(y[None],b0[:,d],np.exp(s[:,d])).sum(1))
                np.testing.assert_allclose([float(la[i,0]),float(lb[i,0])],[exact,exact2],atol=.0005,rtol=.00003)
            print("laplace" if net is None else "network","ESS",float((1/lw.exp().square().sum(1)).mean()),flush=True)
        a,b0,c0=ctx["d"],ctx["z"],ctx["cov"]
        z,m,ratio=sample(a,b0,c0,defense=1.)
        check(bool((ratio==0).all()),"uniform ratio")
        xx,h=gpu.advance(a,z,ctx["c"])
        s=evidence(h,ctx["y"],ctx["sd"])
        left=evidence(h[:,:,:24],ctx["y"][:,:24],ctx["sd"])
        right=evidence(h[:,:,24:],ctx["y"][:,24:],ctx["sd"])
        t.testing.assert_close(s,left+right,rtol=1.e-5,atol=.005)
        print("prior, log-density, disjoint evidence and disabled coordinates OK")
if __name__=="__main__":verify();check_density()
