"""Model-only physical perturbations over the completed block, then binary torque support."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import torch as t

from core38 import D, SEEDS, SPEC, write, read, save, sha, load, raw, checked, signed
from separate_data38 import HOME, EVAL, PILOT, FIT, NOISE
import model38 as m
import bank37
from base37 import SIGMA, SCALE, UNIT

SD = np.sqrt(SIGMA**2+UNIT**2/12.)
GATES = ("joint","off","hard","soft","likelihood","nuisance","magnitude","evidence")
H = 8


def prefix(net,obs):
    c,x,rx,e,cuts = (obs[k]for k in m.old.FIELDS[:5])
    assert x.shape[1]%H==0
    return net.read(c,x[:,:-H],rx[:,:-H],e[:,:-1],cuts[:,:-1])


def counterfactual(net,state,x):
    """Differentiate only the causal transition, starting before these last eight observations."""
    e = state[7].clone()
    e[...,1] = 0.
    n = len(e)
    # A perturbation is capped before evaluating; account for the actual span of each column.
    width = e.new_tensor([.15,.025/.19,.025/.14,.15])
    probes = t.cat((e.new_zeros(1,4),t.eye(4,device=e.device)*width,-t.eye(4,device=e.device)*width),0)
    shifts = (e[:,None]+probes[None,:,None]).clamp(-1.,1.)
    span = shifts[:,1:5]-shifts[:,5:]
    length = span.abs().sum(-1)
    assert (length>.05).all()
    particles = (*m.base.copies(state[:7],9),shifts.flatten(0,1))
    seq = []
    for tick in range(H):
        u,v = m.base.standardize(x[:,tick])
        particles,y = net.advance_worlds(particles,u.repeat_interleave(9,0),v.repeat_interleave(9,0))
        seq.append(y[...,:3].unflatten(0,(n,9)))
    y = t.stack(seq,3)
    mass = net.forecast_weights(state)
    mu = (y[:,0]*mass[:,:,None,None]).sum(1)
    diff = (y[:,1:5]-y[:,5:])/length[...,None,None]
    # The scale of each column is one candidate physical standard deviation.
    diff *= e.new_tensor([.30,.10/.19,.07/.14,.30])[None,:,None,None,None]
    pooled = (diff*mass[:,None,:,None,None]).sum(2).permute(0,2,3,1)
    return mu,pooled,diff


def observed(net,x,test=False):
    c,history,rx,e,taps,plan = (x[k]for k in m.old.FIELDS)
    start = prefix(net,x)
    forecast,basis,local = counterfactual(net,start,history[:,-H:])
    if test:
        alt = {k:w.clone() for k,w in x.items()}
        alt["rx"][:,-H:] *= -3.
        alt["evidence"][:,-1] += .25
        alt["taps"][:,-1] *= -.8
        alt["plans"] *= -1.
        check = prefix(net,alt)
        for a,b in zip(start,check):
            t.testing.assert_close(a,b,rtol=0.,atol=0.)
        # At fixed state the packet current cannot depend on a direct change in load-side torque.
        assert local[:,1:3,:,0,2].abs().max()<1.e-6
    step = start
    u,r = m.base.standardize(history[:,-H:])
    for j in range(H):
        step,y = net.advance_worlds(step,u[:,j],r[:,j])
        step = net.receive(step,rx[:,j-H],y)
    state = net.update(step,e[:,-1],taps[:,-1])
    if test:
        original = net.read(c,history,rx,e,taps)
        for a,b in zip(state,original):
            t.testing.assert_close(a,b,rtol=1.e-6,atol=1.e-7)
    mu = net.external(state)
    w = net.forecast_weights(state)
    spread = ((m.LIMIT*state[7][...,1]-mu[:,None]).square()*w).sum(1).sqrt()
    uncertainty = t.stack((spread,w.max(1).values,(w*w).sum(1)),1)
    residual = (rx[:,-H:]-forecast)*forecast.new_tensor(SCALE[:3]/SD)
    V = basis*basis.new_tensor(SCALE[:3]/SD)[None,None,:,None]
    return state,dict(V=V,innov=residual,ext=mu,quality=uncertainty)


@t.inference_mode()
def compute(net,tag):
    b = checked(tag,"physics",m.old.FIELDS)
    result = []
    for start in range(0,len(b["rx"]),256):
        x = {k:bank37.tensor(a[start:start+256])for k,a in b.items()}
        state,r = observed(net,x,tag==PILOT)
        if tag in (*EVAL,PILOT):
            neutral = state[-1].clone()
            neutral[...,1] = 0.
            r.update(on=net.roll_open(state,x["plans"]),off=net.roll_open((*state[:-1],neutral),x["plans"]))
        result.append({k:v.cpu().numpy() for k,v in r.items()})
    return {k:np.concatenate([v[k]for v in result]).astype("d")for k in result[0]}


def truth(tag):
    assert tag in (*NOISE,*FIT)
    z = checked(tag,"teacher",("z",))["z"]
    return np.where(z[:,16]<SPEC[tag][2],z[:,23],0.)


def noise(net):
    data = [compute(net,k)["innov"][truth(k)==0].reshape(-1,24)for k in NOISE]
    e = np.concatenate(data)
    cov = np.cov(e.T)
    sigma = .9*cov+.1*np.diag(np.diag(cov))+.01*np.eye(24)
    assert np.linalg.eigvalsh(sigma).min()>0
    return e.mean(0),sigma


def information(V):
    scores = []
    valid = []
    for j in (1,2,4,8):
        h = V[:,:j,:,1].reshape(len(V),-1)
        f = V[:,:j,:,2].reshape(len(V),-1)
        a,b,c = (h*h).sum(1),(f*f).sum(1),(h*f).sum(1)
        ok = (a>1e-12)&(b>1e-12)
        share = np.where(ok,1.-c**2/(a*b).clip(1.e-24),0.).clip(0.,1.)
        scores.append(share)
        valid.append(ok)
    return np.stack(scores,1),np.stack(valid,1)


def likelihood(x,mean,cov,marginal):
    n = len(x["ext"])
    H0 = x["V"].reshape(n,24,4)
    h = H0[:,:,1]
    r = x["innov"].reshape(n,24)-mean
    if marginal:
        other = H0[:,:,[0,2,3]]
        S = cov+other@other.transpose(0,2,1)
    else:
        S = np.broadcast_to(cov,(n,24,24))
    direction = np.linalg.solve(S,h[...,None])[...,0]
    d = np.maximum(0.,(h*direction).sum(1))
    b = (r*direction).sum(1)
    log = .5*(b*b/(1.+d)-np.log1p(d))
    return log,d,b


def features(x,mean,cov):
    share,ok = information(x["V"])
    u,d,b = likelihood(x,mean,cov,False)
    v,z,p = likelihood(x,mean,cov,True)
    values = x["ext"]
    amp = np.column_stack([np.arcsinh(abs(values)/.01),np.arcsinh(x["quality"][:,0]/.01)])
    extra = [x["quality"][:,1:],share,np.log1p(d),np.log1p(z),np.arcsinh(u),np.arcsinh(v),
             np.arcsinh(abs(b)),np.arcsinh(abs(p)),np.arcsinh(p*np.sign(values)),
             np.log1p(np.mean(x["innov"]**2,axis=1)),np.arcsinh(x["innov"].mean(1)*np.sign(values[:,None]))]
    return amp,np.column_stack([amp,*extra]),u,v,share,ok


def logistic(a,y):
    mu = a.mean(0)
    sd = a.std(0).clip(1.e-6)
    x = np.column_stack([np.ones(len(a)),(a-mu)/sd])
    penalty = .001*np.r_[0.,np.ones(a.shape[1])]
    def value(w):
        z = x@w
        loss = (np.logaddexp(0.,z)-y*z).mean()+.5*(penalty*w*w).sum()
        return loss,x.T@(expit(z)-y)/len(x)+penalty*w
    result = minimize(value,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1.e-12})
    assert result.success and np.isfinite(result.x).all()
    return np.vstack((mu,sd,result.x[1:])),float(result.x[0])


def apply(x,model):
    (center,scale,w),bias = model
    return expit(((x-center)/scale)@w+bias)


def verify():
    rng = np.random.default_rng(3822)
    v = rng.normal(size=(64,8,3,4))
    x = dict(V=v,ext=np.zeros(64),innov=rng.normal(size=(64,8,3)))
    a = rng.normal(size=(24,24))
    R = np.eye(24)+a@a.T
    log,_,_ = likelihood(x,np.zeros(24),R,True)
    H = v.reshape(64,24,4)
    W = H[:,:,[0,2,3]]
    S = R+W@W.transpose(0,2,1)
    def score(m):
        r = x["innov"].reshape(64,24)
        return -.5*(np.linalg.slogdet(m)[1]+(np.linalg.solve(m,r[...,None])[...,0]*r).sum(1))
    check = score(S+H[:,:,1:2]@H[:,:,1:2].transpose(0,2,1))-score(S)
    np.testing.assert_allclose(log,check,rtol=1e-10,atol=1e-10)
    v[...,1]=0
    assert not likelihood(x,np.zeros(24),R,True)[0].any()
    return float(abs(log-check).max())


def fit(net):
    mean,cov = noise(net)
    parts = [compute(net,k)for k in FIT]
    x = {k:np.concatenate([m0[k]for m0 in parts])for k in parts[0]}
    y = (np.concatenate([truth(k)for k in FIT])!=0).astype("d")
    a,b,*_ = features(x,mean,cov)
    return mean,cov,logistic(a,y),logistic(b,y),float(y.mean())


def run(seed):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.095)
    net = m.fetch("joint",seed)
    err = verify()
    compute(net,PILOT)
    print("verified",seed,err,flush=True)
    mean,cov,small,large,prior = fit(net)
    pars = HOME/f"calibration_{seed}.npz"
    save(pars,mean=mean,cov=cov,small=small[0],large=large[0],bias=np.array([small[1],large[1],prior]))
    meta = dict(code=signed(__file__,m.__file__),inputs=sha(HOME/"inputs.json"),seed=seed,prior=prior,
                likelihood_check=err,model=sha(D/"models"/f"joint_{seed}.pt"),calibration=sha(pars),files={})
    for tag in EVAL:
        x = compute(net,tag)
        a,b,u,v,share,ok = features(x,mean,cov)
        amp = abs(x["ext"])
        odds = np.log(prior/(1.-prior))
        gates = np.stack((np.ones(len(a)),np.zeros(len(a)),amp>.015,amp**2/(amp**2+.015**2),
                        expit(u+odds),expit(v+odds),apply(a,small),apply(b,large)),1)
        assert ((gates>=0)&(gates<=1)).all()
        p = HOME/f"{tag}_{seed}.npz"
        save(p,on=x["on"].astype("f")*SCALE,off=x["off"].astype("f")*SCALE,ext=x["ext"],gate=gates,
             share=share,valid=ok)
        meta["files"][tag]=sha(p)
        print(tag,seed,flush=True)
    write(HOME/f"lock_{seed}.json",meta)


if __name__=="__main__":
    run(int(sys.argv[1]))
