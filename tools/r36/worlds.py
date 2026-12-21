"""Offline AS-R36B full-branch pilot. Fixed virtual probes, independent physical bank and S targets."""
from common import *
from synthetic import matrix
from scipy.linalg import expm
import torch as th
import argparse
from functools import lru_cache

N=128
REV='w36a-v1'
def gpu(a):
    return th.as_tensor(a,dtype=th.float64,device='cuda')
def param_bank(n):
    rng=np.random.default_rng(361420)
    U=lambda a,b:rng.uniform(a,b,n)
    par=np.stack([U(.0008,.002),U(.003,.013),U(80,200),U(.16,.45),U(.01,.05),U(.01,.06),
        U(.35,.95),U(10,32),U(.12,.38),U(650,1950),U(0,120)],1)
    P=gpu(np.stack([expm(.001*matrix(*p))[:5] for p in par]))
    drive=np.stack([U(1,8)*.001,rng.integers(1,6,n),U(.18,.95),U(0,.00004)/par[:,0]],1)
    return P,gpu(np.c_[par,drive])

def evolve(st,previous,goal,P,params,save_trace=False):
    # world x (parent x candidate) x continuous state. All candidates share one cut.
    k,c,vel,delay,fil,fric=[params[:,j:j+1] for j in (2,3,11,12,13,14)]
    hist=[];trace=[]
    z=st.clone()
    for t,u in enumerate(goal.unbind(0)):
        for b in range(20):
            target=th.where(b<delay,previous,u)
            z[:,:,5]+=((target-z[:,:,5])*fil).clamp(-vel,vel)
            z[:,:,:5]=th.bmm(z,P.transpose(1,2))
            z[:,:,1]-=fric*th.tanh(z[:,:,1]/.06)
            if save_trace:
                shaft=k*(z[:,:,0]-z[:,:,2])+c*(z[:,:,1]-z[:,:,3])
                trace.append(th.stack([z[:,:,2],z[:,:,4],shaft],-1))
        hist.append(z[:,:,:5].clone());previous=u
    return z,th.stack(hist,2),th.stack(trace,2) if trace else None

def outcomes(z,prev,plan,P,params):
    w,n,_=z.shape
    st=z.repeat_interleave(3,1)
    goal=plan[:,:,None].repeat(1,1,3)
    goal[0]+=gpu([0,-.02,.02])
    _,_,seq=evolve(st,prev.repeat_interleave(3),goal.flatten(1),P,params,True)
    e=seq[...,0]-plan.repeat_interleave(20,0).repeat_interleave(3,1).T
    score=th.stack([1e3*e.square().mean(-1).sqrt(),seq[...,1].abs().amax(-1),seq[...,2].abs().amax(-1)],-1)
    return score.reshape(w,n,3,3).transpose(0,1)

def encode(x,P,par):
    # All angles relative to last measured angle. First observed event initializes both sides.
    n=len(x);w=len(P)
    angle=x[...,5];observed=x[...,3];cmd=angle+x[...,1]
    st=gpu(np.zeros((w,n,6)))
    st[:,:,0]=angle[:,0];st[:,:,2]=angle[:,0];st[:,:,4]=observed[:,0];st[:,:,5]=cmd[:,0]
    cut,hist,_=evolve(st,cmd[:,0],cmd[:,1:].T,P,par)
    error=th.stack([(hist[...,0]-angle[:,1:])/.004,(hist[...,4]-observed[:,1:])/.08],-1).permute(1,2,0,3)
    score=-.65*th.log1p(error.square().sum(-1))
    w0=th.softmax(score.cumsum(1),-1)
    delta=th.diff(w0,dim=1,prepend=th.full_like(w0[:,:1],1./w))
    # Fixed virtual bracketing about the last observed command, never an actual candidate.
    probe=outcomes(cut,cmd[:,-1],cmd[:,None,-1].expand(n,3).T,P,par)
    query=((probe[:,:,2]-probe[:,:,1])/gpu([5.,.3,.2])).clamp(-8.,8.)
    message=th.bmm(delta,query)
    # Constant Value path must agree with the normalized posterior query exactly.
    check((message.sum(1)-((w0[:,-1]-1/w)[:,:,None]*query).sum(1)).abs().max().item()<1.e-9,"QKV")
    return cut,cmd[:,-1],w0[:,-1],error,message

def run(tag):
    verify();th.set_num_threads(1);th.cuda.set_per_process_memory_fraction(.40)
    data=DATA/(tag+'.npz')
    sign=dict(version=REV,code=sha(Path(__file__)),source=sha(data),physics=sha(TOP/"tools/r36/synthetic.py"))
    folder=DATA/"bank";folder.mkdir(exist_ok=True)
    out=folder/(tag+".pt")
    if out.exists():
        check(th.load(out,map_location='cpu',weights_only=True)["sig"]==sign,"stale bank")
        return
    P,par=param_bank(N)
    z=np.load(data)
    # The simulator predefines all future references. Only exogenous command increments are read.
    x=z["x"].reshape(-1,36,12,7)[:,24]
    control=z["u"].reshape(-1,36,4)[:,24:34,1]
    chunks=[]
    for first in range(0,len(x),512):
        sl=slice(first,first+512);input=gpu(x[sl])
        cut,prev,w,errors,msg=encode(input,P,par)
        plan=prev+gpu(control[sl]).cumsum(1).T
        values=outcomes(cut,prev,plan,P,par)
        if first==0:
            # Changing the actual plan must not alter any history feature or posterior.
            alt=plan.clone();alt[-1]+=.12
            check(th.isfinite(outcomes(cut,prev,alt,P,par)).all().item(),"finite")
            again=encode(input,P,par)
            for a,b in zip((cut,prev,w,errors,msg),again):th.testing.assert_close(a,b)
        chunks.append([v.float().cpu() for v in (input,w,errors,msg,values)])
        if first%2048==0: print("BANK",tag,first,len(x),flush=True)
    batch=[th.cat(k) for k in zip(*chunks)]
    check(all(th.isfinite(v).all() for v in batch),"physical bank finite")
    # Fetch reference outcomes only after the descriptors and predictions have been constructed.
    y=th.as_tensor(z["truth"],dtype=th.float32)
    tmp=out.with_suffix(".tmp")
    th.save(dict(sig=sign,pack=batch+[y],par=par.float().cpu()),tmp);tmp.replace(out)
    print("READY",tag,len(x),N,th.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=="__main__":
    for tag in ("S","dev","shift"):run(tag)
