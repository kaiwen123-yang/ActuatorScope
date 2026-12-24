"""Value of task-specific information. This module has no access to real future observations."""
from pathlib import Path
import sys
import numpy as np
import torch as t
from scipy.special import softmax

from base37 import D,SCALE,UNIT,SIGMA,metrics,rms,load,save,get,sha,sign,write
import draw37 as draw
import laws37 as laws
import bank37 as bank
import feedback37 as fb
from mpc37 import loadnet,params

R=D/'information'
PREFIX=5
H=10
PROBES=np.array([[0,0,0,0,0],[1,.45,-.45,0,0],[-1,-.45,.45,0,0],
                 [0,0,1,.45,-.45],[0,0,-1,-.45,.45],[.5,.225,-.225,0,0],
                 [-.5,-.225,.225,0,0]],dtype='d')*.014
EDITS=np.array([0.,-.004,.004,-.010,.010,-.021,.021,-.034,.034])
UNCERTAINTY=np.array([.002,.055,.048])
POST=('active','task','masked','wait','entropy','fixed','low','benefit')
READS=(0,1,2,5)


def program(tag,commands):
    n=len(commands)
    raw=np.broadcast_to(PROBES,(n,*PROBES.shape))
    previous=commands[:,-1,None]
    seq=[]
    for k in range(PREFIX):
        current=np.clip(raw[:,:,k],previous-laws.CONTINUE.slew,previous+laws.CONTINUE.slew)
        seq.append(current)
        previous=current
    gen=np.random.default_rng([draw.SET[tag][0],3719])
    goal=gen.uniform(.025,.075,(n//2,1))*gen.choice([-1.,1.],(n//2,1))
    target=draw.duplicate(goal)*np.minimum(1.,np.arange(1,H+1)[None,:]/3.)
    return np.stack(seq,-1),target


def virtual(name,model,b,probe,ref):
    """Common probe actions, then one feedback policy per world and intervention."""
    n,p,l=probe.shape
    act=len(EDITS)
    state=fb.history(model,b)
    mass=fb.weights(name,model,state)
    k=8 if fb.multiple(name,model)else 1
    scale=probe.new_tensor(SCALE)
    state=fb.branch_state(state,p)
    xs,ms,delay=[fb.tiles(b[m],p)for m in ('xs','ms','delay')]
    prefix=[]
    for cmd in probe.flatten(0,1).unbind(-1):
        state,xs,delay,pred=fb.one_step(name,model,state,xs,ms,delay,
                                        cmd[:,None].expand(-1,k),scale)
        prefix.append(pred)
    wave=t.stack(prefix,2).unflatten(0,(n,p))
    after=fb.branch_state(state,act)
    xs,ms,delay=[fb.tiles(v,act)for v in (xs,ms,delay)]
    sense=fb.tiles(laws.quantized(pred[...,:3]),act)
    previous=delay[:,1,:k]
    mem=t.zeros_like(previous)
    coeff=params(n*p*act,probe.device)[:,None]
    edits=probe.new_tensor(EDITS)[None,None,:].expand(n,p,act).reshape(-1,1)
    target=fb.tiles(ref,p*act)
    rows=[]
    for j in range(H):
        u,mem=laws.action(sense,target[:,j,None],mem,previous,coeff,edits if j==0 else 0.)
        after,xs,delay,y=fb.one_step(name,model,after,xs,ms,delay,u,scale)
        sense=laws.quantized(y[...,:3])
        previous=u
        rows.append(y)
    end=t.stack(rows,2).unflatten(0,(n,p,act))
    return wave,end,mass


def relative_risk(wave,end,target):
    n,p,k,l,_=wave.shape
    begin=wave[:,:,:, :,3:6]
    later=end[...,3:6]
    ref=target[:,None,None,None,:]
    task=metrics(later,ref)
    start=np.broadcast_to(begin[:,:,None],(*later.shape[:-2],l,3))
    full=np.concatenate([start,later],-2)
    complete=metrics(full,np.pad(ref,[(0,0)]*4+[(l,0)]))
    # n, probe, world, action, nine fields (whole task cost, then 8 burdens)
    return np.concatenate((complete[...,:1],task[...,1:],complete[...,1:]),-1).transpose(0,1,3,2,4)


def posterior(predicted,prior,observed):
    """Observed [N,P,O,t,3]. O indexes hypothetical packets, never a true mechanism."""
    n,p,k,l,_=predicted.shape
    delta=(observed[:,:,:,None]-predicted[:,:,None,:,:observed.shape[3]])/UNCERTAINTY
    loss=np.log1p(.5*delta**2).sum((-2,-1))/2.
    return softmax(np.log(prior[:,None,None,:].clip(1.e-30))-loss,axis=-1)


def select(weights,values):
    # Minimize full tracking subject to eight relative constraints against the same prefix.
    p=np.einsum('npij,npjaf->npiaf',weights,values,optimize=True)
    diff=p-p[:,:,:,:1]
    good=(diff[...,1:]<=1.e-7).all(-1)&(diff[...,0]<-.01)
    good[...,0]=True
    return np.where(good,p[...,0],np.inf).argmin(-1)


def policy(predicted,prior,values):
    """Indices in score tables are predicted worlds used only to integrate over possible observations."""
    sim=np.rint(predicted/UNIT)*UNIT
    post=posterior(predicted,prior,sim)
    n,p,k,_=post.shape
    ii,jj,kk=np.indices((n,p,k))
    def cost_of(w):
        a=select(w,values)
        cost=values[ii,jj,kk,a]
        return (cost*prior[:,None,:,None]).sum(2),a
    informed,a=cost_of(post)
    passive,b=cost_of(np.broadcast_to(prior[:,None,None,:],post.shape))
    info=passive[...,0]-informed[...,0]
    relative=informed-informed[:,:1]
    # Earlier versions could favor arbitrary confidence. Here gain is in mrad.
    possible=(relative[...,1:]<=1.e-7).all(-1)&(relative[...,0]<-.01)
    possible[:,0]=True
    task=np.where(possible,informed[...,0],np.inf).argmin(1)
    # Credit only additional information over waiting. An action that moves the
    # plant favorably on its own receives no fictitious information credit.
    price=np.maximum(0.,passive[...,0]-passive[:,:1,0])
    net=info-info[:,:1]-price
    pidx=np.where(possible&(net>.01),net,0.).argmax(1)
    ent=lambda w:-(w*np.log(w.clip(1.e-30))).sum(-1)
    reduction=ent(prior)[:,None]-(ent(post)*prior[:,None]).sum(-1)
    return dict(active=pidx,task=task,masked=passive[...,0].argmin(1),
                wait=np.zeros(n,int),entropy=reduction.argmax(1),fixed=np.ones(n,int),
                low=np.full(n,5),benefit=informed[...,0].argmin(1),
                expected=info,net=net,forecast=informed,prior_action=b[...,0],
                contingent=a,entropy_gain=reduction)


@t.inference_mode()
def predict(tag,name,seed):
    model=loadnet(name,seed)
    visible=draw.basic_paths(tag)[0]
    b=fb.read_bank(tag)
    cmd=load(visible,'commands')['commands']
    actions,target=program(tag,cmd)
    out=[]
    for start in range(0,len(cmd),128):
        sl=slice(start,start+128)
        inputs=fb.tensor_bank(b,start,start+128)
        p=bank.tensor(actions[sl])
        r=bank.tensor(target[sl])
        wave,end,weights=virtual(name,model,inputs,p,r)
        if not fb.multiple(name,model):
            # A strong single-output control gets the same physical support. Recenter
            # branch deviations on its neural mean, rather than assigning zero uncertainty.
            v,q,weights=virtual('cloud',None,inputs,p,r)
            wave=wave+v-(v*weights[:,None,:,None,None]).sum(2,keepdim=True)
            end=end+q-(q*weights[:,None,None,:,None,None]).sum(3,keepdim=True)
        y=wave.cpu().numpy().astype('d')
        price=relative_risk(y,end.cpu().numpy().astype('d'),target[sl])
        out.append((y[...,:3],price,weights.cpu().numpy().astype('d')))
    predicted,values,prior=[np.concatenate(items) for items in zip(*out)]
    prior/=prior.sum(-1,keepdims=True)
    plan=policy(predicted,prior,values)
    assert np.isfinite(values).all() and np.isfinite(predicted).all()
    if tag=='acquire_future':
        for v in [predicted,values,prior,*[plan[k]for k in POST]]:
            np.testing.assert_allclose(v[::2],v[1::2],atol=2.e-5,rtol=3.e-5)
    f=R/'forecasts'/f'{name}_{seed}_{tag}.npz'
    save(f,predicted=predicted,values=values,prior=prior,**plan)
    stamp=dict(source=sign(__file__,fb.__file__,laws.__file__),bank=sha(bank.path(tag)),
               sha=sha(f),count=len(cmd))
    if model is not None:
        if name in ('equal','gru'):
            stamp['weight']=sha(D.parent/'p1t'/'models'/f'{name}_28_{seed}.pt')
        else:
            import learn37
            stamp['weight']=sha(learn37.LOGS/(learn37.key(name,seed)+'.pt'))
    write(f.with_suffix('.json'),stamp)
    print('lock',tag,name,seed,flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    for tag in sys.argv[3:]:
        predict(tag,sys.argv[1],int(sys.argv[2]))
