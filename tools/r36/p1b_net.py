"""P1B. Identity-initialized corrections on the physical probability measure."""
import json,sys,time,math,os
import numpy as np
import torch as t
from torch import nn
import p1_data as a,p1b_data as b,p1_net as old

H=b.FOLDER
MODES=('signed','plain','wrong','gru','mlp','noalign','squared','small','unstructured')
STEPS=old.STEPS;BATCH=old.BATCH
def sources():
    return [*b.src(),a.hashfile(old.__file__),a.hashfile(__file__)]
def signature(kind,seed):
    return dict(code=sources(),data=[a.hashfile(H/'data'/('prior_'+q+'.npz'))for q in ('train','valid')],
              mode=kind,seed=seed,steps=STEPS,batch=BATCH)
def path(kind,seed):return H/'models'/f'{kind}_{seed}.pt'

def inputs(tag,device):
    d=b.get(tag)
    return (t.tensor(old.select(d),device=device),
            t.tensor(b.prior(tag),device=device),t.tensor(d['load'],device=device))
def trainset(tag,device):
    x,phys,j=inputs(tag,device)
    z=b.get(tag)['truth'][...,0]
    y=t.tensor((z[:,1:,1:]-z[:,1:,:1]).reshape(len(z),-1)*10.,device=device)
    return x,phys,j,y
def features(w):
    u=t.linspace(0,1,101,device=w.device)
    mu=(w*u).sum(1,keepdim=True)
    sd=((w*(mu-u)**2).sum(1,keepdim=True)+.0025).sqrt()
    z=((u-mu)/sd).clamp(-4,4)
    # Bounded tilt of the probability law, shared by all candidate continuations.
    return t.stack([z,(z*z-1).clamp(-1,4),u.expand_as(w),((u-.85)*12).tanh().expand_as(w)],1)

class Correction(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.raw=kind=='unstructured'
        n=101 if self.raw else 4
        if kind=='small':
            self.core=nn.Sequential(nn.Flatten(),old.dense(9*47,48,n))
            final=self.core[-1][-1]
        else:
            self.core=old.History('signed' if kind in ('squared','unstructured') else kind)
            self.core.combine[-1][-1]=nn.Linear(old.D,n)
            final=self.core.combine[-1][-1]
        nn.init.zeros_(final.weight);nn.init.zeros_(final.bias)
    def forward(self,x,w,phi):
        with t.autocast('cuda',dtype=t.bfloat16,enabled=x.is_cuda):
            out=self.core(x).float()
        val=out if self.raw else (out[:,:,None]*phi).sum(1)
        w=w*t.exp(3.*(val/3.).tanh())
        return w/w.sum(1,keepdim=True)

def load(kind,seed,device):
    u=t.load(path(kind,seed),map_location=device,weights_only=True)
    a.check(u['signature']==signature(kind,seed) and u['step']==STEPS,'weights')
    net=Correction(kind).to(device)
    net.load_state_dict(u['net'])
    return net.eval(),u
def loss(net,batch,bank):
    x,pr,j,y,phi=batch
    post=net(x,pr,phi)
    q,c=old.score_terms(post,j,y,bank)
    metric=(q+.000001).sqrt().mean()
    term=metric+.08*c.mean() if net.kind!='squared' else q.mean()+.12*c.mean()
    return term,t.stack([term.detach(),metric.detach(),c.mean().detach()])
def pack(tag,device):
    d=trainset(tag,device)
    return (*d,features(d[1]))
def train(kind,seed):
    assert kind in MODES and seed in a.SEEDS
    a.co.verify();old.setup(seed)
    mode='cuda';target=path(kind,seed)
    if target.exists():load(kind,seed,mode);return
    tr=pack('train',mode);va=pack('valid',mode);bank=old.templates(mode)
    net=Correction(kind).to(mode)
    with t.no_grad():
        t.testing.assert_close(net(va[0],va[1],va[-1]),va[1],atol=2.e-6,rtol=1e-6)
    opt=t.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.04,fused=True)
    sig=signature(kind,seed);gen=t.Generator(device='cuda').manual_seed(718+seed)
    tmp=target.with_suffix('.resume')
    curve=[];start=0;seconds=0.
    if tmp.exists():
        cp=t.load(tmp,map_location=mode,weights_only=True)
        assert cp['signature']==sig
        net.load_state_dict(cp['net']);opt.load_state_dict(cp['opt'])
        gen.set_state(cp['rng'].cpu());start=cp['step'];curve=cp['curve'];seconds=cp['elapsed']
    tic=time.monotonic();hist=[]
    for k in range(start,STEPS):
        opt.param_groups[0]['lr']=.00035*min(1.,(k+1)/128)*(.06+.47*(1+math.cos(math.pi*k/STEPS)))
        ix=t.randint(len(tr[0]),(BATCH,),device=mode,generator=gen)
        L,v=loss(net,tuple(q[ix]for q in tr),bank)
        opt.zero_grad(set_to_none=True);L.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();hist.append(t.cat([v,norm.detach()[None]]))
        if (k+1)%256==0:
            with t.no_grad():vs=loss(net,va,bank)[1]
            hs=t.stack(hist);hist=[]
            assert t.isfinite(hs).all() and hs[:,-1].max()>0 and t.isfinite(vs).all() and sig==signature(kind,seed)
            curve.append([k+1,hs.mean(0).cpu().tolist(),vs.cpu().tolist()])
            obj=dict(signature=sig,step=k+1,curve=curve,net=net.state_dict(),count=sum(z.numel()for z in net.parameters()),
                     elapsed=seconds+time.monotonic()-tic,peak=t.cuda.max_memory_allocated())
            print('STEP',kind,seed,k+1,np.round(curve[-1][2],6),round(obj['elapsed'],2),flush=True)
            if k+1==STEPS:
                old.save(target,obj);load(kind,seed,mode)
                meta={k:obj[k] for k in ['signature','count','step','elapsed','peak']}
                a.safe_json(target.with_suffix('.json'),dict(**meta,sha=a.hashfile(target),valid=curve[-1][2]))
            else:old.save(tmp,dict(**obj,opt=opt.state_dict(),rng=gen.get_state()))
def smoke():
    old.setup(4111)
    h=pack('pilot','cuda');bank=old.templates('cuda')
    for mode in MODES:
        net=Correction(mode).cuda()
        p=net(h[0],h[1],h[-1])
        t.testing.assert_close(h[1],p,atol=2e-6,rtol=1e-6)
        term,_=loss(net,h,bank);term.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),5.)
        assert norm>0 and t.isfinite(norm)
        print(mode,float(norm),sum(a.numel()for a in net.parameters()))
    d=b.get('pilot')
    masked={k:d[k]for k in ('context','obs','profile','evidence')}
    np.testing.assert_allclose(b.ph(masked),b.prior('pilot'),atol=1.e-6)
    np.testing.assert_array_equal(old.select(masked),old.select(d))
    print('CHECKED')
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:train(sys.argv[1],int(sys.argv[2]))
