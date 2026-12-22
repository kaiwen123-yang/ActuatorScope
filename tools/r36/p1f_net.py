"""Only reset-independent calibration trials are exchangeable. The ten packets inside a trial stay ordered."""
from pathlib import Path
import os,sys,time,math,json
import numpy as np
from scipy.special import expit,logsumexp
import torch as t
from torch import nn
import torch.nn.functional as F
import p1_data as a,p1_net as old,p1b_net as b,p1_physics as ph
H=a.co.RUN/'p1f'
for sub in ('data','logs','models','reports','state'):(H/sub).mkdir(parents=True,exist_ok=True)
MODES=('signed','plain','noalign','pool','gru')
ROOTS=(391042,391043,391044,391045)
D=old.D
def sources():
    return [*b.sources(),a.hashfile(__file__),a.hashfile(a.co.TOP/'experiments/r36/p1d_review.md')]
def spike(d):
    ll=d['profile'].astype(float).sum(1)
    lr=np.log(a.RATE[1:])
    lp=-.5*((lr+.2)/.46)**2;lp-=logsumexp(lp)
    rho=expit(ll[:,0]-logsumexp(ll[:,1:]+lp,axis=1)-np.log(7.))
    prior=ph.physical(d['context'],d['profile'],d['evidence'])['model_avg']
    out=prior*(1-rho[:,None]);out[:,-1]+=rho
    assert np.isfinite(out).all() and np.min(out)>=0.
    return (out/out.sum(1,keepdims=True)).astype('f')
def sig(mode,seed):
    return dict(code=sources(),mode=mode,seed=seed,steps=b.STEPS,batch=b.BATCH,
           files=[a.hashfile(a.manifest(q))for q in ('train','valid')])
def path(mode,seed):return H/'models'/f'{mode}_{seed}.pt'
class SetLayer(old.Layer):
    def forward(self,x):
        q,k,v=self.ports(self.ln(x)).reshape(len(x),9,3,4,24).permute(2,0,3,1,4).unbind(0)
        y=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=False).transpose(1,2).reshape(len(x),9,D))
        return y+self.ff(y)
class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.elem=nn.Sequential(old.dense(47,256,256),nn.LayerNorm(256),old.dense(256,256,192))
        self.decoder=nn.Sequential(nn.LayerNorm(384),old.dense(384,320,4))
        z=self.decoder[-1][-1]
        nn.init.zeros_(z.bias);nn.init.zeros_(z.weight)
    def forward(self,x):
        h=self.elem(x)
        return self.decoder(t.cat([h[:,:8].mean(1),h[:,8]],1))
def build(mode,device):
    assert mode in MODES
    model=b.Correction(mode if mode!='pool' else 'small')
    if mode=='pool':model.core=Pool()
    elif mode!='gru':
        model.core.stack=nn.Sequential(*[SetLayer()for _ in range(3)])
        model.core.time.requires_grad_(False)
        with t.no_grad():model.core.time.zero_()
    return model.to(device)
def ready(mode,seed,dev):
    payload=t.load(path(mode,seed),map_location=dev,weights_only=True)
    assert payload['signature']==sig(mode,seed)and payload['step']==b.STEPS
    model=build(mode,dev);model.load_state_dict(payload['net'])
    return model.eval(),payload
def data(tag,device):
    d=a.read(tag)
    X=t.tensor(old.select(d),device=device)
    J=t.tensor(d['load'],device=device)
    q=d['truth'][...,0]
    y=t.tensor((q[:,1:,1:]-q[:,1:,:1]).reshape(len(q),-1)*10.,device=device)
    w=t.tensor(spike(d),device=device)
    return X,w,J,y,b.features(w)
def fit(mode,seed):
    old.setup(seed);dev='cuda'
    assert seed in a.SEEDS
    f=path(mode,seed)
    if f.exists():ready(mode,seed,dev);return
    tr=data('train',dev);va=data('valid',dev);bank=old.templates(dev)
    net=build(mode,dev);opt=t.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.04,fused=True)
    gen=t.Generator(device=dev).manual_seed(718+seed)
    st=sig(mode,seed);part=f.with_suffix('.resume')
    start=0;hist=[];duration=0.
    if part.exists():
        cp=t.load(part,map_location=dev,weights_only=True)
        assert cp['signature']==st
        net.load_state_dict(cp['net']);opt.load_state_dict(cp['opt']);gen.set_state(cp['rng'].cpu())
        start=cp['step'];hist=cp['curve'];duration=cp['elapsed']
    tic=time.monotonic();acc=[]
    for i in range(start,b.STEPS):
        opt.param_groups[0]['lr']=.00035*min(1.,(i+1)/128)*(.06+.47*(1.+math.cos(math.pi*i/b.STEPS)))
        ix=t.randint(len(tr[0]),(b.BATCH,),device=dev,generator=gen)
        L,u=b.loss(net,tuple(x[ix]for x in tr),bank)
        opt.zero_grad(set_to_none=True);L.backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        acc.append(t.cat([u,g.detach()[None]]))
        if (i+1)%256==0:
            with t.no_grad():v=b.loss(net,va,bank)[1]
            h=t.stack(acc);acc=[]
            assert t.isfinite(h).all() and t.isfinite(v).all() and h[:,-1].max()>0 and st==sig(mode,seed)
            hist.append([i+1,h.mean(0).cpu().tolist(),v.cpu().tolist()])
            obj=dict(signature=st,net=net.state_dict(),curve=hist,step=i+1,elapsed=duration+time.monotonic()-tic,
                     count=sum(x.numel()for x in net.parameters() if x.requires_grad),peak=t.cuda.max_memory_allocated())
            print('STEP',mode,seed,i+1,obj['count'],hist[-1][2],round(obj['elapsed'],2),flush=True)
            if i+1==b.STEPS:
                old.save(f,obj);ready(mode,seed,dev)
                receipt={k:obj[k]for k in ['signature','step','count','elapsed','peak']}
                a.safe_json(f.with_suffix('.json'),dict(**receipt,valid=hist[-1][-1],sha=a.hashfile(f)))
            else:old.save(part,dict(**obj,opt=opt.state_dict(),rng=gen.get_state()))
def smoke():
    old.setup(4111);batch=data('pilot','cpu');x,w,j,y,phi=batch
    bank=old.templates('cpu')
    for k in MODES:
        m=build(k,'cpu')
        t.testing.assert_close(m(x,w,phi),w,atol=2.e-6,rtol=1.e-6)
        val,_=b.loss(m,batch,bank);val.backward()
        assert t.isfinite(val)
        with t.no_grad():
            for param in m.parameters():
                if param.requires_grad and param.grad is not None:param.sub_(param.grad*.7)
            y0=m(x,w,phi);y1=m(x[:,[7,6,5,4,3,2,1,0,8]],w,phi)
            if k!='gru':t.testing.assert_close(y0,y1,atol=2.e-6,rtol=1.e-5)
            print(k,float((y0-y1).abs().max()),float((y0-w).abs().max()))
            assert float((y0-w).abs().max())>0.
if __name__=='__main__':
    a.co.verify()
    if sys.argv[1]=='smoke':smoke()
    else:fit(sys.argv[1],int(sys.argv[2]))
