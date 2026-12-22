"""P1G: transport history innovations into action-specific electromechanical contrasts."""
import os,sys,time,math,json
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F
import p1g_refine as r
from p1g_refine import p,b,T,H
MODES=('bridge','transformer','recur','gru','flat','wrong','rawgru','nobridge')
STEPS=2048
BATCH=192
D=96
OUT=[.002,.12,.06,.004,.20,.13]
STATE=[.075,3.,1.5,.075,1.5,1.5,.014,.85,3.]
def source():return [*r.src(),p.co.sha(__file__),p.co.sha(p.co.TOP/'experiments/r36/p1g_method.md')]
def stamp(tag):return [*source(),p.co.sha(r.path(tag)),p.co.sha(p.folder(tag))]
def setup(seed):
    t.set_num_threads(1);t.manual_seed(seed);t.cuda.set_per_process_memory_fraction(.126)
    t.backends.cuda.matmul.allow_tf32=False
@t.no_grad()
def transform(public,proposals):
    assert set(public)=={'commands','rx','valid','plans'} and set(proposals)=={'estimate','past','roll','broad','cost'}
    c,y,mask,plan=[T(public[k])for k in ('commands','rx','valid','plans')]
    history,fore,wide,theta,cost=[T(proposals[k])for k in ('past','roll','broad','estimate','cost')]
    n=len(y)
    # World and clock weights fixed once per history. No candidate-dependent fitting.
    base=fore[:,:4].mean(1)
    ref=history[:,:4].mean(1)
    sig=T(STATE);scale=T(OUT)
    sensor=T([.0012,.045,.030])
    err=(y-ref[:,:,:3])*mask/sensor
    Z=(history[...,:3]-ref[:,None,:,:3])*mask[:,None]/sensor
    # Grouped robust precision. Do not add artificial evidence on masked packets.
    fac=(1.+.16*err.square()).rsqrt()
    Z=(Z*fac[:,None]).flatten(2)
    # Use one support across all horizons. Preserve signs and common world identity.
    z=Z.double()
    gram=z@z.transpose(1,2)+t.eye(16,device=z.device,dtype=z.dtype)*16
    coef=t.linalg.solve_ex(gram,z).result.float()
    key=(coef.view(n,16,48,3)*(fac*err)[:,None]).sum(-1)
    query=((fore[...,:6]-base[:,None,...,:6])/scale).flatten(2).transpose(1,2)
    trans=(query@key).reshape(n,40,6,48)
    correction=trans.sum(3)
    width=trans.abs().sum(3)
    h=t.cat([c[:,:,None]/.1,y/sig[:3],mask,ref/sig,history.std(1)/sig,
         err.asinh(),theta[:,:4].mean(1)[:,None].expand(-1,48,-1)],-1)
    assert h.shape==(n,48,35)
    stage=t.arange(1,11,device=h.device)[None,None,:,None].expand(n,4,-1,-1)/10.
    # No pooling across candidate actions or future steps.
    target=t.cat([base/sig,fore.std(1)/sig,(wide[:,:4,...,:6].mean(1)-base[...,:6])/scale,
        plan[...,None]/.1,stage],-1).reshape(n,40,26)
    inputs=t.cat([target,correction.asinh(),width.log1p()],-1)
    assert t.isfinite(h).all() and t.isfinite(inputs).all() and t.isfinite(trans).all()
    return h,inputs,trans,base[...,:6].clone()
def prepare(d,bank):
    h,q,M,anchor=transform({k:d[k]for k in ('commands','rx','valid','plans')},bank)
    return h,q,M,anchor
def blocks(d,bank,bs=512):
    out=[]
    keys=('commands','rx','valid','plans')
    for i in range(0,len(d['rx']),bs):
        out.append(prepare({k:d[k][i:i+bs] for k in keys},{k:v[i:i+bs]for k,v in bank.items()}))
    return tuple(t.cat(z,0)for z in zip(*out))

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,3*D))
        self.out=nn.Linear(D,D)
        self.ffn=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,3*D),nn.GELU(),nn.Linear(3*D,D))
    def forward(self,h):
        q,k,v=self.inp(h).reshape(len(h),48,3,6,16).permute(2,0,3,1,4).unbind()
        z=h+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(len(h),48,D))
        return z+self.ffn(z)
class Model(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.recurrent=mode in ('gru','recur','rawgru')
        self.embed=nn.Linear(35,D);self.pos=nn.Parameter(t.randn(48,D)*.025)
        if self.recurrent:
            self.encoder=nn.GRU(D,118,3,batch_first=True)
            self.project=nn.Linear(118,D)
        else:self.encoder=nn.Sequential(*[Layer()for _ in range(3)])
        # All matched models can see the same analytical projection and covariance maps.
        self.stencil=nn.Sequential(nn.Linear(48,12),nn.GELU())
        self.future=nn.Sequential(nn.Linear(38+6*12,D),nn.GELU(),nn.Linear(D,D))
        self.phase=nn.GRU(D,D,batch_first=True)
        self.keyval=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D))
        self.ask=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D))
        self.context=nn.Linear(D,D)
        self.head=nn.Sequential(nn.LayerNorm(3*D),nn.Linear(3*D,160),nn.GELU(),nn.Linear(160,6))
        nn.init.normal_(self.head[-1].weight,0,.003);nn.init.zeros_(self.head[-1].bias)
    def forward(self,h,q,M):
        n=len(h)
        if self.mode=='rawgru':
            h=t.cat([h[...,:7],t.zeros_like(h[...,7:])],2)
            q=t.cat([t.zeros_like(q[...,:24]),q[...,24:26],t.zeros_like(q[...,26:])],-1)
            M=t.zeros_like(M)
        if self.mode=='nobridge':
            M=t.zeros_like(M);q=t.cat([q[...,:26],t.zeros_like(q[...,26:])],2)
        z=self.encoder(self.embed(h)+self.pos)
        if self.recurrent:z=self.project(z[0])
        core=z[:,-1].contiguous()
        st=self.stencil(t.asinh(M*48.)).flatten(-2)
        v=self.future(t.cat([q,st],-1))
        # Recurrent path only sees the past of its own predicted intervention.
        h0=self.context(core).repeat_interleave(4,0)[None].contiguous()
        path=self.phase(v.reshape(n*4,10,D),h0)[0].reshape(n,40,D)
        key,value=self.keyval(z).view(n,48,2,6,16).permute(2,0,3,1,4).unbind()
        ask=self.ask(path).view(n,40,6,16).transpose(1,2)
        logits=(ask@key.transpose(-1,-2))*.25
        att=logits.softmax(-1)
        if self.mode in ('bridge','recur','wrong','flat'):
            zeta=M.transpose(1,2)
            if self.mode=='wrong':zeta=zeta.roll(17,-1)
            if self.mode=='flat':zeta=zeta.mean(-1,keepdim=True).expand_as(zeta)
            # Sensor innovations are signed. Gate each destination channel separately
            # using the predicted motion phase. Normalization never turns signs into probabilities.
            weight=zeta/(.05+zeta.abs().sum(3,keepdim=True))
            att=att+weight*2.*t.sigmoid(logits)
        msg=(att@value).transpose(1,2).reshape(n,40,D)
        out=self.head(t.cat([core[:,None].expand(-1,40,-1),path,msg],2)).float()
        return (4.*(out/4.).tanh()).view(n,4,10,6)
def loss(net,batch):
    h,q,M,y=batch
    with t.autocast('cuda',dtype=t.bfloat16):
        pred=net(h,q,M)
    e=pred-y
    diff=e[:,1:]-e[:,:1]
    rms=lambda z:(z.square().mean((1,2))+1.e-6).sqrt().mean()
    contrast=rms(diff[:,:,:,3])
    absolute=F.smooth_l1_loss(e,t.zeros_like(e),beta=.15)
    other=F.smooth_l1_loss(diff,t.zeros_like(diff),beta=.15)
    obj=contrast+.4*absolute+.3*other
    return obj,t.stack([obj.detach(),contrast.detach(),absolute.detach()])
def trainset(tag):
    raw=p.get(tag);bank=r.read(tag)
    h,q,M,y=blocks(raw,bank)
    label=(T(raw['truth'][...,:6])-y)/T(OUT)
    return h,q,M,label
def dest(mode,seed):return H/'models'/f'{mode}_{seed}.pt'
def signature(mode,seed):
    return dict(code=source(),mode=mode,seed=int(seed),steps=STEPS,batch=BATCH,
           train=[p.co.sha(r.path(tag).with_suffix('.json'))for tag in ('train','valid')])
def save(f,obj):
    tmp=f.with_suffix(f'.{os.getpid()}.part')
    t.save(obj,tmp);tmp.replace(f)
def load(mode,seed):
    q=t.load(dest(mode,seed),map_location='cuda',weights_only=True)
    assert q['sig']==signature(mode,seed) and q['step']==STEPS
    model=Model(mode).cuda();model.load_state_dict(q['net'])
    return model.eval(),q
def train(mode,seed):
    setup(seed);assert seed in p.SEEDS
    f=dest(mode,seed)
    if f.exists():
        load(mode,seed);return
    train=trainset('train');valid=trainset('valid')
    t.manual_seed(seed)
    model=Model(mode).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.03,fused=True)
    rng=t.Generator(device='cuda').manual_seed(seed+4123)
    sig=signature(mode,seed);part=f.with_suffix('.resume')
    start=0;hist=[];acc=[];time0=0.
    if part.exists():
        q=t.load(part,map_location='cuda',weights_only=True)
        assert q['sig']==sig
        model.load_state_dict(q['net']);opt.load_state_dict(q['opt'])
        rng.set_state(q['rng'].cpu());start=q['step'];hist=q['curve'];time0=q['duration']
    tic=time.monotonic()
    for step in range(start,STEPS):
        opt.param_groups[0]['lr']=.0004*min(1.,(step+1)/128)*(.06+.47*(1+math.cos(math.pi*step/STEPS)))
        sel=t.randint(len(train[0]),(BATCH,),generator=rng,device='cuda')
        term,m=loss(model,tuple(d[sel] for d in train))
        opt.zero_grad(set_to_none=True);term.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        acc.append(t.cat([m,norm.detach()[None]]))
        if (step+1)%256==0:
            m=t.stack(acc);acc=[]
            with t.no_grad():u=loss(model,valid)[1]
            assert t.isfinite(m).all() and t.isfinite(u).all() and float(m[:,-1].max())>0 and signature(mode,seed)==sig
            hist.append((step+1,m.mean(0).cpu().tolist(),u.cpu().tolist()))
            meta=dict(sig=sig,step=step+1,count=sum(p.numel()for p in model.parameters()),
                      peak=t.cuda.max_memory_allocated(),duration=time0+time.monotonic()-tic)
            print(mode,seed,step+1,round(meta['duration'],2),meta['peak'],hist[-1][-1],flush=True)
            item=dict(**meta,net=model.state_dict(),curve=hist)
            if step+1==STEPS:
                save(f,item);load(mode,seed)
                p.co.write(f.with_suffix('.json'),dict(**meta,valid=hist[-1][-1],sha=p.co.sha(f)))
            else:save(part,dict(**item,rng=rng.get_state(),opt=opt.state_dict()))
def smoke():
    setup(4211);raw=p.get('pilot');bank=r.read('pilot')
    inp=prepare(raw,bank)
    h0={k:v for k,v in raw.items() if k in ('commands','rx','valid','plans')}
    check=prepare(h0,bank)
    for x,y in zip(check,inp):t.testing.assert_close(x,y)
    batch=trainset('pilot')
    for k in MODES:
        net=Model(k).cuda()
        v,_=loss(net,batch);v.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
        assert t.isfinite(v) and t.isfinite(norm) and float(norm)>0
        with t.no_grad():
            sub=[t0[:32] for t0 in batch[:3]]
            a=net(*sub)
            t.testing.assert_close(a[:,1,:2],a[:,3,:2],atol=1.e-5,rtol=1.e-5)
            alt=[v.clone()for v in sub]
            for v in alt[1:]:v[:,16:20]=9.
            b1=net(*alt)
            t.testing.assert_close(a[:,1,:6],b1[:,1,:6],atol=1.e-5,rtol=1.e-5)
            t.testing.assert_close(a[:,[0,2,3]],b1[:,[0,2,3]],atol=1.e-5,rtol=1.e-5)
        print(k,float(a.abs().max()),float(norm),sum(z.numel()for z in net.parameters()),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:train(sys.argv[1],int(sys.argv[2]))
