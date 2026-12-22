"""Ablate only history readout and relaxation distribution. No action truth in forward."""
from pathlib import Path
import time,sys,os,math
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F
import p1_data as p

MODES=('signed','plain','wrong','gru','mlp','raw','mse','noalign','nomemory')
STEPS=2560
BATCH=384
D=96
N=101
def net_signature():
    return [*p.sources(),p.hashfile(__file__)]
def select(data):
    # Stand-alone inference boundary. 8 past reversals and one query condition.
    c=data['context'];a=data['obs'];v=data['evidence']
    p.check(c.shape[1:]==(9,5) and a.shape[1:]==(9,32) and v.shape[1:]==(9,10),'schema')
    p.check(not a[:,8].any() and not v[:,8,:6].any(),'future packet or feature')
    return np.concatenate([c,a,v],-1).astype('f')
def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.set_float32_matmul_precision('high')
    if t.cuda.is_available():
        t.cuda.set_per_process_memory_fraction(.105)
        t.backends.cudnn.allow_tf32=True
def dense(d,h,o):return nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,o))
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(D);self.ports=nn.Linear(D,3*D)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),dense(D,3*D,D))
    def forward(self,x):
        q,k,v=self.ports(self.ln(x)).reshape(len(x),9,3,4,24).permute(2,0,3,1,4).unbind(0)
        h=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(len(x),9,D))
        return h+self.ff(h)
class History(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.input=nn.Linear(47,D)
        self.time=nn.Parameter(.02*t.randn(9,D))
        if kind=='gru':
            self.rnn=nn.GRU(D,122,3,batch_first=True)
            self.bridge=nn.Linear(122,D)
        elif kind=='mlp':
            self.stack=nn.Sequential(nn.LayerNorm(D*9),dense(D*9,160,D*9))
        else:self.stack=nn.Sequential(*[Layer()for _ in range(3)])
        self.project=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,3*D))
        self.combine=nn.Sequential(nn.LayerNorm(2*D),dense(2*D,D,N))
    def forward(self,x):
        # Only calibrations have responses. Last slot is the query with zero responses.
        if self.kind=='raw':
            x=t.cat([x[...,:37],t.zeros_like(x[...,37:])],-1)
        if self.kind=='nomemory':
            # Matched architecture with completed calibration features erased.
            x=t.cat([t.zeros_like(x[:,:8]),t.cat([x[:,8:,:5],t.zeros_like(x[:,8:,5:])],2)],1)
        h=self.input(x)+self.time
        if self.kind=='gru':h=self.bridge(self.rnn(h)[0])
        elif self.kind=='mlp':h=h+self.stack(h.flatten(1)).reshape(-1,9,D)
        else:h=self.stack(h)
        q,k,v=self.project(h).reshape(-1,9,3,4,24).permute(2,0,3,1,4).unbind(0)
        logits=(k[:,:,:8]*q[:,:,8:]).sum(-1)/math.sqrt(24.)
        att=logits.softmax(-1)
        if self.kind in ('signed','wrong','mse','noalign'):
            # Reliability-weighted signed projection, conditioned only on past events.
            w=x[:,:8,41]
            if self.kind=='wrong':w=w.roll(3,1)
            if self.kind=='noalign':w=w.mean(1,keepdim=True).expand_as(w)
            att=att+w[:,None,:]
        read=(att[...,None]*v[:,:,:8]).sum(2).flatten(1)
        return self.combine(t.cat([h[:,-1],read],-1)).float()

def templates(device):
    a=p.tables()[0][:,::2,1:,1:,:,0]
    # q(action) - q(weak), both under the same surviving state. Units 0.1 degree.
    return t.tensor((a-p.tables()[0][:,::2,1:,:1,:,0]).reshape(5,N,-1)*10,
                    dtype=t.float32,device=device).contiguous()
def dataset(tag,device):
    raw=p.read(tag)
    X=t.tensor(select(raw),device=device)
    Ji=t.tensor(raw["load"],device=device)
    a=raw['truth'][...,0]
    target=t.tensor(((a[:,1:,1:]-a[:,1:,:1])*10).reshape(len(a),-1),device=device)
    return X,Ji,target
def score_terms(probs,J,Y,bank):
    grid=bank[J]
    mu=t.bmm(probs[:,None],grid).squeeze(1)
    # Scalar marginals of displacement are decreasing in the common gamma index.
    # Energy distance uses half the pairwise distance via cumulative weights.
    diff=(mu-Y).square().mean(1)
    crps0=(grid-Y[:,None]).abs().mean(2)
    half=(grid.mean(2)*(1.-2.*probs.cumsum(1)+probs))
    crps=(probs*(crps0-half)).sum(1)
    return diff,crps
def target(model,batch,bank):
    x,j,y=batch
    with t.autocast('cuda',dtype=t.bfloat16,enabled=x.is_cuda):
        logits=model(x)
    probs=logits.softmax(-1)
    diff,crps=score_terms(probs,j,y,bank)
    loss=diff.mean()+(.0 if model.kind=='mse' else .12)*crps.mean()
    return loss,t.stack([loss.detach(),diff.detach().mean().sqrt(),crps.detach().mean()])
def path(kind,seed):return p.HOME/'models'/f'{kind}_{seed}.pt'
def signature(kind,seed):
    return dict(code=net_signature(),data=[p.hashfile(p.manifest(q))for q in ('train','valid')],
                kind=kind,seed=int(seed),steps=STEPS,batch=BATCH)
def save(file,record):
    tmp=file.with_suffix('.'+str(os.getpid())+'.tmp')
    t.save(record,tmp);tmp.replace(file)
def load(kind,seed,device):
    obj=t.load(path(kind,seed),map_location=device,weights_only=True)
    p.check(obj['signature']==signature(kind,seed) and obj['step']==STEPS,'weight signature')
    net=History(kind).to(device)
    net.load_state_dict(obj['net'])
    return net.eval(),obj
def validate(net,valid,bank):
    with t.no_grad():
        return target(net,valid,bank)[1].cpu().tolist()
def train(seed,kinds):
    p.co.verify();setup(seed)
    device='cuda'
    trainset=dataset('train',device);valid=dataset('valid',device)
    bank=templates(device)
    for kind in kinds:
        p.check(kind in MODES and seed in p.SEEDS,'training request')
        dest=path(kind,seed)
        if dest.exists():
            load(kind,seed,device);print('REUSE',dest.name,flush=True);continue
        sig=signature(kind,seed)
        t.manual_seed(seed)
        net=History(kind).to(device)
        opt=t.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.02,fused=True)
        gen=t.Generator(device=device).manual_seed(718+seed)
        resume=dest.with_suffix('.resume')
        start=0;history=[];elapsed=0.
        if resume.exists():
            snapshot=t.load(resume,map_location=device,weights_only=True)
            p.check(snapshot['signature']==sig,'resume signature')
            net.load_state_dict(snapshot['net']);opt.load_state_dict(snapshot['opt'])
            gen.set_state(snapshot['rng'].cpu());start=snapshot['step']
            elapsed=snapshot['elapsed'];history=snapshot['curve']
            print('RESUME',kind,seed,start,flush=True)
        count=sum(x.numel() for x in net.parameters())
        t.cuda.reset_peak_memory_stats()
        begin=time.monotonic();acc=[]
        for i in range(start,STEPS):
            opt.param_groups[0]['lr']=.00055*min(1.,(i+1)/128)*(.06+.47*(1+math.cos(math.pi*i/STEPS)))
            idx=t.randint(len(trainset[0]),(BATCH,),generator=gen,device=device)
            loss,metrics=target(net,tuple(a[idx] for a in trainset),bank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            acc.append(t.cat([metrics,norm.detach()[None]]))
            if (i+1)%256==0 or i==STEPS-1:
                tr=t.stack(acc);acc=[]
                p.check(bool(t.isfinite(tr).all()) and bool(tr[:,-1].max()>0),'train loss or gradient')
                m=validate(net,valid,bank)
                p.check(np.isfinite(m).all() and signature(kind,seed)==sig,'validation or version')
                history.append([i+1,tr.mean(0).cpu().tolist(),m])
                seconds=elapsed+time.monotonic()-begin
                item=dict(signature=sig,step=i+1,net=net.state_dict(),curve=history,
                          elapsed=seconds,count=count,peak=t.cuda.max_memory_allocated(),gpu=t.cuda.get_device_name())
                print('STEP',kind,seed,i+1,count,np.round(m,6),round(seconds,2),item['peak'],flush=True)
                if i+1==STEPS:
                    save(dest,item)
                    load(kind,seed,device)
                    p.safe_json(dest.with_suffix('.json'),dict(signature=sig,count=count,steps=i+1,
                               seconds=seconds,peak=item['peak'],loss=m,sha=p.hashfile(dest)))
                else:save(resume,dict(item,opt=opt.state_dict(),rng=gen.get_state()))
def smoke():
    setup(4111)
    dev='cuda' if t.cuda.is_available() else 'cpu'
    d=p.read('pilot')
    a=select(d);no={k:d[k].copy() for k in ('context','obs','evidence')}
    np.testing.assert_array_equal(a,select(no))
    poison=d.copy()
    for k in ('law','truth','survive','packet','profile','ids'):poison[k]=None
    np.testing.assert_array_equal(a,select(poison))
    bank=templates(dev)
    p.check(bool((bank[:,1:]-bank[:,:-1]).max()<1.e-5),'nonmonotone')
    batch=tuple(v[:16]for v in dataset('pilot',dev))
    weights=t.rand(16,N,device=dev).softmax(1)
    d0,c=score_terms(weights,*batch[1:],bank)
    test=bank[batch[1]]
    brute=((test-batch[2][:,None]).abs().mean(2)*weights).sum(1)-.5*(
        (test[:,:,None]-test[:,None,:]).abs().mean(-1)*weights[:,:,None]*weights[:,None,:]).sum((1,2))
    t.testing.assert_close(c,brute,atol=1e-5,rtol=2e-5)
    print('CRPS error',float(abs(c-brute).max()))
    for mode in MODES:
        net=History(mode).to(dev)
        loss,m=target(net,batch,bank);loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.)
        p.check(bool(grad>0) and bool(t.isfinite(grad)) and bool(t.isfinite(m).all()),'smoke '+mode)
        print('SMOKE',mode,sum(h.numel()for h in net.parameters()),float(m[0]),float(grad))
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:train(int(sys.argv[1]),sys.argv[2:])
