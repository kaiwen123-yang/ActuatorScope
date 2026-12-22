"""P1H edge evidence integration. A single observation-only state for every new intervention.
Candidate simulations are never passed into the estimator; their derivatives enter the loss only.
"""
from pathlib import Path
import torch as t
from torch import nn
import torch.nn.functional as F
import json,math,time,sys,os
import numpy as np
import p1h_bank as h
from p1h_bank import H,T,p,b
MODES=('graph','gru','ordinary','wrong','point','instant','oneclock')
SEEDS=(4311,4312,4313)
STEPS=1536
BATCH=192
SCALES=[.002,.12,.06,.004,.20,.13]
def sources():return [*h.src(),p.co.sha(__file__)]
def signature(mode,seed):
    return dict(code=sources(),mode=mode,seed=seed,steps=STEPS,batch=BATCH,
          data=[p.co.sha(h.meta(h.bankfile(q)))for q in ('train','valid')])
def setup(seed):
    t.set_num_threads(1);t.manual_seed(seed)
    t.cuda.set_per_process_memory_fraction(.126);t.backends.cuda.matmul.allow_tf32=False
def features(obs,fit):
    assert set(obs)=={'rx','valid','commands'} and set(fit)=={'history','theta','cost'}
    rx,valid,cmd=[T(obs[k])for k in ('rx','valid','commands')]
    history,z,cost=[T(fit[k])for k in ('history','theta','cost')]
    # x: measured event, trial sensor residual, mechanical state estimated from same prefix.
    n=len(cmd);sc=T([.075,3.,1.5,.075,1.5,1.5,.014,.85,3.])
    residual=(rx[:,None]-history[...,:3])*valid[:,None]/T([.0012,.045,.030])
    rho=(1.+.25*residual.square()).log()
    delta=cmd-t.cat([cmd[:,:1]*0,cmd[:,:-1]],1)
    base=t.cat([cmd[...,None]/.1,delta[...,None]/.1,rx/sc[:3],valid],-1)
    arm=history[...,6]
    gap=.00025+.01075*z[:,:,2:3]
    phase=t.stack([((arm.abs()-gap)/.001).tanh(),(arm/.003).tanh(),
                 (history[...,8]/.1).tanh(),(history[...,7]*history[...,8]).asinh()],-1)
    pars=t.cat([z,T(h.ETA)[None,:,None].expand(n,-1,-1)],-1)
    x=t.cat([base[:,None].expand(-1,5,-1,-1),history/sc,phase,
           pars[:,:,None].expand(-1,-1,48,-1),residual.asinh(),rho],-1)
    assert x.shape==(n,5,48,35)
    # Soft physics baseline is a working score, not an exact parameter posterior.
    prior=(-48.*(cost-cost.min(1,keepdim=True).values)).clamp(min=-18.)
    return x,prior
def pack(tag,supervised=False):
    d=h.get(tag);q=h.get(tag,True)
    x,cost=features(b.visible(d),{k:q[k]for k in ('history','theta','cost')})
    if not supervised:return x,cost
    phys=T(q['physical']);aligned=T(q['aligned'])
    hard=T(d['truth'])
    label=T(q['label_only']) if tag in ('train','pilot')else hard
    return x,cost,phys,aligned,hard,label,T(d['aligned'])
def mlp(d,m,o):return nn.Sequential(nn.Linear(d,m),nn.SiLU(),nn.Linear(m,o))
class Votes(nn.Module):
    def __init__(self,mode):
        super().__init__();assert mode in MODES
        self.mode=mode
        i,j=t.triu_indices(5,5,1)
        self.register_buffer('i',i);self.register_buffer('j',j)
        self.register_buffer('edges',t.eye(5)[i]-t.eye(5)[j])
        if mode in ('gru','ordinary','point'):
            self.enc=nn.Linear(35,48)
            if mode=='gru':self.body=nn.GRU(48,56,2,batch_first=True)
            elif mode=='ordinary':
                self.pos=nn.Parameter(t.randn(48,48)*.02)
                self.body=nn.TransformerEncoderLayer(48,4,112,batch_first=True,dropout=0.,norm_first=True)
            else:self.body=nn.Sequential(mlp(48,296,48),nn.LayerNorm(48))
            self.out=mlp(56 if mode=='gru' else 48,72,1)
        else:
            # Mechanism-local event representation. Pair gates are symmetric in the two endpoints.
            self.enc=mlp(35,96,48)
            self.pair=nn.Sequential(nn.LayerNorm(96),mlp(96,128,52))
            self.decode=mlp(48,80,4)
            self.out=mlp(48,48,1)
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
        if hasattr(self,'decode'):
            nn.init.zeros_(self.decode[-1].weight);nn.init.zeros_(self.decode[-1].bias)
    def forward(self,x,prior):
        n=len(x)
        if self.mode in ('gru','ordinary','point'):
            z=self.enc(x).reshape(n*5,48,48)
            if self.mode=='gru':z=self.body(z)[0][:,-1]
            elif self.mode=='ordinary':z=self.body(z+self.pos).mean(1)
            else:z=self.body(z).mean(1)
            a=self.out(z).view(n,5).float()
            logit=a-a.mean(1,keepdim=True)
        else:
            u=self.enc(x)
            v,w=u[:,self.i],u[:,self.j]
            g=self.pair(t.cat([v+w,(v-w).abs()],-1)).float()
            # Positive event conductance and forgetting. Accumulated along the physical sequence.
            # First three coordinates are channel-specific. The common event gate sees loading and slip.
            reli=t.sigmoid(g[...,:3])
            hazard=.005+.08*t.sigmoid(g[...,3])
            if self.mode=='instant':hazard=hazard*0
            decay=t.exp(hazard.cumsum(2)-hazard.sum(2,keepdim=True))
            state=g[...,4:]
            # Local changes in fit residual from replacing one mechanism with its rival.
            # Opposite endpoint ordering changes the sign exactly. Equal observations give zero.
            signed=x[:,self.j,:,-3:]-x[:,self.i,:,-3:]
            if self.mode=='wrong':signed=signed.roll(13,2)
            sal=decay*reli.mean(-1)
            context=(sal[...,None]*state).sum(2)/(sal.sum(2,keepdim=True)+.01)
            gain=self.decode(context).float()
            local=(signed*reli).sum(-1)
            vote=(signed*reli*gain[:,:,None,:3].tanh()).sum(-1)
            vote=vote+local*(self.out(state).float().squeeze(-1)).tanh()
            vote=(vote*decay).sum(2)/(1.+(signed.abs().sum(-1)*decay).sum(2))
            conduct=.15+.85*t.sigmoid(gain[...,3])
            # Simultaneously reconcile 10 directed votes into a zero-sum five-state correction.
            # A small precision floor fixes the graph gauge. This solve is differentiable.
            with t.autocast(device_type=x.device.type,enabled=False):
                E=self.edges.float()
                L=E.T@(conduct[:,:,None]*E)+.06*t.eye(5,device=x.device)
                rhs=(conduct*vote)@E
                logit=t.linalg.solve_ex(L,rhs.unsqueeze(-1)).result.squeeze(-1)*6.
        return (prior+4.*(logit/4.).tanh()).softmax(1)
def integrate(weights,v):
    return (v*weights[:,:,None,None,None]).sum(1)
def objective(m,pack):
    x,prior,physical,aligned,one,conditional,aligned_t=pack
    with t.autocast('cuda',dtype=t.bfloat16):
        mixture=m(x,prior)
    def term(y,truth):
        diff=(integrate(mixture,y)-truth)/T(SCALES)
        action=diff[:,1:]-diff[:,:1]
        return (action[...,3].square().mean((1,2))+1.e-8).sqrt().mean()+.25*F.smooth_l1_loss(diff,t.zeros_like(diff),beta=.10)
    f=term(physical,one if m.mode=='oneclock' else conditional)
    a=term(aligned,aligned_t)
    val=f+.5*a
    return val,t.stack([val.detach(),f.detach(),a.detach()])
def path(mode,seed):return H/'models'/f'{mode}_{seed}.pt'
def load(mode,seed):
    q=t.load(path(mode,seed),map_location='cuda',weights_only=True)
    assert q['sig']==signature(mode,seed) and q['step']==STEPS
    model=Votes(mode).cuda();model.load_state_dict(q['model'])
    return model.eval(),q
def save(f,obj):
    tmp=f.with_suffix(f'.part{os.getpid()}')
    t.save(obj,tmp);tmp.replace(f)
def train(mode,seed):
    setup(seed);assert seed in SEEDS
    target=path(mode,seed)
    if target.exists():load(mode,seed);return
    train=pack('train',True);valid=pack('valid',True)
    model=Votes(mode).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.025,fused=True)
    gen=t.Generator(device='cuda').manual_seed(351231+seed)
    cur=0;history=[];dur=0;acc=[]
    sig=signature(mode,seed)
    resume=target.with_suffix('.resume')
    if resume.exists():
        q=t.load(resume,map_location='cuda',weights_only=True)
        assert q['sig']==sig
        model.load_state_dict(q['model']);opt.load_state_dict(q['opt'])
        gen.set_state(q['rng'].cpu());cur=q['step'];history=q['curve'];dur=q['elapsed']
    start=time.monotonic()
    for k in range(cur,STEPS):
        opt.param_groups[0]['lr']=.0006*min(1.,(k+1)/96)*(.08+.46*(1.+math.cos(math.pi*k/STEPS)))
        idx=t.randint(len(train[0]),(BATCH,),generator=gen,device='cuda')
        loss,m=objective(model,tuple(u[idx]for u in train))
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
        acc.append(t.cat([m,grad.detach()[None]]))
        if (k+1)%256==0:
            block=t.stack(acc);acc=[]
            with t.no_grad():v=objective(model,valid)[1]
            assert t.isfinite(block).all() and t.isfinite(v).all() and float(block[:,-1].max())>0
            assert signature(mode,seed)==sig
            history.append([k+1,block.mean(0).cpu().tolist(),v.cpu().tolist()])
            row=dict(sig=sig,step=k+1,count=sum(x.numel()for x in model.parameters()),
                     peak=t.cuda.max_memory_allocated(),elapsed=dur+time.monotonic()-start)
            snapshot=dict(**row,curve=history,model=model.state_dict())
            print('STEP',mode,seed,k+1,row['count'],round(row['elapsed'],2),history[-1][-1],flush=True)
            if k+1==STEPS:
                save(target,snapshot);load(mode,seed)
                p.co.write(target.with_suffix('.json'),dict(**row,valid=history[-1][-1],sha=p.co.sha(target)))
            else:save(resume,dict(**snapshot,opt=opt.state_dict(),rng=gen.get_state()))
def smoke():
    setup(4311)
    batch=pack('pilot',True);x,prior=batch[:2]
    for mode in MODES:
        model=Votes(mode).cuda()
        t.testing.assert_close(model(x,prior),prior.softmax(1),rtol=1.e-5,atol=1.e-6)
        val,_=objective(model,batch);val.backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert t.isfinite(g)and g>0
        with t.no_grad():
            for w in model.parameters():
                if w.grad is not None:w.sub_(w.grad*.3)
            view=[4,1,2,0,3]
            pred=model(x,prior);new=model(x[:,view],prior[:,view])
            t.testing.assert_close(new,pred[:,view],atol=3.e-6,rtol=1.e-5)
            assert float((pred-prior.softmax(1)).abs().max())>0.
            print(mode,sum(q.numel()for q in model.parameters()),float(g),flush=True)
    # Identical residual histories cannot create a spurious preference in pairwise transport.
    equal=x.clone();equal[...,-3:]=x[:,0:1,:,-3:]
    t.testing.assert_close(model(equal,prior),prior.softmax(1))
if __name__=='__main__':
    p.co.verify()
    if sys.argv[1]=='smoke':smoke()
    else:train(sys.argv[1],int(sys.argv[2]))
