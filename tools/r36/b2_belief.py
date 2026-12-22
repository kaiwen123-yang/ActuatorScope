"""ABC2: mechanism queries, causal closed-loop action effects and paired training."""
from common import *
import b2_valuebase as base,b2_direction as deriv,b2_virtual as virt,b2_fork as f
import b2_plant as b,b2_data as dat,b2_model as old
import torch as t
from torch import nn
from torch.nn import functional as F
import math,sys
from concurrent.futures import ThreadPoolExecutor

ROOT=b.HOME/"causal"
ROOT.mkdir(exist_ok=True)
MODES=("general","joint","mechanism","pair","matched","permuted","frozen","gru")
STEPS=8192
BATCH=32
W=96
def source():return [*virt.signature(),*deriv.sig(),sha(Path(__file__)),sha(Path(base.__file__))]
def anchor(x,a):
    # x: B,12,5,M; a: B,12. Subtract the already available common controller choice.
    return x-x.gather(2,a[:,:,None,None].expand(-1,-1,1,x.size(-1)))
def relative(x,a):return x-np.take_along_axis(x,a[:,:,None,None],axis=2)

def row(task):
    tag,i=task
    z=deriv.path(tag,i)
    params,_,ref,sd,_,step,_=f.inputs(tag,i)
    with np.load(z) as h,np.load(f.path(tag,i)) as v,np.load(virt.dest(tag,i,9)) as m:
        np.testing.assert_array_equal(v["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(h["sig"],[*deriv.sig(),sha(f.path(tag,i))])
        np.testing.assert_array_equal(m["sig"],[*virt.signature(),"9",sha(f.path(tag,i))])
        policy=v["default"].astype(int)
        n=len(policy)
        # Past command tape is causal. Future *planned reference* is supplied independently.
        previous=np.array([0.,-1.,1.,-2.,2.])[v['actions']].repeat(2,axis=1)*step[:,None]
        sent=ref.copy();sent[:,36:]+=previous
        y=v["measured"]
        dy=np.diff(y,axis=1,prepend=y[:,:1])
        dr=np.diff(sent,axis=1,prepend=sent[:,:1])
        common=np.concatenate([y/[.07,1.],dy/[.012,.25],ref[:,:,None]/.07,
            sent[:,:,None]/.07,dr[:,:,None]/.04,(sent-y[:,:,0])[:,:,None]/.03],2)
        state=v["fitted"]/np.array([.06,1.,.06,1.,1.,.06,1.,2.,1.,800.,400.,200.,2.,1.,400.,200.,120.,.45,.1])
        zhat=v["estimate"]
        meta=np.column_stack([params/[.0012,.006,125.,.28,.65,22.,.18,1100.,240.,2.5,.08,3.,1.],
             sd/[.001,.03],step/.03,ref[:,36:]/.09])
        width=np.log(h["width"].astype('f').clip(.0001,2))
        internal=np.stack([zhat,width],-1)
        event=np.concatenate([np.broadcast_to(meta[:,None],(n,12,40)),state,zhat,m["frontier"],
               m["available"][:,:,None],np.arcsinh(h["latest"].astype('f'))],2)
        read=h["read"];G=h["G"].transpose(0,1,3,2,4)
        # Virtual consequences all start at this cut, with a fixed common future policy.
        # Never use the real continuation actions or truth in an inference feature.
        physics=m["y"][...,:9].astype("f")
        plug=relative(physics[:,:,0],policy)/base.UNIT
        samples=physics[:,:,1:]
        delta=(samples-np.take_along_axis(samples,policy[:,:,None,None,None],3))/base.UNIT
        avg=delta.mean(2)
        openv=relative(v['open'][...,base.IDX],policy)/base.UNIT
        expose=np.eye(5)[policy][:,:,:,None]
        act=np.broadcast_to(np.array([0.,-1.,1.,-2.,2.])[None,None,:,None],expose.shape)
        def smooth(x):return np.arcsinh(x)
        levels=samples.mean(2)/np.array([35.,1.7,.8,1.,.5,1.7,.8,1.,.5])
        u=np.concatenate([act,expose,levels,smooth(avg),smooth(openv),smooth(plug),
             smooth(delta.std(2)),smooth(delta.min(2)),smooth(delta.max(2)),
             smooth(delta[:,:,0]-delta[:,:,-1])],3)
        truth=relative(v["response"][...,base.IDX],policy)/base.UNIT
        check(common.shape==(n,60,8) and event.shape==(n,12,82) and u.shape==(n,12,5,74),"layout")
        return (common,event,read,internal,G,u,avg,policy,truth)

def dataset(tag,device='cuda',smoke=False):
    n=64 if tag in ("pair","explore") else 192
    size=32 if smoke else b.SPLITS["fit" if n==64 else tag][1]
    tasks=[(tag,i) for i in range(0,size,32)]
    with ThreadPoolExecutor(4) as pool:
        storage=None
        for j,values in enumerate(pool.map(row,tasks)):
            if not storage:
                storage=[t.empty((len(tasks)*n,*v.shape[1:]),device=device,dtype=t.long if k==7 else
                   (t.float16 if k in (2,4,5) else t.float32)) for k,v in enumerate(values)]
            for z,x in zip(storage,values):
                check(np.isfinite(x).all(),"finite")
                z[j*n:(j+1)*n].copy_(t.from_numpy(np.ascontiguousarray(x)))
    return storage

def stack(a,h,c):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,c))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,3*W))
        self.out=nn.Linear(W,W)
        self.ff=nn.Sequential(nn.LayerNorm(W),stack(W,3*W,W))
    def forward(self,x):
        n,L,_=x.shape
        q,k,v=self.qkv(x).view(n,L,3,4,W//4).permute(2,0,3,1,4).unbind(0)
        y=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(n,L,W))
        return y+self.ff(y)
class Belief(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        check(mode in MODES,"variant")
        self.tokens=nn.Linear(8,W);self.times=nn.Parameter(t.randn(60,W)*.02)
        self.past=nn.GRU(W,W,3,batch_first=True) if mode=="gru" else nn.Sequential(*[Encoder() for _ in range(4)])
        if mode=="frozen":self.requires_grad_(False)
        self.state=nn.Sequential(nn.LayerNorm(W+82),stack(W+82,160,W))
        self.mechanism=nn.Parameter(t.randn(16,48)*.04)
        self.cause=stack(2,48,48)
        self.indicator=stack(4,32,48)
        self.phase=nn.Parameter(t.randn(6,48)*.025)
        self.trigger=nn.Linear(W,48)
        self.action=nn.Sequential(nn.LayerNorm(W+74),stack(W+74,192,W))
        self.tap=nn.Linear(W,48)
        self.bias=stack(5,16,4)
        self.value=nn.Sequential(nn.LayerNorm(W+48+5),stack(W+48+5,192,W))
        self.residual=stack(W,W,9)
        self.utility=stack(W,W,4)
        self.confidence=stack(W,64,9)
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def forward(self,obs,event,read,internal,G,u,avg,policy):
        n,L=event.shape[:2]
        y=self.past(self.tokens(obs)+self.times)
        if self.mode=="gru":y=y[0]
        # Measurement index 35 precedes the first task decision. No future packet is pooled.
        z=self.state(t.cat([y[:,35:58:2],event],-1))
        group=self.cause(internal)+self.mechanism
        local=self.indicator(read)+self.phase
        if self.mode in ("general","matched"):
            # Same history and aggregate information, but no identified cause-to-response alignment.
            G=G.mean(3,keepdim=True).expand_as(G)
            local=local.mean(2,keepdim=True).expand_as(local)
        if self.mode=="permuted":G=G.roll(5,3);local=local.flip(3)
        query=group+self.trigger(z)[:,:,None]
        probability=((local*query[:,:,:,None]).sum(-1)/math.sqrt(48.)).softmax(-1)
        evidence=group+(probability[...,None]*local).sum(-2)
        a=self.action(t.cat([z[:,:,None].expand(-1,-1,5,-1),u],-1))
        query=self.tap(a).view(n,L,5,4,12).transpose(2,3)
        e=evidence.view(n,L,16,4,12).transpose(2,3)
        importance=(query@e.transpose(-1,-2)/math.sqrt(12.)+self.bias(G).permute(0,1,4,2,3)).softmax(-1)
        memory=(importance@e).transpose(2,3).flatten(3)
        effect=(importance.mean(2)[...,None]*G).sum(3)
        fused=a+self.value(t.cat([a,memory,effect],-1))
        # A conditional effect readout. Only read-only uses of the candidate menu are allowed.
        e=anchor(4*(self.residual(fused)/4).tanh(),policy)
        return avg+e,self.utility(fused),self.confidence(fused)

def objective(model,rows):
    v,utility,confidence=model(*rows[:-1]);y=rows[-1];policy=rows[-2]
    matched=(t.arange(5,device=y.device)==policy[...,None])
    gain=y[...,0]<-1e-6
    up=(y[...,1:]>1.e-8).any(-1)
    tag=(2*gain.long()+up.long())
    # Exclude the reference action itself from classification and branch effects.
    valid=(~matched).float()
    near=1.+2.*gain.float()+1.5*((y[...,1:].amax(-1).abs()<.12)&gain).float()
    def loss(x):
        return F.smooth_l1_loss(x,t.zeros_like(x),beta=.2,reduction="none")
    residual=loss(v-y).mean(-1)
    base=(residual*near*valid).sum()/valid.sum()
    sd=.025+F.softplus(confidence)
    risk=((v-y).abs().detach()/sd+sd.log()).mean(-1)
    cls=F.cross_entropy(utility.flatten(0,2),tag.flatten(),reduction='none').view_as(valid)
    base=base+.025*(risk*valid).mean()+.15*(cls*valid).mean()
    if model.mode not in ("general","mechanism"):
        # Pair against a fixed action (= zero correction) in both mechanisms, not two possibly different defaults.
        e=v-y;e=e-e[:,:,:1]
        base=base+.35*loss(e[::2]-e[1::2]).mean()
    if model.mode in ("joint","matched","permuted","frozen","gru"):
        def proxy(u):
            return u[:,:,:,0]+2.*u[...,1:].relu().amax(-1)+.5*u[...,1:].relu().mean(-1)
        truth=proxy(y)
        val=proxy(v)
        selection=(-val/.20).softmax(-1)
        base=base+.25*((truth-truth.amin(2,keepdim=True))*selection).sum(-1).mean()
    return base
def take(arr,idx):
    return [x[idx].float() if x.dtype==t.float16 else x[idx] for x in arr]
def path(name,s):return ROOT/f"{s}_{name}.pt"
def frozen(mode,seed,device='cuda'):
    data=t.load(path(mode,seed),weights_only=True,map_location=device)
    check(data["source"]==source() and data["mode"]==mode and data["seed"]==seed and data["step"]==STEPS,"snapshot")
    net=Belief(mode).to(device)
    net.load_state_dict(data["model"])
    return net.eval()
def train(seed,modes):
    verify();old.setup(seed,.21)
    start=time.monotonic()
    pack=dataset("pair")
    print('loaded',len(pack[0]),t.cuda.max_memory_allocated()//2**20,round(time.monotonic()-start,1),flush=True)
    stamp=source()
    for mode in modes:
        old.setup(seed,.21)
        target=path(mode,seed)
        if target.exists():
            frozen(mode,seed);continue
        net=Belief(mode).cuda()
        opt=t.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00035,fused=True,weight_decay=.02)
        gen=t.Generator(device="cuda").manual_seed(seed+175)
        partial=target.with_suffix('.resume')
        begin=0;curve=[]
        if partial.exists():
            state=t.load(partial,weights_only=True,map_location="cuda")
            check(state['source']==stamp and state["mode"]==mode and state["seed"]==seed,"old snapshot")
            net.load_state_dict(state['model']);opt.load_state_dict(state["optimizer"])
            gen.set_state(state['rng'].cpu());begin=state['step'];curve=state['curve']
        recent=[];start=time.monotonic()
        for i in range(begin,STEPS):
            opt.param_groups[0]["lr"]=.00035*min(1.,(i+1)/256)*(.05+.475*(1+math.cos(math.pi*i/STEPS)))
            ix=t.randint(len(pack[0])//2,(BATCH,),device="cuda",generator=gen)
            ix=(ix[:,None]*2+t.arange(2,device="cuda")).flatten()
            batch=take(pack,ix)
            loss=objective(net,batch)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            recent.append(t.stack((loss.detach(),norm)))
            if (i+1)%256==0:
                check(source()==stamp,"source changed")
                vals=t.stack(recent);recent=[]
                check(bool(t.isfinite(vals).all()),"nonfinite")
                curve.append([i+1,*vals.mean(0).tolist()])
                print(seed,mode,curve[-1],round(time.monotonic()-start,2),t.cuda.max_memory_allocated()//2**20,flush=True)
                state=dict(mode=mode,seed=seed,step=i+1,model=net.state_dict(),curve=curve,source=stamp)
                if i+1==STEPS:
                    old.persist(target,state)
                    frozen(mode,seed)
                    if partial.exists():partial.unlink()
                else:old.persist(partial,dict(**state,optimizer=opt.state_dict(),rng=gen.get_state()))
        print('finished',mode,seed,flush=True)
@t.inference_mode()
def causal(net,x):
    before=net(*x[:-1])
    for j in (0,4,10):
        alt=[v.clone()for v in x]
        alt[0][:,36+2*j:]=40.
        for a in alt[1:7]:a[:,j+1:]=2.
        alt[7][:,j+1:]=2
        alt[8].fill_(float('nan'))
        for a,q in zip(net(*alt[:-1]),before):
            t.testing.assert_close(a[:,:j+1],q[:,:j+1],atol=2.e-5,rtol=1.e-5)
    z=before[0]
    t.testing.assert_close(z.gather(2,x[-2][:,:,None,None].expand(-1,-1,1,9)),t.zeros_like(z[:,:,:1]),atol=1e-6,rtol=0)
def check_all():
    verify();old.setup(4101)
    rows=take(dataset("pair",smoke=True),slice(None))
    print([x.shape for x in rows],flush=True)
    for mode in MODES:
        old.setup(4101);net=Belief(mode).cuda()
        opt=t.optim.AdamW(net.parameters(),lr=.001)
        for j in range(4):
            loss=objective(net,rows)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        check(bool(t.isfinite(loss)) and net.residual[-1].weight.grad.abs().sum()>0,"grads")
        causal(net.eval(),rows)
        print(mode,float(loss.detach()),sum(p.numel()for p in net.parameters() if p.requires_grad),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="check":check_all()
    else:train(int(sys.argv[1]),sys.argv[2:] or MODES)
