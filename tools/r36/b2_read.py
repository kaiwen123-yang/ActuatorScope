"""Causal read-only decoder for B2 continuous mechanisms. Before and after a committed prefix."""
from common import *
import b2_plant as b,b2_data as data,b2_model as orig,b2_features as feat,b2_conditional as cond
import b2_align as align,b2_response as eff,b2_limit as lim
import torch as t
from torch import nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
import math,sys
DIR=b.HOME/"readout"
DIR.mkdir(exist_ok=True)
MODES=("plain","mechanism","pair","decision","reverse","random","gru","direct")
STEPS=4096
BATCH=128
SCALE=np.array([2.,.142,.042,.092,.028,.142,.031,.092,.021],np.float32)
NORMS=np.array([36.,1.75,.82,1.,.52,1.8,.58,1.,.4],np.float32)
ACTIONS=np.repeat(b.GRID[None],32,0)
WIDTH=96
def source():return [*eff.sig(),*cond.sig(),sha(Path(__file__))]
def read(key):
    tag,i=key
    a=align.path(tag,i);f=data.data_path(tag,i);v=feat.path(tag,i)
    h=eff.path(tag,i);p=cond.path(tag,i)
    raw=data.readpath(f)
    sl=slice(None) if tag=="fit" else slice(None,None,data.N)
    flat=lambda k:raw[k][:,sl].reshape(-1,*raw[k].shape[2:])
    indices=slice(None) if tag=="fit" else slice(None,None,data.N)
    with np.load(a) as g,np.load(lim.path(tag,i)) as z,np.load(v) as w,np.load(h) as u,np.load(p) as after:
        check(w["sig"][-2]==sha(f) and u["sig"][-1]==sha(f) and after["sig"][-2 if tag=="fit" else -3]==sha(a),"inputs")
        np.testing.assert_array_equal(u["sig"][:len(eff.sig())],eff.sig())
        obs=flat("h");cmd=flat("c");n=len(obs)
        schedule=cmd[:,36:]/.11
        v0=g["forecast"][:,:,lim.CHANNELS[:9]].astype('f')
        settings=g["z"]
        quadrature=after["values"][:,:,:,:9]
        mean=quadrature.mean(1)
        std=quadrature.std(1)
        half=(quadrature[:,-1]-quadrature[:,0])
        low=after["update"][:,:,:,:9].reshape(n,25,9)
        low0=after["ref"][:,:,:9].repeat(5,1)
        info=after["innov"].repeat(5,1)
        # No measured future or unchosen feedback appears in pre. The future reference is exogenous.
        edge=np.stack([mean,v0,std,half],axis=2)
        delta=(edge-edge[:,:1])/SCALE
        effort=(raw['step'].repeat(n//32)[:,None,None]*b.GRID[None]/.04).astype('f')
        early=np.concatenate([effort,mean/NORMS,np.arcsinh(delta).reshape(n,25,-1),
                              np.arcsinh((v0-mean)/SCALE),np.arcsinh(std/SCALE)],2)
        late=np.concatenate([info,np.arcsinh((low-low0-(mean-mean[:,:1]))/SCALE),
            np.arcsinh(after["sigma"][:,:,:,:9].reshape(n,25,9)/SCALE)],2)
        cutoff=np.column_stack([settings,z["cap"],z["active"].astype(float),schedule])
        # Absolute world outputs available for the readout, followed separately by supervision only.
        return tuple(np.ascontiguousarray(x,dtype="f") for x in (
            w["token"][indices],w["meta"][indices],w["local"][indices],cutoff,
            early,u["response"],late,(mean-mean[:,:1])/SCALE,(low-low0)/SCALE,
            flat("y")[:,:,lim.CHANNELS[:9]]))
def load(tag,smoke=False,device="cuda"):
    tasks=[(tag,i)for i in range(0,32 if smoke else b.SPLITS[tag][1],32)]
    n=len(tasks)*32*(4 if tag=="fit" else 6)
    with ThreadPoolExecutor(5) as pool:
        storage=None
        start=0
        for row in pool.map(read,tasks):
            if storage is None:
                storage=[t.empty((n,*v.shape[1:]),dtype=t.float32,device=device) for v in row]
            for dst,x in zip(storage,row):
                check(np.isfinite(x).all(),"input")
                dst[start:start+len(x)].copy_(t.from_numpy(x))
            start+=len(row[0])
    check(start==n,"input count")
    return storage

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,WIDTH*3))
        self.back=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.SiLU(),nn.Linear(2*WIDTH,WIDTH))
    def forward(self,x):
        n,s,d=x.shape
        q,k,v=self.qkv(x).view(n,s,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(n,s,d)
        x=x+self.back(a)
        return x+self.ff(x)

def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
class Read(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in MODES,"unknown model");self.mode=mode
        self.inp=nn.Linear(23,WIDTH)
        self.pos=nn.Parameter(t.randn(36,WIDTH)*.02)
        self.core=nn.GRU(WIDTH,WIDTH,num_layers=3,batch_first=True) if mode=="gru" else nn.Sequential(*[Block() for _ in range(4)])
        if mode=="random":self.requires_grad_(False)
        self.ids=nn.Parameter(t.randn(16,WIDTH)*.02)
        self.query=mlp(30,WIDTH,WIDTH)
        self.kv=nn.Linear(WIDTH,WIDTH*2)
        self.bias=mlp(6,16,4)
        self.resid=nn.Sequential(nn.LayerNorm(2*WIDTH),mlp(2*WIDTH,2*WIDTH,WIDTH))
        self.goal=mlp(WIDTH+45,128,WIDTH)
        self.candidate=mlp(65+WIDTH,160,WIDTH)
        self.dx=mlp(5,16,4)
        self.fuse=nn.Sequential(nn.LayerNorm(WIDTH*2),mlp(WIDTH*2,192,WIDTH))
        self.read=mlp(WIDTH,96,18)
        self.after=nn.Sequential(nn.LayerNorm(WIDTH+36),mlp(WIDTH+36,160,18))
        # Zero initial correction. Physical conditional integration is recovered exactly.
        for layer in (self.read[-1],self.after[-1][-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def encode(self,token,meta,local):
        n=len(token)
        h=self.core(self.inp(token)+self.pos)
        if self.mode=="gru":h=h[0]
        pool=local.mean(2)
        q=self.ids+self.query(t.cat([meta,pool],-1))
        k,v=self.kv(h).view(n,36,2,4,-1).permute(2,0,3,1,4).unbind(0)
        if self.mode=="reverse":local=local.flip(2)
        if self.mode in ("plain","direct"):local=pool[:,:,None].expand(-1,-1,36,-1)
        attention=(t.matmul(q.view(n,16,4,-1).transpose(1,2),k.transpose(-1,-2))/(WIDTH/4)**.5
                   +self.bias(local).permute(0,3,1,2)).softmax(-1)
        y=(attention@v).transpose(1,2).reshape(n,16,WIDTH)
        return q+self.resid(t.cat([q,y],-1)),h[:,-1]
    def forecast(self,evidence,summary,goal,early,slope):
        # The actual candidate is a read-only query, never an input to the device representation.
        n,count,_=early.shape
        prompt=self.goal(t.cat([summary,goal],1))
        a=self.candidate(t.cat([early,prompt[:,None].expand(-1,count,-1)],2))
        q=a.view(n,count,4,-1).transpose(1,2)
        z=evidence.view(n,16,4,-1).transpose(1,2)
        if self.mode in ("plain","direct"):slope=slope.mean(2,keepdim=True).expand_as(slope)
        if self.mode=="reverse":slope=slope.flip(2)
        att=(t.matmul(q,z.transpose(-1,-2))/(WIDTH/4)**.5+self.dx(slope).permute(0,3,1,2)).softmax(-1)
        cost=(att@z).transpose(1,2).reshape(n,count,WIDTH)
        h=a+self.fuse(t.cat([a,cost],2))
        out=self.read(h)
        return out,h
    def forward(self,token,meta,local,goal,early,slope,late,base,updated):
        ctx,summary=self.encode(token,meta,local)
        out,h=self.forecast(ctx,summary,goal,early,slope)
        # Anchored physical delta. The second readout is pointwise on a single candidate and its own prefix.
        off=self.after(t.cat([h,late],-1))
        pre=base+3*(out[:,:,:9].tanh()-out[:,:1,:9].tanh())
        post=updated+3*off[:,:,:9].tanh()
        return pre,post,out[:,:,9:],off[:,:,9:]

def objective(model,row):
    pre,post,ep,el=model(*row[:-1])
    truth=row[-1]
    scale=pre.new_tensor(SCALE)
    y=(truth-truth[:,:1])/scale
    # Conditional first-stage and own-branch second-stage effect distributions.
    smooth=lambda z:F.smooth_l1_loss(z,t.zeros_like(z),beta=.12)
    def cost(pred,unc):
        e=(pred-y)
        hub=F.smooth_l1_loss(e,t.zeros_like(e),beta=.12,reduction="none")
        near=(y[:,:,1:].amax(-1).abs()<.3).float()
        positive=(y[:,:,0]<0).float()
        focus=(1.+1.5*positive*near)[:,:,None]
        # Proper score for residual absolute scale, auxiliary to the physical fit.
        width=.01+F.softplus(unc)
        return (focus*(hub+.04*(e.abs().detach()/width+width.log()))).mean()
    loss=cost(pre,ep)+.45*cost(post,el)
    if model.mode not in ("plain","mechanism","direct"):
        for answer in (pre,post):
            err=answer-y
            loss=loss+.22*smooth(err[::2]-err[1::2])
    if model.mode in ("decision","random","reverse","gru","direct"):
        # Only pre-decision scores may compare different first actions here.
        # The post loss compares candidates that have the same prior executed prefix.
        def goal(v):
            return v[:,:,0]+2.5*v[:,:,1:].relu().amax(-1)
        for pred,groups in ((pre,25),(post,5)):
            val=goal(y).reshape(-1,groups)
            prob=(-goal(pred).reshape(-1,groups)/.20).softmax(1)
            loss=loss+.17*((val-val.amin(1,keepdim=True))*prob).sum(1).mean()
    return loss

def path(mode,seed):return DIR/f"{mode}_{seed}.pt"
def frozen(mode,seed,device='cuda'):
    d=t.load(path(mode,seed),map_location=device,weights_only=True)
    check(d["source"]==source() and d["step"]==STEPS and d["seed"]==seed and d["mode"]==mode,"state")
    model=Read(mode).to(device)
    model.load_state_dict(d['net']);return model.eval()

def train(seed,modes):
    verify();orig.setup(seed,.21)
    check(seed in data.SEEDS,"seed")
    pack=load("fit");stamp=source()
    for mode in modes:
        f=path(mode,seed)
        if f.exists():frozen(mode,seed);continue
        orig.setup(seed,.21)
        start=time.monotonic();gen=t.Generator(device="cuda").manual_seed(seed+873)
        net=Read(mode).cuda()
        opt=t.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00045,fused=True,weight_decay=.015)
        resume=f.with_suffix(".resume");step=0;history=[]
        if resume.exists():
            q=t.load(resume,weights_only=True,map_location="cuda")
            check(q["source"]==stamp and q["mode"]==mode and q["seed"]==seed,"resume")
            net.load_state_dict(q['net']);opt.load_state_dict(q['opt'])
            step=q['step'];history=q['history'];gen.set_state(q['gen'].cpu())
        parts=[]
        for i in range(step,STEPS):
            opt.param_groups[0]['lr']=.00045*min(1.,(i+1)/160)*(.05+.95*(1+math.cos(math.pi*i/STEPS))*.5)
            indices=2*t.randint(len(pack[0])//2,(BATCH,),generator=gen,device="cuda")
            ix=(indices[:,None]+t.arange(2,device="cuda")).flatten()
            loss=objective(net,[x[ix] for x in pack])
            opt.zero_grad(set_to_none=True);loss.backward()
            g=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();parts.append(t.stack([loss.detach(),g]))
            if (i+1)%256==0:
                group=t.stack(parts);parts=[]
                check(bool(t.isfinite(group).all()) and stamp==source(),"training")
                history.append([i+1,*group.mean(0).tolist()])
                print(seed,mode,history[-1],round(time.monotonic()-start,1),t.cuda.max_memory_allocated()//2**20,flush=True)
                d=dict(source=stamp,mode=mode,seed=seed,step=i+1,net=net.state_dict(),history=history)
                if i+1<STEPS:
                    orig.persist(resume,dict(**d,gen=gen.get_state(),opt=opt.state_dict()))
                else:
                    orig.persist(f,d);frozen(mode,seed)
                    if resume.exists():resume.unlink()
        print("trained",mode,seed)
def check_causal(model,row):
    # Nonzero heads are essential: the zero-initialized model would pass trivially.
    with t.inference_mode():
        pre,post,ep,el=model(*row[:-1])
        v=[x.clone() for x in row[:-1]]
        v[6][:,5:]=t.nan;v[8][:,5:]=t.nan
        ans=model(*v)
        t.testing.assert_close(pre,ans[0],rtol=0,atol=0)
        t.testing.assert_close(post[:,:5],ans[1][:,:5],rtol=0,atol=0)
        perm=t.arange(25,device=pre.device);perm[1:]=perm[1:].flip(0)
        q=model(*row[:4],*[x[:,perm] for x in row[4:9]])
        for a,r in zip([pre,post,ep,el],q):
            t.testing.assert_close(a[:,perm],r,rtol=1.e-4,atol=1.e-5)
def smoke():
    verify();orig.setup(4101,.21)
    row=load('fit',True)
    print("inputs",[list(x.shape) for x in row])
    for mode in MODES:
        net=Read(mode).cuda()
        opt=t.optim.AdamW(net.parameters(),lr=.001)
        for i in range(3):
            loss=objective(net,row)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        check(bool(t.isfinite(loss)) and net.fuse[-1][0].weight.grad.abs().sum()>0,"gradient")
        check_causal(net,row)
        print(mode,loss.item(),sum(x.numel() for x in net.parameters() if x.requires_grad))
if __name__=="__main__":
    if sys.argv[1]=="check":smoke()
    else:train(int(sys.argv[1]),sys.argv[2:] or MODES)
