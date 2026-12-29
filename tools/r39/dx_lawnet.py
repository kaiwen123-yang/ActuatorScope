"""Candidate-feedback world model. Causal pre-fork state is shared across all ten interventions.
The trajectory model and the correction see the same issued command at every current boundary.
"""
from mx_dxforkforce import *
from dx_fit import setup,tens,torch,nn
import time

LAWFILES=FORKFILES+("mx_dxforkforce.py","dx_lawnet.py",DIR/"dxforkforce/summary/done.json")
LAW_SEEDS=(40801,40802,40803)
STEPS_L=3328
BATCH_L=80
LAW_MODELS=("raw","sensed","rollout_input","rollout","raw_joint","rollout_joint","sensed_joint")
V_F=np.r_[.070,.23,.13,.08,.12,.012,.05,.075,.012,.06,.015,
          .009,.07,.08,.007,.025,.004,.015,.065,.10,.015,.08,.020,.012,.08,.11,.008,.035,.005]
V_E=np.r_[.022,.085,.040,.020,.06,.003,.011,.018,.004,.014,.003,
          .003,.015,.02,.001,.008,.0008,.005,.015,.021,.005,.02,.004,.004,.018,.023,.002,.011,.001]
IMPORTANCE=np.r_[3.,2.,2.,3.,.35,np.full(24,.4)]

def load_ff(split,small=False,device="cuda",training=True):
    records=[];tags=[]
    for k in ffblocks(split)[:2]if small else ffblocks(split):
        p=verify(DIR/"dxforkforce"/k,False)
        with np.load(p/"input.npz")as a:records.append(tens(dict(a),device))
        if training:
            with np.load(p/"post.npz")as a:tags.append(torch.as_tensor(a["y"],device=device,dtype=torch.float32))
    return {k:torch.cat([d[k]for d in records])for k in records[0]},(torch.cat(tags)if tags else None)

class LawNet(nn.Module):
    def __init__(self,kind,h=112):
        super().__init__()
        assert kind in LAW_MODELS
        self.kind=kind
        self.raw=kind.startswith("raw")
        self.condition=kind.startswith("rollout")
        self.anchor=self.condition and kind!="rollout_input"
        self.joint=kind.endswith("_joint")
        self.enc=nn.Sequential(nn.Linear(142,h),nn.SiLU())
        self.history=nn.GRU(h,h,batch_first=True)
        self.key=nn.Sequential(nn.Linear(h+25,h),nn.LayerNorm(h),nn.SiLU())
        self.response=nn.Sequential(nn.Linear(2+2*DIM_F,h),nn.SiLU(),nn.Linear(h,h))
        self.dec=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,DIM_F))
        for k,x in dict(scale=V_F,sd=V_E,weight=IMPORTANCE,kt=plant.KT,
                        action=MENU/np.array([.22,.45])).items():
            self.register_buffer(k,torch.tensor(x,dtype=torch.float32))
        self.register_buffer("ticks",torch.tensor(FORK_TICKS,dtype=torch.long))
    def encode(self,x,tare,hidden=None):
        # Raw alternatives have the command, target, position, current, shared initial drive
        # information and control accumulator. They do not consume estimated surface or force.
        if self.raw:x=torch.cat((x[:,:,:NREAD],torch.zeros_like(x[:,:,NREAD:127]),x[:,:,127:]),2)
        h=self.enc(torch.cat((x,tare[:,None].expand(-1,x.shape[1],-1)*.25),2).clamp(-10.,10.))
        return self.history(h,hidden)
    def query(self,code,x,tare,ctx,physical):
        if self.raw:ctx=torch.cat([torch.zeros_like(ctx[:,:,:9]),ctx[:,:,9:]],2)
        fused=self.key(torch.cat([code,ctx],2))
        current=tare[:,None]+x[:,:,12:18]*.5
        tau=self.kt*current
        desired=ctx[:,:,12::4]*2.
        mean=desired.mean(-1,keepdim=True)
        prior=torch.cat((torch.zeros_like(mean).expand(-1,-1,2),desired.amax(-1,keepdim=True),
                         mean,torch.zeros_like(mean),abs(current),abs(tau),abs(current),abs(tau)),2)
        shape=physical.shape
        signal=self.action[None,None].expand(*shape[:3],-1)
        if self.condition:
            residual=(physical-prior.unsqueeze(2))/self.scale
            local=(physical-physical[:,:,:1])/self.sd
            signal=torch.cat([signal,residual.clamp(-8.,8.),local.clamp(-8.,8.)],-1)
        else:signal=torch.cat([signal,torch.zeros_like(physical),torch.zeros_like(physical)],-1)
        state=fused.unsqueeze(2)+self.response(signal)
        delta=self.dec(state)
        if self.anchor:return physical+delta*self.scale
        return prior.unsqueeze(2)+2.*self.scale*delta
    def forward(self,x,ctx,physical,tare):
        states,_=self.encode(x,tare)
        z=states.index_select(1,self.ticks)
        v=x.index_select(1,self.ticks)
        return self.query(z,v,tare,ctx,physical)
    def objective(self,X,y,validation=False):
        v={k:t.flatten(0,1)for k,t in X.items()}
        pred=self(**v)
        t=y.flatten(0,1)
        e=pred-t
        def smooth(x,s):
            r=x/s
            return ((torch.sqrt(1.+r*r)-1.)*self.weight).mean()
        de=e[:,:,1:]-e[:,:,:1]
        state=smooth(e,self.scale)
        effect=smooth(de,self.sd)
        if validation:return torch.stack([state,effect,*[x.square().mean().sqrt()for x in (
            e[...,0],e[...,1],e[...,2],de[...,0],de[...,1],de[...,3])]])
        if self.joint:
            assert y.shape[1]==2
            return state+.45*effect+.20*smooth(de[1::2]-de[::2],self.sd)
        return state

def train_law(kind,seed,out,small=False,cache=None):
    setup(seed)
    t0=time.perf_counter()
    X,y=load_ff("train",small)if cache is None else cache
    v,w=load_ff("tune")if not small else (X,y)
    n=20 if small else STEPS_L
    net=LawNet(kind).cuda()
    lr=torch.tensor(.0018,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,fused=True,capturable=True,weight_decay=.0006)
    ids=np.random.default_rng(seed).integers(0,len(y),size=(n,BATCH_L))
    positions=torch.tensor(ids,device="cuda");idx=torch.empty_like(positions[0])
    def update():
        opt.zero_grad(set_to_none=True)
        loss=net.objective({k:t[idx]for k,t in X.items()},y[idx])
        loss.backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),g.detach()])
    @torch.no_grad()
    def assess():
        a=[]
        for j in range(0,len(w),64):a.append(net.objective({k:f[j:j+64]for k,f in v.items()},w[j:j+64],True))
        return torch.stack(a).mean(0).tolist()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph();history=[];checks=[]
    with torch.cuda.stream(stream):
        for j in range(4):idx.copy_(positions[j]);history.append(update())
        with torch.cuda.graph(graph,stream=stream):stats=update()
        for j in range(4,n):
            if j==n*2//3:lr.fill_(.0006)
            if j==n*9//10:lr.fill_(.00016)
            idx.copy_(positions[j]);graph.replay();history.append(stats.clone())
            if (j+1)%512==0 or j+1==n:
                checks.append(assess())
                print(kind,seed,j+1,np.round(checks[-1],5),round(time.perf_counter()-t0,2),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    log=torch.stack(history).cpu().numpy()
    assert np.isfinite(log).all()and np.std(log[:,0])>0. and np.isfinite(checks).all()
    if out:
        torch.save(net.cpu().state_dict(),out/"model.pt")
        save(out/"progress.npz",track=log,tune=checks)
        result(dict(kind=kind,seed=seed,n=n,parents=BATCH_L,tune=checks,parameters=sum(p.numel()for p in net.parameters()),
                    seconds=time.perf_counter()-t0,max_mib=int(torch.cuda.max_memory_allocated()/2**20)))
    return net

def load_world(kind,seed):
    p=verify(DIR/"dxlawtrain"/f"{kind}_{seed}")
    net=LawNet(kind)
    net.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
    return net.eval()
