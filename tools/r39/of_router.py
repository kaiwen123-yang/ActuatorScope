"""Bounded mixture of virtual responses. The trajectory members keep SI units and sign."""
from of_drive import *
MIX=("route","uniform","single","memory","free")
ROUTE_SEEDS=(46301,46302,46303)
RFILES=WFILES+("of_router.py","mx_oftrain.py",DIR/"oftrain/summary/done.json")
def components(d,cut,key):
    x,a,b=encoding(d,cut,"repeat"if key=="single"else"drive")
    u=d["counter"][...,2:4].transpose(0,1,3,4,2)
    if key=="single":
        s=np.asarray(d["hyp"]).astype(int)
        u=np.repeat(np.take_along_axis(u,s[:,None,None,None,None],-1),3,axis=-1)
    return x,a,b,(u/cut.reshape(2,12).T[...,None]).astype("f")
class Router(Response):
    def __init__(self,mode):
        super().__init__("gru"if mode=="memory"else"joint")
        self.mode=mode
        self.motion[0]=nn.Linear(41+18+33+14+42,100)
        self.predict[-1]=nn.Linear(80,24)
    def forward(self,c,b,x,q,f,w,spec,a,centre,members):
        # Keep a common past and separately account for each command-dependent response.
        n,r=x.shape[:2]
        h=self.hist(c)
        st=self.state(torch.cat((b[:,:1],h[:,None,None].expand(-1,1,12,-1)),-1))
        mo=self.motion(torch.cat((x,q[:,:,None].expand(-1,-1,12,-1),f,spec),-1))
        if self.kind=="gru":
            _,end=self.rnn(w.reshape(-1,11,18));bins=end[0].reshape(n,r,12,40)
        else:
            seq=self.local(w);bins=torch.cat((seq.mean(-2),seq.amax(-2)),-1)
        u=self.encoder(torch.cat((st.expand(-1,r,-1,-1),mo,bins),-1))
        fix=self.repair(u);z=fix[...,:4]+a
        comp=torch.stack((z[...,0],z[...,1].relu(),z[...,2],z[...,3].relu(),fix[...,4]),-1)
        y=self.predict(torch.cat((u,comp,centre),-1)).reshape(n,r,12,2,12)
        weight=y[...,5:8]
        if self.mode=="uniform":weight=weight*0.
        exposure=weight.softmax(-1)
        center=(members*exposure).sum(-1)
        scale=members.abs().amax(-1)
        # Continuous in the physical effects. At zero response this part vanishes identically.
        expected=(1.+.65*y[...,8].tanh())*center+.30*scale*y[...,9].tanh()
        if self.mode=="free":expected=scale*y[...,9]
        return expected,y[...,:5],weight,comp
    def loss(self,c,b,x,q,f,w,spec,a,centre,members,prob,y,parts,flip,live):
        mean,logits,route,fix=self(c,b,x,q,f,w,spec,a,centre,members)
        y=y.sinh()*.25
        # A responsibility is supervision of the output distance, never a true mechanism label.
        scale=members.abs().amax(-1).clamp_min(.04)
        delta=(y[...,None]-members[...,None,:]).abs()
        target=(-4.*delta/scale[...,None,None]).softmax(-1).mean(-2)
        gate=-(route.log_softmax(-1)*target).sum(-1)
        if self.mode in ("uniform","single","free"):gate=gate*0.
        scaled=((mean[...,None]-y)/(.05+scale[...,None])).abs().clamp_max(4.).mean(-1)
        physical=((mean[...,None]-y).abs()/(.5+.15*scale[...,None])).clamp_max(10.).mean(-1)
        ce=-(logits.log_softmax(-1)*prob).sum(-1)
        aux=nn.functional.smooth_l1_loss(fix[...,:4],parts,reduction="none").mean((-2,-1))
        sw=nn.functional.binary_cross_entropy_with_logits(fix[...,4],flip,reduction="none").mean(-1)
        loss=(ce+.50*gate+.55*scaled+.48*physical).mean((-1,-2))+.12*aux+.04*sw
        return (live*loss).sum()/live.sum().clamp_min(1.)
def train_route(key,seed,out):
    setup(seed)
    d=read_w("train");t=read_w("train",True);cut=level(d,t);net=Router(key)
    x,*extra=components(d,cut,key);s=normal(x);s["cut"]=cut
    trace=optimize(net,(*apply_norm(x,s),*extra,*goals(d,t,cut)),STEPS,10,seed)
    torch.save(net.cpu().eval().state_dict(),out/"net.pt");save(out/"stats.npz",**s);save(out/"trace.npz",loss=trace)
    result(dict(key=key,seed=seed,loss=float(trace[-40:,0].mean()),steps=len(trace)))
def router_model(key,seed):
    p=verify(DIR/"ofrouter"/task(key,seed));net=Router(key)
    net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
@torch.no_grad()
def routed(d,group):
    net,s=group[0];cut=s["cut"]
    x,*extra=components(d,cut,net.mode)
    values=[]
    for model,v in group:
        loc,logits,weights,_=model(*tensors((*apply_norm(x,v),*extra),"cpu"))
        pack24=lambda z:z.transpose(2,3).contiguous().flatten(2,3).numpy().astype(float)
        values.append(dict(delta=pack24(loc)*cut,weights=pack24(weights.softmax(-1)),prob=pack24(logits.softmax(-1))))
    res={k:v.mean(0)for k,v in pack(values).items()}
    assert (res["delta"][:,0]==0.).all()and np.isfinite(res["delta"]).all()
    return res
