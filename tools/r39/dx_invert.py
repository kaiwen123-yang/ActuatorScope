"""Predict local contact response, with and without a compliance curve target.
Synthetic labels occur only in training and grading. The online features contain no known surface.
"""
from mx_dxwaveattn import *
from mx_dxcross import C_FOLDS,chunks_c,F_CROSS
from dx_contactbelief import envelope_fit,grid,SFITFILES

S_FILES=WA_FILES+F_CROSS+SFITFILES+("mx_dxwaveattn.py","mx_dxcross.py","dx_invert.py",
          DIR/"dxwaveattn/summary/done.json",DIR/"dxcross/summary/done.json")
S_CUTS=(9,12,14,16,19)
S_KINDS=("packet_label","packet_curve","observer_label","grid_label","grid_curve")
S_SEED=(41401,41402,41403)
S_N=2048
S_BATCH=128
S_RAW=NREAD+6
S_EXTRA=14
NORMAL=np.r_[.0,975.,9.5,.45]
AMPLITUDE=np.r_[.0022,800.,8.,.45]
S_FORCE=np.array([0.,.25,.5,.75,1.,1.5,2.,2.5,3.])
def latent_surface(seed,i,split):
    # Labels relative to the measured starting frame; never supplied to predictors.
    mode=sample_setup(seed,i,split)["surface"]
    env=terrain(seed,i,mode,np.zeros(3),1.)[0]
    h,k,c,b,rho,x0,rate=env[2:9]
    nominal=k*(1.+rho*np.tanh(-x0*rate))
    moved=k*(1.+rho*np.tanh((.012-x0)*rate))
    return np.array([[h+.005,u,c,b]for u in (nominal,moved)])

def state_context(features,states):
    x=features["x"]
    j=.30*x[...,54:60]
    speed=(j*states[...,2:8]).sum(-1)
    z=.005+.010*x[...,50]
    raw=np.concatenate((x[...,:NREAD],.25*features["tare"]),-1)
    extra=np.concatenate((states[...,:2]/2.,speed[...,None]/.040,z[...,None]/.004,
             features["static"]/2.,features["prior"][...,:2]/2.,features["aux"][...,22:24]/2.,
             features["split"][...,:1],features["split"][...,7:8],features["split"][...,14:15],
             x[...,NREAD+6:NREAD+8]),axis=-1)
    assert extra.shape[-1]==S_EXTRA
    return np.concatenate((raw,extra),-1).clip(-10.,10.),z,speed,states[...,0]

def lookup(z,speed,f):
    r=envelope_fit(0.,z,speed,f,"observer_pair")
    return np.r_[r["model"],r["spread"],r["mode"]]

@torch.no_grad()
def prep_fold(split,out):
    setup(41101)
    model=attention_at("smooth","gate_features",41101)
    inputs=[];surfaces=[];largest=0.
    for tag in chunks_c(split):
        with np.load(verify(DIR/f"dxcross/{tag}",False)/"legal.npz")as d:
            # Only the stationary branch. The data split never crosses a parent.
            x={k:d[k][:,0,:20]for k in ("x","prior","signal","tare","aux","split","static")}
        net_input=tens(x,"cpu")
        states=model.observe(net_input)[0].numpy()
        v,z,s,f=state_context(x,states)
        prior=[]
        for row in range(len(z)):
            prior.append(np.array([lookup(z[row,:k+1],s[row,:k+1],f[row,:k+1])for k in S_CUTS]))
        if not inputs:
            for k in S_CUTS:
                check=model.observe({name:t[:,:k+1]for name,t in net_input.items()})[0].numpy()
                largest=max(largest,float(abs(check-states[:,:k+1]).max()))
        inputs.append(v.astype("f"));surfaces.append(np.stack(prior))
    data=np.concatenate(inputs);a=np.concatenate(surfaces)
    assert largest<2.e-5 and np.isfinite(a).all()
    assert len(data)==C_FOLDS[split][1]
    save(out/"legal.npz",data=data,summary=a.astype("f"))
    result(dict(split=split,n=len(data),prefix=largest,cuts=S_CUTS,width=data.shape[-1]))

def load_table(split,targets,folder):
    d=dict(np.load(folder/"legal.npz"))
    if targets:
        seed,n,_=C_FOLDS[split]
        d["true"]=np.stack([latent_surface(seed,i,split)for i in range(n)])
    return d

def elastic_torch(y,forces):
    h,k,c,b=y.unbind(-1)
    q=forces/k[...,None]
    root=torch.sqrt(1.+4.*b[...,None]*q/.003)
    return h[...,None]-2.*q/(1.+root),k[...,None]*root,c

class Material(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.kind=k
        self.with_grid=k.startswith("grid")
        self.packet=k.startswith("packet")
        mask=np.ones(S_RAW+S_EXTRA)
        if self.packet:mask[S_RAW:]=0.
        self.enc=nn.Sequential(nn.Linear(len(mask),64),nn.SiLU())
        self.rep=nn.GRU(64,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(76,64),nn.SiLU(),nn.Linear(64,4))
        for name,v in dict(center=NORMAL,scale=AMPLITUDE,fgrid=S_FORCE,mask=mask).items():
            self.register_buffer(name,torch.as_tensor(v,dtype=torch.float32))
        self.register_buffer("ix",torch.tensor(S_CUTS,dtype=torch.int64))

    def forward(self,data,summary,only_last=False):
        state=self.rep(self.enc(data*self.mask))[0]
        v=state[:,-1:]if only_last else state.index_select(1,self.ix)
        if self.with_grid:
            average=((summary[...,:4]-self.center)/self.scale).clamp(-.98,.98)
            spread=summary[...,4:8]/self.scale
            mode=(summary[...,8:12]-self.center)/self.scale
            prior=torch.cat((average,spread,mode),dim=-1)
            bias=torch.atanh(average)
        else:prior=summary*0.;bias=summary[...,:4]*0.
        output=self.head(torch.cat((v,prior),-1))
        return self.center+self.scale*torch.tanh(output+bias)

    def loss(self,data,summary,truth,report=False):
        y=self(data,summary)
        true=truth[:,:1]
        measured,stiff,c=elastic_torch(y,self.fgrid)
        z,k,damping=elastic_torch(true,self.fgrid)
        if report:
            return torch.stack([v.square().mean().sqrt() for v in
                  ((measured-z)*1.e3,stiff-k,c-damping,(y[...,0]-true[...,0])*1.e3)])
        robust=lambda e:(torch.sqrt(1.+e.square())-1.).mean()
        if self.kind.endswith("label"):return robust(4.*(y-true)/self.scale)
        return robust((measured-z)/.00024)+.45*robust((stiff-k)/220.)+.10*robust((c-damping)/4.)

def shape_train(kind,seed,out,pilot=False):
    setup(seed);t0=time.perf_counter()
    a=tens(load_table("train",True,dep("train")))
    b=tens(load_table("tune",True,dep("tune")))
    model=Material(kind).cuda()
    rate=torch.tensor(.002,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=rate,capturable=True,weight_decay=.0005,fused=True)
    n=32 if pilot else S_N
    ids=torch.tensor(np.random.default_rng(seed).integers(len(a["data"]),size=(n,S_BATCH)),device="cuda")
    slot=torch.empty_like(ids[0])
    def execute():
        opt.zero_grad(set_to_none=True)
        val=model.loss(a["data"][slot],a["summary"][slot],a["true"][slot])
        val.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([val.detach(),grad.detach()])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph();curve=[];validation=[]
    with torch.cuda.stream(stream):
        for i in range(5):
            slot.copy_(ids[i]);curve.append(execute())
        with torch.cuda.graph(graph,stream=stream):stats=execute()
        for i in range(5,n):
            if i==2*n//3:rate.fill_(.0006)
            if i==9*n//10:rate.fill_(.0002)
            slot.copy_(ids[i]);graph.replay();curve.append(stats.clone())
            if (i+1)%512==0 or i==n-1:
                with torch.no_grad():check=model.loss(b["data"],b["summary"],b["true"],True).tolist()
                validation.append(check)
                print(kind,seed,i+1,np.round(check,4),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    scores=torch.stack(curve).cpu().numpy()
    assert np.isfinite(scores).all()and np.isfinite(validation).all()
    if out:
        torch.save(model.cpu().state_dict(),out/"material.pt")
        save(out/"learning.npz",curve=scores)
        result(dict(kind=kind,seed=seed,n=S_N,batch=S_BATCH,params=sum(v.numel()for v in model.parameters()),
                tune=validation,wall=time.perf_counter()-t0))
    return model

def open_shape(kind,folder):
    m=Material(kind)
    m.load_state_dict(torch.load(folder/"material.pt",map_location="cpu",weights_only=True))
    return m.eval()

def elastic_np(x):
    h,k,c,b=x.T
    q=S_FORCE/k[:,None]
    root=np.sqrt(1.+4.*b[:,None]*q/.003)
    return h[:,None]-2.*q/(1.+root),k[:,None]*root
def shape_error(x,y):
    z,k=elastic_np(x);truth,slope=elastic_np(y)
    e=z-truth;d=k-slope
    return np.column_stack((abs(x[:,0]-y[:,0])*1.e3,abs(x[:,1]-y[:,1]),abs(x[:,2]-y[:,2]),
               abs(x[:,3]-y[:,3]),1.e3*rms(e,1),rms(d,1),abs(e[:,6])*1.e3,abs(d[:,6])))
