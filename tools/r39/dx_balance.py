"""Contact readout after one-pass filtering. Projection enforces one algebraic balance only.
All calibration inputs are legal packets, all generalized-force labels are derived in the loss.
"""
from dx_touchlearn import *
BAL_FILES=TOUCHFILES+("dx_balance.py","mx_dxtouchfit.py")
BAL_MODELS=("plain_goal","plain","plain_blind","gravity","gravity_blind",
            "observer","observer_blind","aux","aux_blind","project","project_blind")
BAL_SEED=(41001,41002,41003)
REMOVE=(*range(42,48),*range(51,54),60,61,64,66)
# Halfwidths in nominal physical units. No inferred covariance claim.
S_T=SX[8:14].copy()
S_B=np.array([.004,.015,.014,.004,.009,.003])
S_F=.10
STEPS_Q=3072
BS_Q=96

def correction(j,body,shaft,force,var_b,var_t,var_f):
    inv=1./(var_b+var_t)
    f=(force/var_f+(j*inv*(body-shaft)).sum(-1,keepdim=True))/(1./var_f+(inv*j.square()).sum(-1,keepdim=True))
    d=inv*(body-shaft-j*f)
    return body-var_b*d,shaft+var_t*d,f

def projection_audit():
    rng=np.random.default_rng(4018400)
    q=rng.normal(size=(2048,19))
    q[:8,:6]=0.;q[8:32,:6]*=1.e-12
    j,b,t,f=(torch.as_tensor(v,dtype=torch.float64)for v in np.split(q,[6,12,18],axis=-1))
    vb=torch.as_tensor(S_B**2);vt=torch.as_tensor(S_T**2)
    body,tau,force=correction(j,b,t,f,vb,vt,S_F**2)
    A=np.tile(np.column_stack((np.eye(6),np.zeros(6))),(len(q),1,1))
    A[:,:,-1]=q[:,:6]
    H=np.concatenate((A,np.broadcast_to(np.eye(7),(len(q),7,7))),axis=1)
    Hw=H/(np.r_[S_B,S_T,S_F]**2)[None,:,None]
    # Completely independent direct solve over the six torques plus force.
    z=np.linalg.solve(Hw.transpose(0,2,1)@H,Hw.transpose(0,2,1)@q[:,6:,None])[...,0]
    err=float(abs(torch.cat([tau,force],-1).numpy()-z).max())
    residual=float((body-tau-j*force).abs().max())
    assert err<1.e-10 and residual<1.e-11,(err,residual)
    return dict(examples=len(q),zero_j=8,near_zero_j=24,max_solver_gap=err,constraint=residual)

class Balance(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in BAL_MODELS
        self.name=name
        self.plain=name.startswith("plain")
        self.gravity=name.startswith("gravity")
        self.body=name.startswith(("aux","project"))
        self.correct=name.startswith("project")
        mask=np.ones(NREAD+NFILT,dtype="f")
        if name.endswith("_blind"):mask[list(REMOVE)]=0.
        if self.plain:mask[NREAD:]=0.
        if self.gravity:
            mask[NREAD:]=0.;mask[NREAD+3]=1.
        for k,v in dict(mask=mask,kt=plant.KT,sx=SX,w=PRIOR_WEIGHT,sb=S_B,
                   vb=S_B**2,vt=S_T**2,sc=PHYS_SCALE[34:40]).items():
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32))
        self.encoder=nn.Sequential(nn.Linear(NREAD+NFILT+6,96),nn.SiLU())
        self.gru=nn.GRU(96,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,20))

    def forward(self,x,prior,baseline,h=None,tare=None):
        if tare is None:tare=prior[:,:1,8:14]-x[:,:1,NREAD+34:NREAD+40]*self.sc
        arm=x[:,:,54:60]*.30
        cur=tare+x[:,:,12:18]*(.5*self.kt)
        if self.plain or self.gravity:
            if self.gravity:f=baseline[:,:,3:4]
            else:f=x[:,:,60:61]*2. if self.name=="plain_goal"else x[:,:,60:61]*0.
            base=cat(f,f,.16*x[:,:,24:30],cur)
        else:base=prior[:,:,:14]
        z=cat(x*self.mask,(tare*.25).expand(-1,x.shape[1],-1))
        feature,hn=self.gru(self.encoder(z),h)
        y=self.head(feature)
        direct=base+2.*self.sx*y[:,:,:14]
        b=base[:,:,8:14]+arm*base[:,:,:1]+2.*self.sb*y[:,:,14:]
        if self.correct:
            _,tau,f=correction(arm,b,direct[:,:,8:14],direct[:,:,:1],self.vb,self.vt,S_F**2)
            state=cat(f,direct[:,:,1:8],tau)
        else:state=direct
        return state,b,direct,hn,tare

    def loss(self,d,truth,report=False):
        selected,b,direct,*_=self(**d)
        err=selected-truth
        if report:
            return torch.stack([v.square().mean().sqrt()for v in
              (err[:,:,0],err[:,FOCUS,0],err[:,:,1],err[:,:,2:8],err[:,:,8:14])])
        def cost(z):return torch.sqrt(z*z+1.)-1.
        v=(.75*cost(err/self.sx)+.25*cost((direct-truth)/self.sx))*self.w
        loss=v.mean()
        if self.body:
            target=truth[:,:,8:14]+d["x"][:,:,54:60]*.30*truth[:,:,:1]
            loss=loss+.28*cost((b-target)/self.sb).mean()
        return loss

def sample_frames(split,small=False):
    d,y=inputs_touch(split,short=small)
    return {k:v.flatten(0,1)for k,v in d.items()},y["y"].flatten(0,1)

def fit_state(name,seed,out=None,loader=sample_frames,small=False,steps=STEPS_Q):
    setup(seed);t0=time.perf_counter()
    d,y=loader("train",small)
    dv,yv=(d,y)if small else loader("tune",False)
    net=Balance(name).cuda()
    lr=torch.tensor(.002,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0004,fused=True,capturable=True)
    steps=24 if small else steps
    samples=np.random.default_rng(seed).integers(0,len(y),(steps,2*BS_Q))
    ids=torch.tensor(samples,device="cuda");batch=torch.empty_like(ids[0])
    def step():
        opt.zero_grad(set_to_none=True)
        loss=net.loss({k:v[batch]for k,v in d.items()},y[batch])
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph();scores=[];logs=[]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(4):
            batch.copy_(ids[j]);logs.append(step())
        with torch.cuda.graph(graph,stream=stream):stats=step()
        for j in range(4,steps):
            if j==steps*2//3:lr.fill_(.00055)
            if j==steps*9//10:lr.fill_(.00016)
            batch.copy_(ids[j]);graph.replay();logs.append(stats.clone())
            if (j+1)%768==0 or j+1==steps:
                with torch.no_grad():s=net.loss(dv,yv,True).tolist()
                scores.append(s)
                print(name,seed,j+1,np.round(s,5),round(time.perf_counter()-t0,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    a=torch.stack(logs).cpu().numpy()
    assert np.isfinite(a).all()and np.isfinite(scores).all()and np.std(a[:,0])>0.
    if out:
        torch.save(net.cpu().state_dict(),out/"model.pt")
        save(out/"learning.npz",log=a)
        result(dict(name=name,seed=seed,steps=steps,batch=2*BS_Q,examples=len(y),params=sum(p.numel()for p in net.parameters()),
              tune=scores,final=float(a[-128:,0].mean()),elapsed_wall=time.perf_counter()-t0))
    return net

def balance_model(name,seed,graph="dxbalance"):
    net=Balance(name)
    path=verify(DIR/graph/f"{name}_{seed}")
    net.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True))
    return net.eval()
