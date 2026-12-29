"""Joint current-state, drive-change and 50-ms branch response prediction.
The two observation heads run before any proposed action or requested future target is read.
"""
from mx_dxduet import *
from dx_balance import setup,torch,nn,tens,cat,SX,PRIOR_WEIGHT
from scipy.stats import t as student

UF=D_SIGNED+("mx_dxduet.py","dx_duonet.py","dx_balance.py","dx_touchlearn.py","mx_dxtouch.py",
              DIR/"dxduet/summary/done.json")
PSEED=(41101,41102,41103)
U_STEPS=3072
U_BATCH=80
BLEND_D=("gate_roll","gate_features","gate_pair","gate_linked","gate_free")
DUO_NETS=("plain","bias","filter","roll","features","latent","project","interaction","linked","linked_free",*BLEND_D)
USE_DIRECTIONS=("features","latent","project","interaction","linked","linked_free",*BLEND_D[1:])
USE_LATENT=("latent","project","linked","gate_linked")
USE_PAIR=("interaction","linked","linked_free","gate_pair","gate_linked","gate_free")
APPLY_MECH=("project","linked","linked_free","gate_linked","gate_free")
USE_ROLL=("roll","gate_roll",*USE_DIRECTIONS)
SIG_D=np.r_[.17,.17,SX[2:8]*1.4,SX[8:]*1.8]
SIG_R=np.r_[.24,.24,.28,.45,[.025,.115,.11,.035,.11,.030],[.034,.150,.140,.012,.060,.012]]
SIG_E=np.r_[.045,.045,.052,.042,[.004,.020,.023,.005,.025,.005],[.004,.018,.020,.003,.012,.002]]
WEIGHT_R=np.r_[3.,3.,2.,1.,np.ones(12)*.50]
H_D=112

def load_duet(split,mode="both",batch_count=None):
    assert mode in ("features","labels","both")
    rows=[];truth=[];tags=[]
    for task in parts_d(split)[:batch_count]:
        p=verify(DIR/"dxduet"/task,False)
        if mode!="labels":
            with np.load(p/"legal.npz")as v:
                assert set(v)==set(X_D)
                rows.append({k:v[k]for k in X_D})
        if mode!="features":
            with np.load(p/"labels.npz")as v:
                truth.append({k:v[k]for k in ("state","theta","response")});tags.append(v["meta"])
    def combine(data):
        return {k:np.concatenate([v[k]for v in data])for k in data[0]}if data else None
    return combine(rows),combine(truth),np.concatenate(tags)if tags else None

def flatten_data(a):return {k:v.flatten(0,1)for k,v in a.items()}

class Duo(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in DUO_NETS
        self.kind=kind
        mask=np.ones(NREAD+NFILT)
        if kind in ("plain","bias"):mask[NREAD:]=0.
        if kind=="bias":mask[NREAD+3]=1.
        mask[list(MASKED)]=0.
        for k,v in dict(mask=mask,kt=plant.KT,sx=SIG_D,sr=SIG_R,se=SIG_E,wx=PRIOR_WEIGHT,
                       wr=WEIGHT_R).items():self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32))
        self.encoder=nn.Sequential(nn.Linear(NREAD+NFILT+12+N_SPLIT,H_D),nn.SiLU())
        self.memory=nn.GRU(H_D,H_D,batch_first=True)
        self.readout=nn.Sequential(nn.Linear(H_D,H_D),nn.SiLU(),nn.Linear(H_D,22))
        self.actions=nn.Sequential(nn.Linear(H_D+34+7+14+64,144),nn.SiLU(),nn.Linear(144,H_D),nn.SiLU(),nn.Linear(H_D,68))
    def observe(self,d,h0=None):
        k=self.kind
        y=d["signal"];u=d["x"]*self.mask
        phi=d["split"]if k in USE_DIRECTIONS else d["split"]*0.
        z=cat(u,.25*d["tare"],.25*y,phi)
        h,hn=self.memory(self.encoder(z),h0)
        raw=self.readout(h)
        theta=2.65*torch.tanh(raw[:,:,14:21]/2.65)
        gate=torch.sigmoid(raw[:,:,21:22])
        if k in ("plain","bias"):
            f0=d["static"]if k=="bias"else d["static"]*0.
            x0=cat(f0,f0,.16*u[:,:,24:30],y*self.kt)
        elif k in APPLY_MECH:
            aux=d["aux"]
            adj=(aux[:,:,2:16].view(*theta.shape[:-1],2,7)*theta.unsqueeze(2)).sum(3)
            force=(aux[:,:,:2]-adj).clamp(0.,9.)
            static=(d["static"]+(aux[:,:,16:22]*theta[:,:,1:]).sum(2,keepdim=True)).clamp(0.,9.)
            # This is an explicit local regularized inversion followed by a learned blending weight.
            end=force[:,:,1:]+gate*(static-force[:,:,1:])
            x0=cat(end,force.mean(-1,keepdim=True),d["prior"][:,:,2:])
        else:x0=d["prior"]
        values=x0+2.*self.sx*raw[:,:,:14]
        return values,theta,h,hn
    def offer(self,d,x,theta,h):
        k=self.kind
        c=d["signal"]
        now=cat(x[:,:,:1],x[:,:,:1]*0.,x[:,:,:1],x[:,:,:1]*0.,c.abs(),x[:,:,8:14].abs())
        anchor=now.unsqueeze(2).expand(-1,-1,4,-1)
        if k in USE_ROLL:
            anchor=d["forecast"]
            info=((anchor-now.unsqueeze(2))/self.sr).clamp(-8.,8.)
        else:info=anchor*0.
        # Known tare and measurements have already been used in the state head.
        m=cat(x[:,:,:2]/2.,x[:,:,2:8]/.1,(x[:,:,8:14]-d["tare"]*self.kt)/.4)
        rep=cat(h,d["act"],theta,m.clamp(-10.,10.),info.flatten(-2))
        head=self.actions(rep)
        raw=head[:,:,:64].reshape(*h.shape[:-1],4,REPLY)
        if k in BLEND_D:
            # A single trust weight per physical quantity group, shared by all actions.
            # A response cannot acquire a spurious action difference solely by changing this weight.
            g=torch.sigmoid(head[:,:,64:]+1.7)
            w=cat(g[:,:,:1].expand(-1,-1,3),g[:,:,1:2],g[:,:,2:3].expand(-1,-1,6),
                  g[:,:,3:4].expand(-1,-1,6)).unsqueeze(2)
            anchor=now.unsqueeze(2)+w*(anchor-now.unsqueeze(2))
        v=raw[:,:,:2]*self.sr*1.5
        a=v[:,:,1:2]+raw[:,:,2:]*self.se*2.
        return anchor+torch.cat((v,a),2)

    def forward(self,d,h0=None):
        x,theta,h,last=self.observe(d,h0)
        return x,theta,self.offer(d,x,theta,h),last

    def loss(self,inputs,labels,report=False):
        x=flatten_data(inputs);t=flatten_data(labels)
        y,theta,f,_=self(x)
        e=y-t["state"];q=f-t["response"];a=q[:,:,2:]-q[:,:,1:2]
        h=theta-t["theta"]
        if report:
            return torch.stack([v.square().mean().sqrt()for v in
                (e[:,:,0],e[:,:,2:8],e[:,:,8:14],h[:,:,0],h[:,:,1:],q[:,:,0,0],q[:,:,1:,1],a[:,:,:,0])])
        def robust(z):return torch.sqrt(1.+z.square())-1.
        level=(robust(e/self.sx)*self.wx).mean()
        profile=(robust(q/self.sr)*self.wr).mean()
        effect=(robust(a/self.se)*self.wr).mean()
        loss=level+.45*profile+.22*effect
        if self.kind in USE_LATENT:loss+=.18*robust(h).mean()
        if self.kind in USE_PAIR:
            assert inputs["x"].shape[1]==2
            interaction=robust((a[1::2]-a[::2])/self.se)*self.wr
            diff=robust((e[1::2]-e[::2])/self.sx)*self.wx
            loss+=.18*interaction.mean()+.10*diff.mean()
        return loss

def compute_sets(split,short):
    x,y,t=load_duet(split,batch_count=1 if short else None)
    return tens(x),tens(y)

def learn_duo(k,seed,out=None,loader=compute_sets,pilot=False,steps=U_STEPS):
    setup(seed);now=time.perf_counter()
    x,y=loader("train",pilot)
    dv,tv=(x,y)if pilot else loader("tune",False)
    model=Duo(k).cuda()
    lr=torch.tensor(.0017,device="cuda")
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,fused=True,capturable=True)
    steps=32 if pilot else steps
    ids=np.random.default_rng(seed).integers(0,len(x["x"]),(steps,U_BATCH))
    indexes=torch.tensor(ids,device="cuda")
    at=torch.empty_like(indexes[0])
    # One parent's two conditions remain adjacent throughout the update.
    def step():
        optimizer.zero_grad(set_to_none=True)
        objective=model.loss({n:v[at]for n,v in x.items()},{n:v[at]for n,v in y.items()})
        objective.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        optimizer.step()
        return torch.stack([objective.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph();scores=[];logs=[]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(5):
            at.copy_(indexes[i]);logs.append(step())
        with torch.cuda.graph(graph,stream=stream):u=step()
        for i in range(5,steps):
            if i==steps*2//3:lr.fill_(.00049)
            if i==steps*9//10:lr.fill_(.00014)
            at.copy_(indexes[i]);graph.replay();logs.append(u.clone())
            if (i+1)%768==0 or i==steps-1:
                with torch.no_grad():s=model.loss(dv,tv,True).tolist()
                scores.append(s)
                print(k,seed,i+1,np.round(s,5),round(time.perf_counter()-now,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    a=torch.stack(logs).cpu().numpy()
    assert np.isfinite(a).all()and np.isfinite(scores).all()and np.std(a[:,0])>0.
    if out:
        torch.save(model.cpu().state_dict(),out/"weights.pt")
        save(out/"training.npz",logs=a)
        result(dict(kind=k,seed=seed,steps=steps,batch_parents=U_BATCH,
           parameters=sum(p.numel()for p in model.parameters()),parents=len(x["x"]),tune=scores,
           final=float(a[-128:,0].mean()),memory_MB=torch.cuda.max_memory_reserved()/1.e6,
           wall=time.perf_counter()-now))
    return model

def get_duo(k,seed,graph="dxduofit"):
    m=Duo(k)
    m.load_state_dict(torch.load(verify(DIR/graph/f"{k}_{seed}")/"weights.pt",map_location="cpu",weights_only=True))
    return m.eval()
