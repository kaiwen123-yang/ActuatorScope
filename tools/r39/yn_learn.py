"""Estimate a positive semidefinite action-error second moment given one partial observation."""
from yn_error import *
import time
KINDS=("joint","fixed","atoms","free","diagonal","no_pair","no_trace","near","far","projection","no_history")
SEEDS=(67221,67222,67223)
FIELDS=("h","aux","forecast","row")
F=FEATURES+("yn_learn.py","mx_ynbasis.py",DIR/"ynbasis/summary/done.json")
def reference(x,y):
    s=dict(mean=y["t"].mean((0,1)).astype("f"))
    for k in FIELDS:s[k+"0"],s[k+"1"]=stats(x[k])
    return s
def design(x,s):
    return tuple(standard(x[k],s[k+"0"],s[k+"1"])for k in FIELDS)+(x["atom"].astype("f"),)
def trace(X):return X.diagonal(dim1=-2,dim2=-1).sum(-1)
def normalized(X):return X/trace(X)[...,None,None].clamp_min(1.e-9)
def distance(Z,t,w):
    v=Z-t
    return v.square().sum((-2,-1))+w*trace(v).square()
class Direction(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.seed=block(61,92,72)
        self.inputs=block(197,96,72)
        self.gru=nn.GRU(72,72,batch_first=True)
        self.future=nn.GRU(61,72,batch_first=True)
        self.global_state=block(216,128,96)
        self.axes=block(52,72,64)
        self.context=nn.Linear(96,64)
        self.mod=block(64,64,17)
        self.baseline=block(96,112,48*12+48)
        self.mass=nn.Linear(96,1)
        self.gate=nn.Linear(96,4)
        self.reg=nn.Parameter(torch.randn(72,64)*.05)
    def forward(self,h,p,x,rows,atoms):
        n,g=h.shape[:2];flat=lambda q:q.flatten(0,1)
        a=flat(atoms);r=flat(rows)
        context=self.gru(self.inputs(flat(h)),self.seed(flat(p))[None].contiguous())[1]
        if self.kind=="no_history":context=context*0.
        query=self.future(flat(x),context)[0]
        c=self.global_state(torch.cat((query.mean(1),query[:,-1],context[0]),-1))
        if self.kind=="fixed":c=c*0.;a=a*0.;r=r*0.
        f=self.axes(torch.cat((a,r),-1))+self.context(c)[:,None]+self.reg
        W=self.mod(f.tanh());weight=nn.functional.softplus(W[:,:,:1])
        driven=normalized(a.transpose(1,2)@(a*weight))
        # Learn low-rank linear combinations of complete motor directions; sign is retained.
        v=W[:,:,1:].transpose(1,2)@a
        cross=normalized(v.transpose(1,2)@v)
        u=self.baseline(c)
        q=u[:,:576].reshape(-1,12,48)
        free=normalized(q.transpose(1,2)@q)
        diag=torch.diag_embed(u[:,576:].softmax(-1))
        if self.kind=="atoms":M=driven
        elif self.kind in ("free","fixed"):M=normalized(.93*free+.07*diag)
        elif self.kind=="diagonal":M=diag
        else:
            stack=torch.stack((driven,cross,free,diag),1)
            M=normalized((stack*self.gate(c).softmax(-1)[:,:,None,None]).sum(1))
        return (M*torch.sigmoid(self.mass(c)-1.5)[:,:,None]).reshape(n,g,48,48)
    def loss(self,h,p,x,rows,atoms,t):
        M=self(h,p,x,rows,atoms)
        w=0. if self.kind=="no_trace"else .5 if self.kind=="projection"else .14
        e=distance(M,t,w).mean()
        if self.kind!="no_pair":e+=.22*distance(M[:,1]-M[:,0],t[:,1]-t[:,0],w).mean()
        return 170.*e
def name(k,i):return k+str(i)
def learn(k,i,out=None,steps=1950):
    setup(i);t=time.perf_counter()
    x=load_data("fit");y=load_data("fit",True);s=reference(x,y);a=design(x,s)
    net=Direction(k);target=y[k if k in ("near","far")else"t"]
    assert len(target)==432
    log=optimize(net,(*a,target),steps,32,i)
    assert np.isfinite(log).all()
    net.cpu().eval()
    with torch.no_grad():
        u=tensors([v[:16]for v in a],"cpu")
        r=net(*u);other=net(*(z[:,:1]for z in u))
        gap=float(abs(r[:,:1]-other).max());sym=float(abs(r-r.transpose(-2,-1)).max())
        eig=float(torch.linalg.eigvalsh(r.double()).min())
        assert gap<1.e-5 and sym<1.e-6 and eig> -1.e-6 and torch.isfinite(r).all()
    v=dict(kind=k,seed=i,n=len(target),steps=steps,start=float(log[:40,0].mean()),end=float(log[-40:,0].mean()),
       gap=gap,sym=sym,eig=eig,seconds=time.perf_counter()-t,memory=torch.cuda.max_memory_allocated()/1.e6)
    if out is not None:
        torch.save(net.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"trace.npz",trace=log);result(v)
    return v
def models(k,device="cpu"):
    r=[]
    for j in SEEDS:
        p=verify(DIR/"ynfit"/name(k,j));net=Direction(k);s=dict(np.load(p/"spec.npz"))
        net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        r.append((net.eval().to(device),s))
    return r
@torch.no_grad()
def predict(x,net,device="cpu"):
    v=tensors(design(x,net[0][1]),device)
    q=torch.stack([m(*v)for m,s in net]).mean(0).cpu().numpy().astype(float)
    return (q+q.swapaxes(-1,-2))*.5
