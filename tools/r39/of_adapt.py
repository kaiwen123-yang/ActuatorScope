"""Cross-fit a policy-conditioned residual on frozen previews. Group splits never separate siblings."""
from mx_oftransfer import *
from of_response import torch,nn,normal,apply_norm,optimize,tensors
from mx_ofrisk import matched
from of_drive import encoding
CROSS_FILES=SRC_TRANSFER+("mx_oftransfer.py","of_adapt.py",DIR/"oftransfer/summary/done.json")
ADAPT=("masked","explicit","sequence")
INIT=(46601,46602,46603)
def opposite(r):return sum(CPARENTS)-r
def sizes():
    return np.array(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
def oldcut():
    return np.array(json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]["drive"])
def get_inputs(r,indices):
    v=[];p=[]
    for i in indices:
        with np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz")as z:v.append(dict(z))
        p.append(decision(r,i))
    d={k:np.concatenate([q[k]for q in v])for k in v[0]}
    s={k:np.concatenate([q[k]for q in p])for k in p[0]}
    active=d["gain"]>0.;active[:,[k for k in range(len(OPTIONS))if k not in DEPLOY]]=False
    return d,s,active
def get_truth(r,indices):
    v=[]
    for i in indices:
        with np.load(verify(DIR/"ofcontrol"/cid(r,i))/"eval.npz")as z:v.append(z["y"])
    a=np.concatenate(v)
    return a[...,16:40]-a[:,:,:1,16:40],a
def inputs_a(d,s,masked):
    x,_,_=encoding(d,sizes(),"drive")
    c,b,m,q,z,w,spec=x;n,r=m.shape[:2]
    law=d["feedback"]*float(not masked)/UNIT
    feature=np.concatenate((s["risk"][...,None],np.arcsinh(s["pred"]/sizes()[:,None])),axis=-1)
    prior=feature.reshape(n,r,2,12,4).transpose(0,1,3,2,4).reshape(n,r,12,8)
    context=np.concatenate((q,law,abs(law)),axis=-1)
    feat=np.concatenate((b,m,spec,prior,np.broadcast_to(context[:,:,None],(n,r,12,22))),axis=-1)
    # NR common features carry the posterior; wave preserves all eleven temporal blocks.
    p=(s["risk"]/1.15).clip(.002,.998)
    return (feat.astype("f"),w),np.log(p/(1.-p)).astype("f"),np.arcsinh(s["pred"]/sizes()[:,None]).astype("f")
class PolicyResidual(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key
        self.local=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,12))
        self.recurrent=nn.GRU(18,24,batch_first=True)
        self.body=nn.Sequential(nn.Linear(37+41+56+8+22+24,88),nn.SiLU(),nn.Linear(88,56),nn.SiLU(),nn.Linear(56,10))
        self.register_buffer("tau",torch.tensor([.10,.5,.9]))
    def forward(self,x,w,old,amount):
        n,r=x.shape[:2]
        if self.key=="sequence":
            _,u=self.recurrent(w.reshape(-1,11,18));time=u[0].reshape(n,r,12,24)
        else:
            u=self.local(w);time=torch.cat((u.mean(-2),u.amax(-2)),-1)
        raw=self.body(torch.cat((x,time),-1)).reshape(n,r,12,2,5).transpose(2,3).reshape(n,r,24,5)
        alarm=old+raw[...,0];extreme=raw[...,1]
        shift=amount+.9*raw[...,2:].tanh()
        return alarm,extreme,shift
    def loss(self,x,w,old,amount,up,peak,truth,valid):
        alarm,extreme,shift=self(x,w,old,amount)
        ce=nn.functional.binary_cross_entropy_with_logits
        a=ce(alarm,up,reduction="none")
        b=ce(extreme,peak,reduction="none")*(1.+4.*peak)
        e=truth[...,None]-shift[...,None,:]
        c=torch.maximum(self.tau*e,(self.tau-1.)*e).mean((-2,-1))
        loss=(a+.36*b+.64*c+.09*(alarm-old).square()).mean(-1)
        return (loss*valid).sum()/valid.sum().clamp_min(1.)
def fit_a(r,k,j,out):
    setup(j);ids=range(48);d,s,ok=get_inputs(r,ids);y,_=get_truth(r,ids)
    a,b,c=inputs_a(d,s,k=="masked");st=normal(a);model=PolicyResidual(k)
    up=(y>DRY).mean(1);large=(y>sizes()).mean(1)
    truth=np.arcsinh(y/sizes()).transpose(0,2,3,1)
    trace=optimize(model,(*apply_norm(a,st),b,c,up,large,truth,ok),640,8,j)
    torch.save(model.cpu().eval().state_dict(),out/"net.pt");save(out/"stats.npz",**st);save(out/"trace.npz",curve=trace)
    result(dict(root=r,method=k,seed=j,steps=len(trace),n=48,tail=float(trace[-40:,0].mean())))
def label(r,k,s):return f"{r}_{k}_{s}"
def models_a(r,k):
    resultset=[]
    for s in INIT:
        p=verify(DIR/"ofadapt"/label(r,k,s))
        net=PolicyResidual(k);net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        resultset.append((net.eval(),dict(np.load(p/"stats.npz"))))
    return resultset
@torch.no_grad()
def predict_a(d,s,k,models):
    x,b,c=inputs_a(d,s,k=="masked")
    vals=[]
    for net,st in models:
        a,p,u=net(*tensors((*apply_norm(x,st),b,c),"cpu"))
        v=np.sort(u.numpy().astype(float),axis=-1)
        vals.append(dict(risk=a.sigmoid().numpy()+.15*p.sigmoid().numpy(),amount=np.sinh(v)*sizes()[:,None]))
    return {k:v.mean(0)for k,v in pack(vals).items()}
