"""Noise-conditioned feedback response fields. Virtual samples carry no additional real measurements."""
from wa_model import nn,torch,energy,block,impact
from wa_fields import goals,parts
from wa_train import design,panel,scales,BASE
from mx_whprop import nodes,DATA,DIR,verify
import numpy as np
KINDS=("aligned","unordered","rotated","nocross","novariogram","recurrent")
SEEDS=(63111,63112,63113)
HFILES=DATA+BASE+("mx_whprop.py","wh_joint.py")
def refs(k):
    return (DIR/"wabase"/k/"done.json",)+tuple(DIR/"whprop"/t/"done.json"for t in nodes(k))
def data(k,teach,legal):
    file="supervise"if teach else "design"
    bank=[]
    for t in nodes(k):
        with np.load(verify(DIR/"whprop"/t)/(file+".npz"))as f:bank.append(f["G"])
    v=np.concatenate(bank)
    return goals(v,legal["L"]).astype("f")
def load_training():
    # The hidden perturbation is available only for paired simulation training.
    d,y=panel("fit",True)
    s=scales(d)
    xi=data("fit",True,d)
    assert xi.shape==y.shape==(432,2,3,30,48)
    return (*design(d,s),xi,d["probe"],y),s
def nonlinear_net(a):return nn.Sequential(nn.Linear(a,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
class FeedbackField(nn.Module):
    def __init__(self,k):
        super().__init__();assert k in KINDS;self.kind=k
        self.start=block(91,80,64);self.read=nn.GRU(197,64,batch_first=True)
        self.timeline=nn.GRU(104,64,batch_first=True);self.context=nn.Linear(64,32)
        self.channels=nn.Parameter(torch.randn(30,12)*.1)
        self.net=nonlinear_net(32+12+8+5+24+6)
        self.time=nn.GRU(48,48,batch_first=True)
        self.phys=nn.Linear(48,6);self.correction=nn.Linear(48,6)
        self.high=nn.Linear(48,1)
        self.level=nn.Linear(48,1)
        ij=np.triu_indices(24,k=1)
        self.register_buffer("left",torch.as_tensor(ij[0],dtype=torch.long))
        self.register_buffer("right",torch.as_tensor(ij[1],dtype=torch.long))
    def forward(self,h,p,x,r,hint,U,F,perturb):
        # There is no attention, pooling or normalization between generated samples.
        n,g,k=perturb.shape[:3];b=n*g
        flat=lambda v:v.flatten(0,1)
        v=self.read(flat(h),self.start(flat(p))[None].contiguous())[1]
        t=self.context(self.timeline(flat(x),v)[0][:,2:])
        A=flat(F).transpose(1,2).contiguous()
        anchor=A.reshape(b,30,4,8,6).transpose(2,3).reshape(b,30,8,24)
        y=torch.cat((t[:,None].expand(-1,30,-1,-1),self.channels[None,:,None].expand(b,-1,8,-1),
              flat(r)[:,:,None].expand(-1,-1,8,-1),flat(hint),anchor),-1)
        samples=flat(perturb)
        z=self.net(torch.cat((y[:,None].expand(-1,k,-1,-1,-1),samples.reshape(b,k,30,8,6)),-1))
        if self.kind=="recurrent":
            z=self.time(z.reshape(-1,8,48))[0].reshape(b,k,30,8,48)
        v=z.mean(-2)
        # Four physical priors, an interval from the actual estimated contact geometry and a new
        # simulation with the same synthetic feedback disturbance across all 30 channels.
        frame=self.high(z).squeeze(-1).softmax(-1)
        temporal=torch.einsum("bkjh,bjhd->bkjd",frame,flat(U))
        w=self.phys(v).softmax(-1)
        prior=torch.einsum("bkjh,bjhd->bkjd",w[...,:4],A)
        prior=prior+w[...,4:5]*temporal+3.*w[...,5:]*samples
        correction=self.correction(z).flatten(-2)
        out=prior+.15*correction
        out=out/(out.square().sum(-1,keepdim=True)+1.e-5).sqrt()
        return (out*self.level(v).sigmoid()).reshape(n,g,k,30,48)
    def loss(self,h,p,x,r,hint,U,F,noise,test,label):
        y=self(h,p,x,r,hint,U,F,noise)
        if self.kind=="rotated":label=label.roll(1,2)
        Y=label.flatten(0,1);P=y.flatten(0,1)
        v=test.flatten(0,1)
        pred=impact(P,v);truth=impact(Y,v)
        delta=P-Y
        loss=.40*energy(P.transpose(1,2),Y.transpose(1,2))+.40*energy(P.flatten(-2),Y.flatten(-2))/np.sqrt(30.)
        loss=loss+.28*(delta.mean(1)).square().sum(-1).mean()
        if self.kind!="unordered":
            loss+=.28*delta.square().sum(-1).mean()
            loss+=.25*(torch.tanh(12*pred)-torch.tanh(12*truth)).square().mean()
        if self.kind!="nocross":
            deficit=(y[:,1]-y[:,0])-(label[:,1]-label[:,0])
            if self.kind=="unordered":deficit=deficit.mean(1)
            loss+=.16*deficit.square().sum(-1).mean()
        sk=lambda a:torch.tanh(14.*torch.relu(a))
        loss+=.27*(sk(pred).mean(1)-sk(truth).mean(1)).square().mean()
        loss+=.38*(sk(pred[:,:,6:].amax(2)).mean(1)-sk(truth[:,:,6:].amax(2)).mean(1)).square().mean()
        if self.kind!="novariogram":
            def variogram(m):
                a=m[:,:,6:,:6]
                d=a.index_select(2,self.left)-a.index_select(2,self.right)
                return (d.square()+1.e-7).pow(.25).mean(1)
            loss+=2.*(variogram(pred)-variogram(truth)).square().mean()
        return loss
