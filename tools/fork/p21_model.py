"""P21: sensor-history encoder, four explanation weights and causal response readout."""
import torch
from torch import nn
from .p21_encoder import Encoder, KINDS

SIZES={"small":(96,2),"base":(192,4)}


def normalize(x):
    # JL, friction scale, integer delay, filter, speed, acceleration
    return torch.stack([(x[...,0]-.006)/.003,(x[...,1]-1.)/.4,
                        (x[...,2]-2.5)/1.5,(x[...,3]-.55)/.45,
                        (x[...,4].log()-3.5)/4.,(x[...,5].log()-10.)/6.],-1)


class Actuator(nn.Module):
    def __init__(self,kind,size):
        super().__init__()
        width,layers=SIZES[size]
        self.kind=kind
        self.encoder=Encoder(kind,width,layers,4)
        self.delta=nn.Linear(width,1,bias=False)
        self.coeff=nn.Linear(width,24,bias=False)
        self.basis=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,24))
        self.register_buffer("unit",torch.tensor([.30,4.,2.5]))
        self.register_buffer("limits",torch.tensor([.08,2.,1.25]))

    def forward(self,sample):
        # Public datatypes: [B,240,8], [B,6,24], [B,4], [B,4,6], [B,4,7,T,3].
        energy=sample["raw_info" if self.kind=="unprojected" else "info"]
        enc=self.encoder(sample["rx"],energy)
        ctx=enc["context"]
        delta=self.delta(ctx).float().squeeze(-1).tanh()
        prior=sample["weights"]
        params=normalize(sample["params"])
        center=(prior[...,None]*params).sum(1)
        offsets=params-center[:,None]
        vote=(offsets*delta[:,None]).sum(-1)
        w=(prior.clamp_min(1.e-20).log()+2.*torch.tanh(vote)).softmax(1)
        world=sample["world"]
        B,_,_,T,_=world.shape
        base=(w[:,:,None,None,None]*world).sum(1)
        # Inference uses physical predictions only, from the SAME world cut.
        # Weighted covariance with a proposed parameter direction divided by channel scale.
        contrast=world-world[:,:,:1]
        direction=((prior*vote)[:,:,None,None,None]*contrast).sum(1)
        variation=(world-base[:,None]).abs()
        spread=(w[:,:,None,None,None]*variation).sum(1)
        time=(torch.arange(T,device=world.device,dtype=torch.float32)/T).view(1,1,T,1)
        # No right context: a given physical prefix is invariant to the candidate suffix.
        U=self.unit
        features=torch.cat([base/U,(base-base[:,:1])/U,spread/U,direction/U,
                            (world[:,0]-base)/U,time.expand(B,7,T,1)],-1)
        basis=self.basis(features).float().view(B,7,T,3,8)
        coeff=self.coeff(ctx).float().mean(1).view(B,1,1,3,8)
        correction=self.limits*torch.tanh((basis*coeff).sum(-1)/2.)
        return dict(y=base+correction,weights=w,theta=center+delta,
                    attention=enc["attention"],strength=enc["strength"])


def loss(prediction,target):
    y=prediction["y"]
    truth=target["y"]
    err=(y-truth)/target["scales"]
    absolute=torch.log1p((err.square().mean(2)+1e-8).sqrt()).mean()
    diff=err[:,1:]-err[:,:1]
    effect=torch.log1p((diff.square().mean(2)+1e-8).sqrt()).mean()
    def bill(trajectory):
        return ((trajectory[...,0]-target["ref"][:,None]).square().mean(-1)+1e-12).sqrt()*1000.
    r=bill(y)-bill(truth)
    gap=torch.log1p((r-r.mean(1,keepdim=True)).abs()).mean()
    param=((prediction["theta"]-normalize(target["theta"])).abs()*target["mask"]).sum()/target["mask"].sum()
    return absolute+1.3*effect+.12*gap+.25*param


def selftest():
    torch.set_num_threads(1)
    torch.manual_seed(2120)
    d={"rx":torch.randn(4,240,8),"weights":torch.rand(4,4).softmax(-1),
       "params":torch.rand(4,4,6)+.01,"world":torch.randn(4,4,7,40,3)}
    d["rx"][:,:,4]=0.; d["rx"][:,:,3]=.002
    d["params"][:,:,0]*=.006
    d["info"]=torch.rand(4,6,24)
    d["raw_info"]=2*d["info"]
    for kind in KINDS:
        model=Actuator(kind,"small")
        v=model(d)
        v["y"].square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert model.encoder.query.grad.abs().sum()>0
        with torch.no_grad():
            swap=[0,4,3,2,1,6,5]
            swapped=model(dict(d,world=d["world"][:,:,swap]))
            torch.testing.assert_close(swapped["y"],v["y"][:,swap])
            x=d["world"].clone()
            x[:,:,:,20:]+=1.
            changed=model(dict(d,world=x))
            torch.testing.assert_close(changed["y"][:,:,:20],v["y"][:,:,:20])
            torch.testing.assert_close(changed["weights"],v["weights"])
            dirty=model(dict(d,y=torch.rand(4,7,40,3),theta=torch.randn(4,6),level="bogus"))
            torch.testing.assert_close(dirty["y"],v["y"])
            if kind=="guided":
                zero=model(dict(d,info=torch.zeros_like(d["info"])))
                torch.testing.assert_close(zero["weights"],d["weights"])
                torch.testing.assert_close(zero["y"],(d["weights"][:,:,None,None,None]*d["world"]).sum(1))
    print("PASS causal prefix, fixed belief, candidate order, label invariance, zero evidence and gradients")


if __name__=="__main__":
    selftest()
