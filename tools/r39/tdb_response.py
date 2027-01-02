"""Local response-aware fitting of a bounded parameter residual, without reading future measurements at inference."""
from mx_tda import np,SPLITS,load
from mx_tulabel import labels as generator_labels
from mx_trfit import seed,torch
from torch import nn
KINDS=("transfer","levels","action","cross","physical","mass_gain","small_inputs")
# normalized trust radii for mass and eleven groups of six per-axis coordinates
TRUST=np.r_[.025,np.repeat([.32,.23,.28,.25,.35,.30,.28,.32,.25,.32,.25],6)]
BOX=np.r_[1.51,np.full(6,2.8),np.ones(60)]
def targets(s,n):
    r=SPLITS[s][0]
    a=np.stack([generator_labels(r,i,s)[0]for i in range(n)])
    assert a.shape==(n,2,67)
    return a.astype("f")
class Refiner(nn.Module):
    def __init__(self,k,mu,sd):
        super().__init__()
        self.method=k
        self.register_buffer("mu",torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer("sd",torch.as_tensor(sd,dtype=torch.float32))
        self.register_buffer("box",torch.as_tensor(BOX,dtype=torch.float32))
        τ=TRUST.copy()
        if k=="mass_gain":τ[7:]=0.
        self.register_buffer("radius",torch.as_tensor(τ,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(485,224),nn.SiLU(),nn.Linear(224,160),nn.SiLU(),nn.Linear(160,128),
                 nn.SiLU(),nn.Linear(128,67))
        nn.init.normal_(self.net[-1].weight,0.,.004)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,z):
        a=((x-self.mu)/self.sd).clamp(-7.,7.)
        if self.method=="small_inputs":a=torch.cat([a[...,:81],a[...,81:]*0.],-1)
        u=self.net(a).tanh()
        y=torch.maximum(-self.box,torch.minimum(self.box,z+u*self.radius))
        return y,u
    def objective(self,x,z,level,delta,cross,true):
        est,u=self(x,z)
        v=torch.cat([est-z,torch.ones_like(z[...,:1])],-1)
        def measure(a,M):
            q=(a*(M@a.unsqueeze(-1)).squeeze(-1)).sum(-1)
            # A small flooring term avoids singular gradients from near-exact fits.
            return torch.sqrt(q.clamp_min(0.)+1.e-4).mean()
        ordinary=measure(v,level)
        response=measure(v,delta)
        interaction=measure(v.flatten(1),cross)
        params=(est-true).square().mean()
        penalty=.035*u.square().mean()
        if self.method=="physical":total=2.5*params
        elif self.method=="levels":total=ordinary
        elif self.method=="action":total=ordinary+2.5*response
        elif self.method=="cross":total=.10*ordinary+2.5*response+1.5*interaction
        else:total=ordinary+2.5*response+1.5*interaction
        cost=total+penalty
        return cost,torch.stack((cost,ordinary,response,interaction,params,penalty)).detach()
@torch.no_grad()
def correct(nets,x,z,scale=1.):
    a=torch.as_tensor(x,dtype=torch.float32);b=torch.as_tensor(z,dtype=torch.float32)
    t=torch.stack([m(a,b)[0]-b for m in nets]).mean(0).cpu().numpy()
    return np.clip(z+scale*t,-BOX,BOX)
