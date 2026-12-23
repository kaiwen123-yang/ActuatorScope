"""Set-valued electromechanical continuation. Phase is shared across every action at one decision.
No transmitter delay, receiver displacement, simulator state or oracle outcome enters forward().
"""
import torch as t
from torch import nn
import torch.nn.functional as F
import p1t_net as base
import p1t_loss as previous
from p1t_net import mlp,OFFSETS,tile,LATENT
MODES=('phase','gru','point','separate')
def measures(w):
    # Input order: history, phase, action, step, q/shaft/current. Raw outputs are in physical units.
    q=w[...,0]*80.;s=w[...,1]*1.5;i=w[...,2]*1.7
    rms=lambda x:(x.square().mean(-1)+1.e-12).sqrt()
    return t.stack((rms(q),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)),-1)
def relative(y):
    z=y-y[:,:,:1]
    return t.cat((-z[...,:1],z[...,1:]),-1)
def worst(y):
    return t.cat((y[...,:1].amin(1),y[...,1:].amax(1)),-1)
class Envelope(nn.Module):
    def __init__(self,w):
        super().__init__()
        # A estimates admissible allocations of the effective lag, not the actual realized clock.
        self.support=mlp(w+18+3+8*base.FEATURES,160,7)
        self.dynamics=nn.Sequential(nn.Linear(21+6+LATENT+7,128),nn.SiLU(),
                    nn.Linear(128,112),nn.SiLU())
        self.knots=nn.Linear(112,6*3)
        self.high=nn.Linear(112,7*5)
        self.phase=mlp(20,64,32)
        self.time=nn.Sequential(nn.Linear(112,32),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(32*10,96),nn.SiLU(),nn.LayerNorm(96))
        self.consequence=nn.Sequential(nn.Linear(96*3+2*32+5+12+7,192),nn.SiLU(),
                  nn.Linear(192,96),nn.SiLU(),nn.Linear(96,8))
        self.register_buffer('max_slope',t.tensor([.107,.75,.61]))
        self.register_buffer('unit',t.tensor([8.,.32,.20,.23,.14]))
        base.zero(self.knots)
        base.zero(self.high)
        with t.no_grad():self.support[-1].bias.fill_(1.)
    def forward(self,signal,cmd,y,latent,risk):
        # cmd, y, latent: one history per row with 8 actions and 10 time samples.
        n,b,h=y.shape[:3]
        permission=self.support(signal).float()
        p=permission.sigmoid()
        edge=(p[:,:-1]*p[:,1:]).clamp(min=1e-10).sqrt()
        point=self.dynamics(t.cat([cmd,y,latent,p[:,None,None].expand(-1,b,h,-1)],-1))
        change=self.knots(point).float().unflatten(-1,(6,3)).tanh()*self.max_slope
        change=change*edge[:,None,None,:,None]
        displacement=F.pad(change.cumsum(-2),(0,0,1,0))
        wave=y[...,None,3:6]+displacement-displacement.mean(-2,keepdim=True)
        wave=wave.permute(0,3,1,2,4)
        # A dense maximum must be at least as large as every point sample in the predicted path.
        knots=self.high(point).float().unflatten(-1,(7,5)).permute(0,3,1,2,4)
        qr,ip,ir,sp,sr=knots.unbind(-1)
        eq=lambda x,r:(1.e-10+(x*t.exp(.74*r.tanh())).square().mean(-1)).sqrt()
        q,tau,i=wave.unbind(-1)
        dense=t.stack([80.*eq(q,qr),1.7*(i.abs()+F.softplus(ip-2.2)).amax(-1),1.7*eq(i,ir),
            1.5*(tau.abs()+F.softplus(sp-2.2)).amax(-1),1.5*eq(tau,sr)],-1)
        sample=measures(wave)
        m=relative(sample)/self.unit;g=relative(dense)/self.unit
        # Subtract baseline and candidate at exactly the SAME possible source offset.
        phase=self.phase(t.cat([m,g,sample/self.unit,dense/self.unit],-1)).float()
        center=worst(t.cat([m,g],1))
        slots=self.fuse(self.time(point).flatten(-2)).float()
        reference=slots[:,:1].expand_as(slots)
        summary=t.cat([slots,reference,slots-reference,phase.mean(1),phase.amax(1),center,
                       risk[...,:12],p[:,None].expand(-1,b,-1)],-1)
        output=self.consequence(summary).float()
        response=t.cat([center+output[...,:5],output[...,5:]],-1)
        return permission,wave,dense,response
class System(nn.Module):
    def __init__(self,mode,backbone):
        super().__init__()
        self.mode=mode;self.backbone=backbone
        self.outcome=Envelope(backbone.w)
    def forecast(self,state,f,rx,support,c):
        b=self.backbone;n,k,h,_=f.shape
        expanded=tuple(tile(v,k)for v in state)
        _,y,z,a=b.autonomous(expanded,f.flatten(0,1))
        y=y.reshape(n,k,h,6);z=z.reshape(n,k,h,LATENT);a=a.reshape(n,k,h,21)
        r=b.action(a,y,z)
        evidence=t.cat([state[1],c,rx,support.flatten(1)],1)
        inputs=(evidence,a,y,z,r)
        if self.mode=='separate':inputs=tuple(v.detach()for v in inputs)
        return y,r,self.outcome(*inputs)
    def forward(self,c,x,rx,info,taps,plans):
        m=self.backbone
        _,one,flags,rates,wt,states=m.scan(m.initial(c),x,rx,info,taps,OFFSETS)
        n=len(c)
        b,k,h=plans.shape[1:4]
        blend=tuple(t.stack(v,1).flatten(0,1)for v in zip(*states))
        _,y,z,a=m.autonomous(tuple(tile(v,k)for v in blend),plans.flatten(0,2))
        y=y.reshape(n,b,k,h,6);z=z.reshape(n,b,k,h,LATENT);a=a.reshape(n,b,k,h,21)
        r=m.action(a,y,z)
        evidence=t.cat([states[-1][1],c,rx[:,-1],info[:,-1].flatten(1)],1)
        parts=(evidence,a[:,-1],y[:,-1],z[:,-1],r[:,-1])
        if self.mode=='separate':parts=tuple(v.detach()for v in parts)
        packet=self.outcome(*parts)
        return (one,y,r,flags,rates,wt),packet
def build(mode):
    assert mode in MODES
    return System(mode,base.model('gru'if mode=='gru'else 'joint'))
def objectives(system,outputs,batch):
    # Four training-only tensors after the P1T targets. All seven offset targets are latent.
    core,(support,wave,dense,pred)=outputs
    loss,measurement=previous.objective(system.backbone,core,batch[5],*batch[6:9])
    valid,matched,grid,truth=batch[9:13]
    # "point" receives the single realized trajectory repeated at every phase. Target mask is flat.
    truth_w,truth_d=matched,grid
    if system.mode=='point':
        valid=t.ones_like(valid)
        row=t.arange(len(grid),device=grid.device)
        truth_w=matched[row,truth][:,None].expand_as(matched)
        truth_d=grid[row,truth][:,None].expand_as(grid)
    permission=F.binary_cross_entropy_with_logits(support,valid.float())
    drift=wave-truth_w
    delta=drift[:,:,1:]-drift[:,:,:1]
    # Preserve the origin of the original action contrast in mrad.
    path=(80.*drift[...,0].abs().mean()+1.6*drift[...,1:].abs().mean()+
       (6400.*delta[...,:3,:,0].square().mean((-1,-2))+.0001).sqrt().mean())
    err=drift[:,1:]-drift[:,:-1]
    phase=80.*err[...,0].abs().mean()+2.2*err[...,1:].abs().mean()
    unit=system.outcome.unit
    calibrated=F.smooth_l1_loss((dense-truth_d)/unit,t.zeros_like(dense),beta=.15)
    target_wave=relative(measures(truth_w))
    target_grid=relative(truth_d)
    uncond=worst(t.cat([target_wave,target_grid],1))[:,1:]
    target=uncond/unit
    breach=(uncond[...,1:] >1e-7).any(-1)
    good=~breach&(uncond[...,0]>.01)
    alias=((target_wave[:,:,1:,1:]>1e-7).any(-1).any(1)!=(target_grid[:,:,1:,1:]>1e-7).any(-1).any(1))
    events=t.stack((good,breach,alias),-1).float()
    diff=F.smooth_l1_loss(pred[:,1:,:5],target,beta=.16)
    bce=F.binary_cross_entropy_with_logits(pred[:,1:,5:],events)
    total=.82*loss+.20*path+.55*phase+.24*permission+.34*calibrated+.45*diff+1.25*bce
    return total,t.stack([total.detach(),measurement[1],measurement[2],measurement[3],permission.detach(),
                  path.detach(),phase.detach(),calibrated.detach(),diff.detach(),bce.detach()])
