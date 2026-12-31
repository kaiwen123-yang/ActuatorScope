"""Conditional fields of simultaneous control sensitivities.
A scenario shares one latent index across all 30 rows and both mechanism arms.
Siblings are used only by the training loss. No scene id, noise seed or truth enters forward()."""
import numpy as np
from kv_learn import nn,torch
MODES=("joint","marginal","single","nocross","nopeaks","recurrent")
def block(i,h,o):return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))
def energy(P,Y):
    """Empirical energy score, last axes = simulations, coordinates. Smooth near equal vectors."""
    def d(X,Z):
        q=(X*X).sum(-1,keepdim=True)+(Z*Z).sum(-1).unsqueeze(-2)-2.*(X@Z.transpose(-1,-2))
        return (q.clamp_min(0.)+1.e-5).sqrt()
    return (d(P,Y).mean()-.5*d(P,P).mean())
def impact(P,test):
    return P@test[:,None].transpose(-1,-2)
class NoiseField(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in MODES
        self.kind=kind;self.size=K=1 if kind=="single"else 8
        self.start=block(91,96,72);self.hist=nn.GRU(197,72,batch_first=True)
        self.future=nn.GRU(104,72,batch_first=True);self.read=nn.Linear(72,32)
        self.row=nn.Parameter(torch.randn(30,16)*.17)
        self.fuse=block(32+16+24+8+5,96,64)
        self.extra=nn.GRU(64,64,batch_first=True)
        self.beta=nn.Linear(64,K*6);self.local=nn.Linear(64,K)
        self.mix=block(64,64,K*5)
        self.gate=block(64,64,K)
    def forward(self,h,p,x,r,H,U,F):
        n,g=h.shape[:2];b=n*g;K=self.size
        flat=lambda a:a.flatten(0,1)
        seed=self.start(flat(p))[None].contiguous()
        mem=self.hist(flat(h),seed)[1]
        seq=self.read(self.future(flat(x),mem)[0][:,2:])
        A=flat(F).transpose(1,2)
        v=A.reshape(b,30,4,8,6).transpose(2,3).reshape(b,30,8,24)
        info=flat(H)if self.kind!="nopeaks"else flat(H)*0.
        z=self.fuse(torch.cat((seq[:,None].expand(-1,30,-1,-1),
            self.row[None,:,None].expand(b,30,8,-1),v,
            flat(r)[:,:,None].expand(-1,-1,8,-1),info),-1))
        if self.kind=="recurrent":z=self.extra(z.reshape(-1,8,64))[0].reshape(b,30,8,64)
        ctx=z.mean(-2)
        w=self.mix(ctx).reshape(b,30,K,5).softmax(-1)
        base=w[...,:4]@A
        # Each local vector represents either the energy contribution of its band
        # or the physical slope at the winning substep inside that band.
        if self.kind!="nopeaks":
            base=base+w[...,4:]*(self.local(z).transpose(-1,-2).softmax(-1)@flat(U))
        correction=self.beta(z).reshape(b,30,8,K,6).transpose(2,3).reshape(b,30,K,48)
        y=base+.20*correction
        mask=self.gate(ctx)
        y=y/(y.square().sum(-1,keepdim=True)+1.e-5).sqrt()
        y=y*mask.sigmoid()[...,None]
        return y.transpose(1,2).reshape(n,g,K,30,48)
    def loss(self,h,p,x,r,H,U,F,test,label):
        y=self(h,p,x,r,H,U,F)
        Y=label.flatten(0,1);P=y.flatten(0,1)
        prim=energy(P.transpose(1,2),Y.transpose(1,2))
        square=(P.mean(1)-Y.mean(1)).square().sum(-1).mean()
        loss=prim+.2*square
        v=test.flatten(0,1)
        pred=impact(P,v);truth=impact(Y,v)
        # Directional positive parts, keeping the samples that are exactly insensitive at zero.
        sk=lambda a:torch.tanh(14.*torch.relu(a))
        loss+=.28*(sk(pred).mean(1)-sk(truth).mean(1)).square().mean()
        if self.kind not in ("single","marginal"):
            loss+=.65*energy(P.flatten(-2),Y.flatten(-2))/np.sqrt(30.)
            # One extreme is obtained after looking at all motor channels in the same scenario.
            a=pred[:,:,6:].amax(-2);b=truth[:,:,6:].amax(-2)
            loss+=.36*energy(sk(a),sk(b))/np.sqrt(16.)
        if self.kind!="nocross":
            z=y[:,1]-y[:,0];d=label[:,1]-label[:,0]
            loss+=.18*energy(z.transpose(1,2),d.transpose(1,2))
        return loss
