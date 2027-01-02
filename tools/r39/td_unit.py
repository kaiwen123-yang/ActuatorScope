"""No simulator, assets, training inputs or GPU required for the mathematical checks."""
import numpy as np
import torch
from td_twin import Twin,VARIANTS,physical,target

def numerical():
    torch.manual_seed(86299)
    L=torch.randn(7,39,61,dtype=torch.float64);L[...,15:43].abs_()
    z=torch.randn(7,5,39,61,dtype=L.dtype)*.16
    past=torch.rand(7,13,dtype=L.dtype)
    pre=torch.rand(7,16,dtype=L.dtype)*31
    def independent(y):
        q=y[...,15:30].square()
        a=torch.cat((q[...,0:1].sum(2),q[:,:,:21,0:1].sum(2),
                     q[...,1:3].sum((2,3))[...,None],q[:,:,:21,1:3].sum((2,3))[...,None],
                     q[...,3:].sum(2)),-1)
        r=((pre[:,None]+a)/torch.tensor([64.,26.,64.,26.]+[64.]*12)).sqrt()
        p=torch.cat([past[:,None,None].expand(-1,len(y[0]),-1,-1),y[...,30:43]],2).amax(2)
        return torch.cat((r[...,:4],p[...,:1],y[:,:,33:,30:31].amax(2),r[...,4:],p[...,1:]),-1)
    old,d=physical(L,z,pre,past)
    assert torch.allclose(old,independent(L[:,None]),rtol=0.,atol=1.e-13)
    err=float((old+d-independent(L[:,None]+z)).abs().max())
    assert err<1.e-13
    b=torch.zeros_like(z)
    assert not torch.count_nonzero(physical(L,b,pre,past)[1])
    # A common action is impossible if two indistinguishable worlds require opposite signs.
    allowed=np.eye(2,dtype=bool)
    assert allowed.any(1).all()and not allowed.all(0).any()
    return err
def causal(net,d,wire,eps=1.e-5):
    with torch.no_grad():
        args=target(d)
        def forward(w):return net(*args,w)
        n=len(wire)
        u=wire[:,:4].clone();u[:,0]=0.
        u[:,2]=u[:,1];u[:,2,30:]+=1.e-4
        u[:,3]=u[:,1]
        q=forward(u)
        assert all(torch.isfinite(z).all()for z in q.values())
        lag=(d["kernel"][:,:,:,30:].abs().sum((0,2,3))>0).nonzero()[0].item()
        pred=q["effect"];gap=float(pred[:,0].abs().max())
        gap=max(gap,float(q["fee"][:,0].abs().max()),float(q["probability"][:,0].abs().max()),
                float((pred[:,1]-pred[:,3]).abs().max()),
                float((pred[:,1,:lag]-pred[:,2,:lag]).abs().max()),
                float((pred[:,1,:lag+1,49:]-pred[:,2,:lag+1,49:]).abs().max()))
        p=forward(u.flip(1))
        for k in ("effect","fee","probability"):
            gap=max(gap,float((q[k]-p[k].flip(1)).abs().max()))
        assert 5<=lag<39 and gap<eps,(lag,gap)
        return dict(gap=gap,first=25+lag)
def toy():
    torch.manual_seed(86103);torch.set_num_threads(1)
    def rand(*dims):return torch.randn(4,*dims)
    K=rand(39,61,48)
    for j in range(8):
        K[:,:5+4*j,:,j*6:(j+1)*6]=0
        K[:,5+4*j,49:,j*6:(j+1)*6]=0
    d=dict(hist=rand(25,178),base=rand(39,61),learn=rand(39,61),past=abs(rand(13)),
           prefix=abs(rand(16)),kernel=K,gradient=rand(30,48),physical=rand(30,48))
    s={k:np.ones(n,dtype=np.float32)for k,n in zip(("h0","h1","b0","b1","r","l","s","p","e"),
                  (178,178,61,61,61,61,13,30,61))}
    u=rand(5,48)*.0001
    return [causal(Twin(k,s).eval(),d,u)for k in VARIANTS]
if __name__=="__main__":
    assert __debug__
    print(numerical(),toy())
