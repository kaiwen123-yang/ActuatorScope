"""Deterministic CPU/CUDA probes, including on-data gradients and causality."""
import argparse
import time
import numpy as np
import torch
from p11_family import load
from p11_physics import tape
from fork.data import stream, tensors
from fork.model import ForkFormer, Graph, VARIANTS, loss


def main(device):
    torch.manual_seed(5101)
    torch.set_num_threads(1)
    d = tensors("pilot",device,True)
    x = [a[:5] for a in d[:-1]]
    y = d[-1][:5]
    for name in VARIANTS:
        m = ForkFormer(name).to(device)
        pred = m(*x)
        val = loss(m,pred,y)
        val.backward()
        total = torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        assert total>0 and torch.isfinite(total) and torch.isfinite(val)
        print(name,"loss",round(val.item(),5),"grad",round(total.item(),4))
    with torch.no_grad():
        m = ForkFormer().to(device).eval()
        out = m(*x)
        def check(a,b):
            torch.testing.assert_close(a,b,atol=2.e-4,rtol=2.e-6)
        # Hold the anchor fixed. Duplicate, permute and append unrelated plans.
        ids = [0,6,2,2,0,5,3,4,1]
        rev = m(*x[:6],*(a[:,:,ids] for a in x[6:]))
        check(out[0][:,ids],rev[0])
        check(out[-1],rev[-1])
        check(rev[0][:,4],rev[0][:,0])
        v = out[0]
        D = v[:,:,None]-v[:,None,:]
        check(D,-D.transpose(1,2))
        check(D[:,:,:,None]+D[:,None],D[:,:,None].expand(-1,-1,7,-1,-1))
        rx,f80,state,prior,r,A,B,ev,base = x
        mask = rx[...,4].bool()
        bad = rx.clone()
        for k in (1,2,5):
            bad[...,k].masked_fill_(mask,float("nan"))
        check(v,m(bad,f80,state,prior,r.masked_fill(mask[:,None,:,None],float("nan")),
                  A.masked_fill(mask[:,None,:,None,None],float("nan")),B,ev,base)[0])
        long = torch.cat([rx[:,-10:],rx],dim=1)
        for i,cache in enumerate(stream(long)):
            check(m.encode(cache,f80)[0],m.encode(long[:,i:i+120],f80)[0])
        check(cache,rx)
        # Recompute the physical input for four hypothesized delays with the same
        # real measured prefix. A change at k cannot touch samples before k+d.
        data = load("pilot")
        plan = data["plan"][:5].copy()
        gain = data["gain"][:5]*0
        for delay in (1,2,3,4):
            args = x.copy()
            from p11_family import P0
            p = np.tile(P0,(5,1))
            p[:,7] = delay
            def infer(cmd):
                a = tape(data["rx"][:5],p,cmd,gain)
                for i,k in enumerate(("state","score","innovation","A","B","events","base"),2):
                    val = a[k]*(1000 if k=="base" else 1)
                    args[i] = torch.tensor(np.repeat(val[:,None],4,1),device=device,dtype=torch.float32)
                return m(*args)
            left = infer(plan)
            alt = plan.copy()
            alt[:,2,83:] += .1
            right = infer(alt)
            check(left[0][:,:,:83+delay],right[0][:,:,:83+delay])
            check(left[-1],right[-1])
            assert (left[0][:,2]-right[0][:,2]).abs().max()>.01
        # Finite differencing the last affine readout includes the shared anchor.
    m.zero_grad(set_to_none=True)
    q = m.double()
    # Finite differences must not move the detached target of the radius loss.
    # Check the differentiable trajectory+effect objective on its own.
    q.radii = False
    xx = [a.double() for a in x]
    def fn():
        return loss(q,q(*xx),y.double())
    val = fn()
    val.backward()
    w = m.expert.weight
    g = w.grad[0,0].item()
    with torch.no_grad():
        eps = 1e-5
        w[0,0] += eps
        plus = fn().item()
        w[0,0] -= 2*eps
        num = (plus-fn().item())/(2*eps)
        np.testing.assert_allclose(g,num,rtol=.001,atol=1e-5)
    for mode in ("chain","dense","shuffle","independent"):
        states = torch.randn((5,6,48),device=device,requires_grad=True)
        model = Graph(48,mode).to(device)
        model(states,torch.zeros(5,6,6,device=device)).sum().backward()
        assert torch.isfinite(states.grad).all()
    print("PASS",len(VARIANTS),"variants, 4 delays, 4 graphs, rolling windows, dL/dW",g,num)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    main(cli.parse_args().device)
