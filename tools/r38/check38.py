"""Structural falsification checks, using only pilot observations."""
import sys
import numpy as np
import torch as t

from core38 import D, checked, write, SRC, signed
import model38 as m
import train38
from base37 import SCALE
import feedback37 as fb
import bank37 as bank
import laws37


def algebra():
    t.manual_seed(380001)
    v = t.randn(16384,3,4,dtype=t.double).tanh()
    v[:1024] = 0
    v[1024:2048] = v[1024:2048,:1].expand(-1,3,-1).clone()
    r = t.randn(len(v),3,dtype=t.double)
    prior = t.linalg.solve(t.eye(3,dtype=t.double)+v@v.transpose(1,2),r[:,:,None])
    direct = (v.transpose(1,2)@prior).squeeze(-1)
    est = m.project(v,r)
    assert (est.norm(dim=1)<=.5*r.norm(dim=1)+1.e-12).all()
    t.testing.assert_close(est,direct,atol=1.e-12,rtol=1.e-12)
    fp = (m.project(v.float(),r.float()).double()-direct).abs().max()
    assert fp<1.e-5
    assert t.autograd.gradcheck(m.project,(v[2050:2053].requires_grad_(),r[2050:2053].requires_grad_()))
    alpha = .65*t.randn(len(v),4).tanh()
    z = 2*t.rand_like(alpha)-1.
    zp = z+alpha-alpha.abs()*z
    assert zp.abs().max()<=1.
    assert not m.project(v,r*0.).any()
    return dict(n=len(v),fp64=float((est-direct).abs().max()),fp32=float(fp),
                spectral_ratio=float((est.norm(dim=1)/r.norm(dim=1)).max()),zero=1024,rank_one=1024)


@t.inference_mode()
def test(method):
    net = m.build(method,6101).eval()
    b = checked("pilot_shift","physics")
    c,x,rx,ev,z,p = [bank.tensor(b[k][:8])for k in train38.old.FIELDS]
    first = m.outputs(net,c,x,rx,ev,z,p)
    (prior,y,worlds,w),ext = first
    assert t.isfinite(y).all() and ext.abs().max()<.191
    t.testing.assert_close(y[::2],y[1::2],atol=3e-5,rtol=1e-5)
    t.testing.assert_close(w.sum(-1),t.ones_like(w[:,0]),atol=1.e-6,rtol=1.e-6)
    t.testing.assert_close(y[:,1,:2],y[:,3,:2],atol=3.e-5,rtol=1.e-5)
    u = rx.clone()
    u[:,30:] *= -2.
    alt = m.outputs(net,c,x,u,ev,z,p)[0][0]
    t.testing.assert_close(alt[:,:31],prior[:,:31],rtol=1.e-5,atol=3.e-5)
    plans = p.clone()
    plans[:,:,6:] *= -.4
    rhs = m.outputs(net,c,x,rx,ev,z,plans)
    t.testing.assert_close(y[:,:,:6],rhs[0][1][:,:,:6],rtol=1.e-5,atol=3.e-5)
    t.testing.assert_close(rhs[1],ext)
    state = net.read(c,x,rx,ev,z)
    copy = tuple(k.clone()for k in state)
    perm = [5,3,1,0,7,2,6,4]
    yp = net.roll_open(state,p[:,perm])
    t.testing.assert_close(y[:,perm],yp,atol=8.e-5,rtol=1.e-5)
    xx,mm,delay = [bank.tensor(b[k][:8])for k in ("xs","ms","delay")]
    signal = []
    s = state
    for tick in range(10):
        u = p[:,0,tick,0:1]*.08
        if net.separate:
            u = u.expand(-1,8)
        s,xx,delay,row = fb.one_step(method,net,s,xx,mm,delay,u,p.new_tensor(SCALE))
        signal.append((row*w[:,:,None]).sum(1))
    err = (t.stack(signal,1)-y[:,0]*p.new_tensor(SCALE)).abs().max().item()
    assert err<.0003, (method,err)
    for before,after in zip(copy,state):
        assert t.equal(before,after)
    if isinstance(net,m.Revision):
        assert t.equal(s[-1][...,[0,1,3]],state[-1][...,[0,1,3]])
        assert (s[-1][...,2].abs()<=state[-1][...,2].abs()+1e-7).all()
        assert state[-1].abs().max()<=1.
        base = train38.old.load_model(train38.old.key("port",6101))
        warm = net.initial(c)
        a,obs = net.advance_worlds(warm,*m.base.standardize(p[:,0,0]))
        a0,o0 = base.advance_worlds(warm[:7],*m.base.standardize(p[:,0,0]))
        t.testing.assert_close(obs,o0)
        for k,l in zip(a[:7],a0):
            t.testing.assert_close(k,l)
    print(method,err,flush=True)
    return dict(max_stream_error=err,parameters=m.base.count(net))


if __name__=="__main__":
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    v = algebra()
    methods = {j:test(j) for j in m.METHODS}
    write(D/"results/structural.json",dict(algebra=v,methods=methods,source=signed(__file__,m.__file__)))
