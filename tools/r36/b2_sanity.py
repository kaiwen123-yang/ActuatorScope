"""Causal checks. simulate delayed access to the branch with no actual future reports."""
from common import *
import b2_online as o,b2_model as bm,b2_sample as sm,b2_cuda as gpu,b2_plant as b
import torch as t
@t.inference_mode()
def main():
    verify();bm.setup(4101)
    ctx,y=o.load_chunk("pilot",0)
    net=bm.frozen("joint",4101)
    law=net(*ctx["features"]);seed=4101
    init=o.transition(ctx,law,64,11213+seed)
    base,obs=o.branch(ctx,init)
    real,stats=o.policy(ctx,law,init,y,3390+seed,False)
    changed=y.flip(1).contiguous()
    # Give alternative feedback values; only second decisions can react.
    other,_=o.policy(ctx,law,init,changed,3390+seed,False)
    for k in ('open','late','active'):
        t.testing.assert_close(real[k]//5,other[k]//5,rtol=0,atol=0)
    y0=t.full_like(y,float("nan"))
    for k in ('active','late'):
        ids=real[k]//5
        rows=t.arange(len(ids),device=ids.device)
        y0[rows,ids]=y[rows,ids]
    no_other,_=o.policy(ctx,law,init,y0,3390+seed,False)
    for k in real:t.testing.assert_close(real[k],no_other[k],atol=0,rtol=0)
    state=init["x"];z=init["z"];d,c=ctx["d"],ctx["c"]
    for act in range(5):
        menu=o.screen.control_grid(ctx["step"])
        cmd=c.clone();cmd[:,36:40]+=menu[:,5*act,:4]
        x,h=gpu.advance(d,z,cmd,360,400,state,c)
        t.testing.assert_close(h,obs[:,:,act],atol=0,rtol=0)
        x1,h1=gpu.advance(d,z,cmd,0,400,None,c)
        t.testing.assert_close(x,x1,atol=0,rtol=0)
        ll=sm.evidence(h1,t.cat([ctx["y"],y[:,act]],1),ctx["sd"])
        inc=sm.evidence(h,y[:,act],ctx["sd"])
        t.testing.assert_close(ll,init["ll"]+inc,rtol=1e-5,atol=.005)
    print("Verified 192 histories, all five actual first branches, observation partition, no other reports.")
if __name__=="__main__":main()
