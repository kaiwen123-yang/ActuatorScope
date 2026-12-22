"""Training entry tests for the closed, single-axis synthetic family."""
from common import *
import abc_plant as p,abc_info as obs,abc_net as n,abc_probe as pr
import torch as t
def test():
    verify();p.build()
    params,cmd,task=p.design(370100,0,2)
    # Change only commands after the cut.
    changed=cmd.copy();changed[:,24:]*=-1
    np.testing.assert_array_equal(pr.query(params,cmd),pr.query(params,changed))
    for a,b in zip(p.simulate(params,cmd,4)[:2],p.simulate(params,changed,4)[:2]):
        np.testing.assert_array_equal(a,b)
    z=obs.read('pilot',0)
    true,y,post,sigma=obs.observe(z,370100,0,'clean')
    z['refy'][:]=np.nan;z['refpost'][:]=np.nan
    np.testing.assert_array_equal(obs.observe(z,370100,0,'clean')[1],y)
    n.init("cpu",3601)
    data=n.prepared('pilot','cpu')
    gen=t.Generator().manual_seed(0)
    for i in range(4):
        args,base,label,ids=n.batch(data,gen,'cpu',8)
        net=n.Filter('joint')
        logits=net(*args);loss=n.objective(net,args,base,label,ids)
        loss.backward()
        assert t.isfinite(loss) and net.head[-1].weight.grad.abs().sum()>0
        assert logits.shape==(16,32)
        base.fill_(float('nan'));label.fill_(float('nan'))
        t.testing.assert_close(net(*args),logits,rtol=0,atol=0)
        assert ((ids[::2]^ids[1::2])>0).all()
    print('ABC: virtual and observation causality, paired gradients, teacher isolation OK')
if __name__=='__main__':test()
