"""Pilot and integration checks without consulting any new reference trajectory."""
import torch as t
import numpy as np

import fresh_predict37 as p
import task37 as task
from base37 import sign,write,sha
from fresh37 import ROOT,draw,bank,LAWS,law


@t.inference_mode()
def test():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    b=task.public('pilot')
    b['open']=draw.library(3700092,len(b['cmd'])//2)
    b['plans']=bank.branch(b,b['open'])
    ix=slice(0,16)
    base=p.network('full',6101)
    zero=p.model.Moment(p.ctrl.loadnet('port',6101),'moment').cuda().eval()
    zero.step[-1].weight.zero_()
    zero.step[-1].bias.zero_()
    records={}
    for orig,initial,alias,alternative in [
            ('port',zero.port,'moment',zero),('full',base,'composed',(base[0],zero))]:
        for test in (False,True):
            a=p.predictions(orig,initial,b,ix,test)
            c=p.predictions(alias,alternative,b,ix,test)
            for k in a:
                t.testing.assert_close(a[k],c[k],atol=4e-6,rtol=2e-5)
                records[alias+'_'+k]=float((a[k]-c[k]).abs().max())
        # Activating or moving a command in the future cannot change earlier reports.
        alt={**b,'ref':-b['ref'].copy()}
        alt['ref'][:,:14]=b['ref'][:,:14]
        later=p.predictions(alias,alternative,alt,ix,True)
        t.testing.assert_close(c['sequence'][:,:,:,:14],later['sequence'][:,:,:,:14],atol=0.,rtol=0.)
        assert (c['sequence'][:,:,:,14:,0]-later['sequence'][:,:,:,14:,0]).abs().max()>.01
        ref=bank.tensor(b['ref'][ix,:20])
        x=p.observer(orig,initial,b,ix)
        y=p.observer(alias,alternative,b,ix)
        for method in ('shape','pulse','retain_dense'):
            def decide(obs):
                if method=='retain_dense':
                    return p.joint.plan(obs,ref,method,t.zeros_like(ref))[0]
                return p.ctrl.plan(obs,ref[:,:10],method)
            t.testing.assert_close(decide(x),decide(y),rtol=2.e-5,atol=1.e-5)
            records[alias+'_'+method]=True
    records.update(source=sign(__file__,p.__file__,p.model.__file__),histories=16,unchanged=14)
    write(ROOT/'pilot.json',records)
    print(records,flush=True)


if __name__=='__main__':
    test()
