"""Independent B1 replay for every query phase and causal intervention on later targets."""
import sys
import torch as t
import numpy as np

from base37 import SEEDS,sha,write,sign,SCALE
import feedback37 as fb
import query_eval37 as ev
import query_data37 as data
import query_fit37 as fit
from query_state37 import Q,TRAIN


@t.inference_mode()
def verify(seed):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    model=ev.build('normal',seed)
    report=[]
    for tag in TRAIN[:8]:
        v=data.primary(tag)
        cal=data.fit37.calibration(v['u'],v['r'])
        n=64
        u,r,ref=v['u'][:n],v['r'][:n],v['ref'][:n]
        rebuilt=data.bank37.observe({k:x[:n]for k,x in cal.items()},u,r)
        rebuilt['plans']=data.bank37.branch(rebuilt,v['open'][:n])
        x=fb.tensor_bank(rebuilt)
        original=fb.infer('port',model.port,x,data.bank37.tensor(ref),ev.HELD)
        b=fit.move({k:y[:n]for k,y in fit.train_fields(seed,tag).items()})
        alt=ev.predict(model,b)
        act=original['sequence']
        y=(original['mass'][:,None,:,None,None]*act).sum(2)
        item=dict(age=u.shape[1]-152,parents=n//2,
                  open_mrad=(original['wave'][...,3]-alt['open'][...,3]).abs().max().item()*1e3,
                  commands_mrad=(y[...,0]-alt['command']).abs().max().item()*1e3,
                  closed_mrad=(y[...,4]-alt['feedback'][...,3]).abs().max().item()*1e3,
                  mass=(original['mass']-alt['mass'].sum(1)).abs().max().item())
        print(tag,item,flush=True)
        assert item['mass']<1.e-4 and item['open_mrad']<.002
        t.testing.assert_close(alt['command'][:,:,0],y[:,:,0,0],rtol=0.,atol=2.e-7)
        # No test labels needed. All commands and packets up to index 11 are identical.
        altered=dict(b)
        altered['ref']=b['ref'].clone()
        altered['ref'][:,12:]=b['ref'][:,12:]+.065
        other=ev.predict(model,altered)
        for key in ('feedback','command'):
            t.testing.assert_close(alt[key][:,:,:12],other[key][:,:,:12],rtol=0.,atol=0.)
        for key in ('mass','first','price','action','open'):
            t.testing.assert_close(alt[key],other[key],rtol=0.,atol=0.)
        assert (alt['command'][:,:,12:]-other['command'][:,:,12:]).abs().max()>.01
        report.append(item)
    write(Q/f'check_{seed}.json',dict(source=sign(__file__,ev.__file__,fb.__file__),
             seed=seed,results=report,preserved_steps=12,parents=256))


if __name__=='__main__':
    verify(int(sys.argv[1]))
