"""Cache the common B1 posterior and two simulator-only interval targets for the B6 experiment."""
import sys
import numpy as np
import torch as t
from base37 import D,SEEDS,sha,get,load,save,write,sign
from interval_moments37 import ROOT,physical,objects,target
import interval_moments37 as im
import learn37 as tr
import feedback37 as fb
import bank37 as bank

GROUPS=('pilot','valid',*tr.TRAIN)
STATE=('g','s','h','e','odds','j','c')


def files(tag,seed):
    assert tag in GROUPS
    if seed==0:
        return ROOT/'labels'/f'{tag}.npz'
    return ROOT/f'state_{seed}'/f'{tag}.npz'


def check(tag,seed):
    f=files(tag,seed)
    r=get(f.with_suffix('.json'))
    assert sha(f)==r['sha'] and r['bank']==get(bank.path(tag).with_suffix('.json'))['sha']
    if seed:
        assert r['posterior']==get(tr.LOGS/(tr.key('port',seed)+'.json'))['sha']
    else:
        assert r['teacher']==get(D/'meta'/f'{tag}.raw.json')['teacher']
    return r


@t.inference_mode()
def run(seed,tags):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if seed:
        model=tr.load_model(tr.key('port',seed))
        weight=sha(tr.LOGS/(tr.key('port',seed)+'.pt'))
    for tag in tags:
        f=files(tag,seed)
        if f.with_suffix('.json').exists():
            check(tag,seed)
            continue
        digest=sha(bank.path(tag))
        assert digest==get(bank.path(tag).with_suffix('.json'))['sha']
        if seed:
            b=load(bank.path(tag),*tr.FIELDS[:5])
            parts=[]
            for start in range(0,len(b['rx']),512):
                x=fb.tensor_bank(b,start,start+512)
                state=fb.history(model,x)
                parts.append([v.cpu().numpy()for v in state])
            arrays={k:np.concatenate([v[j]for v in parts])for j,k in enumerate(STATE)}
            assert arrays['e'].shape==(len(b['rx']),8,8)
            src=dict(posterior=weight,source=sign(__file__,tr.model.__file__,fb.__file__))
        else:
            visible,hidden,b=objects(tag)
            out=target(visible,hidden)
            reference=physical(b,visible['plans'])
            observed=b['plans'][...,1:].reshape(*visible['plans'].shape,8,6)*im.SCALE
            np.testing.assert_allclose(reference[...,:3],observed[...,3:6],atol=1.4e-5,rtol=1.e-5)
            arrays=dict(extra=out[...,8:10].astype('f'),physical=reference[...,3:5].copy())
            src=dict(teacher=get(D/'meta'/f'{tag}.raw.json')['teacher'],source=sign(__file__,im.__file__,im.sim.__file__))
        assert all(np.isfinite(x).all()for x in arrays.values())
        save(f,**arrays)
        write(f.with_suffix('.json'),dict(**src,bank=digest,sha=sha(f)))
        print(seed,tag,'rows',len(next(iter(arrays.values()))),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2:])
