"""Additional development evaluation. The original P1/P2 families stay frozen."""
from pathlib import Path
from functools import lru_cache
import sys

import numpy as np
import torch as t

from base37 import D,TOP,SEEDS,sha,sign,load,get,write
from draw37 import P1,P2
from table37 import csvfile
import feedback37 as fb
import fitcredit37 as tune
import score37
from comparison37 import contrast,summarize

FAMILIES=('open','closed','actiononly','nocredit')


def forecast(m,seed,family):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    net=tune.load(m,seed,family)
    path=tune.OUT/(tune.c.key(m,seed,family)+'.pt')
    assert get(path.with_suffix('.json'))['recipe']==tune.recipe(m,seed,family)
    source=sign(__file__,fb.__file__,fb.laws.__file__,tune.__file__)
    source['weight']=sha(path)
    label=m+family
    locked={k:fb.predict(label,net,seed,k,source,batch=512) for k in [*P2,*P1]}
    tag=label+'_'+str(seed)
    write(D/'meta'/f'locked_{tag}.json',dict(files=locked,source=source))
    score37.run(tag)


@lru_cache(None)
def read(name,tag):
    records=[]
    for seed in SEEDS:
        p=D/'results'/f'{name}_{seed}'
        file=p/(tag+'.npz')
        assert sha(file)==get(p/'scored.json')['files'][tag]
        records.append(load(file))
    return {k:np.stack([r[k]for r in records])for k in records[0]}


def compare():
    tables=[]
    pairs=[]
    for tag in P1+P2:
        tasks=('effect','original','interaction','q','shaft','i') if tag in P1 else (
               'q50','track_mrad','q10','command50','controller_regret','selected_breach',
               'i_peak_A','i_rms_A','shaft_peak_Nm','shaft_rms_Nm')
        for base in ('port','gru37'):
            for family in ('',*FAMILIES):
                z=read(base+family,tag)
                for k in tasks:
                    x=z[k]
                    d=x.mean(0)
                    tables.append(dict(model=base,mode=family or 'b1',task=tag,metric=k,
                                       parents=len(d),mean=d.mean(),seed1=x[0].mean(),
                                       seed2=x[1].mean(),seed3=x[2].mean(),
                                       upper5=np.sort(d)[-int(np.ceil(.05*len(d))):].mean()))
        for m in ['port','gru37']:
            for other in (m,m+'open',m+'actiononly',m+'nocredit',*(['gru37closed'] if m=='port' else [])):
                for k in tasks:
                    a=read(m+'closed',tag)[k]
                    b=read(other,tag)[k]
                    d=b-a
                    primary=tag in P2 and k in ('q50','track_mrad')
                    pairs.append(dict(model=m+'closed',other=other,task=tag,metric=k,primary=int(primary),
                                      consistent=int((d.mean(1)>0).all()),**contrast(d.mean(0),72 if primary else 1)))
    assert sum(a['primary']for a in pairs)==72
    summarize(D/'results'/'credit',dict(supervision=tables,credit=pairs))


if __name__=='__main__':
    if sys.argv[1]=='compare':
        compare()
    else:
        forecast(sys.argv[1],int(sys.argv[2]),sys.argv[3])
