"""Within-parent timing diagnostics: each cell uses the same calibrated plant and plans."""
import sys
import csv
import numpy as np
import torch as t
from scipy.stats import t as student

from base37 import D,SEEDS,get,write,save,sha,load,rms,pair,sign
import cross37 as cross
from cross37 import ROOT,GRID
import feedback37 as fb
import learn37 as tr
from table37 import csvfile

OLD={'anchor':[0],'pooled':[0],'joint':[5011,5012,5013],'equal':[5011,5012,5013],
     'gru':[5011,5012,5013]}
NEW={'port':SEEDS,'gru37':SEEDS,'direct37':SEEDS,'nomemory':SEEDS,
     'hard':SEEDS,'single':SEEDS,'nochart':SEEDS}
TARGET=('absolute','response','interaction','real_size','pred_size','arm2_effect','above_zero')


def model(k,s):
    if k in OLD:
        return fb.legacy(k,s)
    return tr.load_model(tr.key(k,s))


def measure(y,truth):
    def effect(x):
        return 1000.*(x[:,1:4,:,3].astype('d')-x[:,:1,:,3])
    def scalar(z):
        return rms(z,(1,2))
    pred=effect(y)
    actual=effect(truth)
    err=pred-actual
    contrast=scalar(err[1::2]-err[::2])
    size=scalar(actual[1::2]-actual[::2])
    a=1000*(y[:,:4,:,3].astype('d')-truth[:,:4,:,3])
    return np.stack([pair(scalar(a)),pair(scalar(err)),contrast,size,
                     scalar(pred[1::2]-pred[::2]),scalar(err[1::2]),
                     (contrast>size).astype(float)],1)


def file(method,k):
    return ROOT/'scores'/method/(k+'.npz')


@t.inference_mode()
def one(method,part,nparts):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    seeds=(OLD|NEW)[method]
    nets=[model(method,s) for s in seeds]
    locked={}
    for spec in GRID[part::nparts]:
        k=cross.name(spec)
        m=get(ROOT/(k+'.json'))
        f=ROOT/(k+'.bank.npz')
        assert m['bank']==sha(f)
        x=load(f)
        p=file(method,k)
        if p.with_suffix('.json').exists():
            record=get(p.with_suffix('.json'))
            assert record['source']==sha(__file__) and record['sha']==sha(p)
            locked[k]=record
            continue
        pred=[]
        for net in nets:
            chunks=[]
            for start in range(0,2*cross.N,128):
                b=fb.tensor_bank(x,start,start+128)
                s=fb.history(net,b)
                y=fb.open_wave(method,net,s,b['plans'])
                chunks.append(y.cpu().numpy())
            pred.append(np.concatenate(chunks))
        assert all(np.isfinite(v).all()for v in pred)
        from base37 import digest_arrays
        digest=digest_arrays(*pred)
        truth=ROOT/(k+'.target.npz')
        assert sha(truth)==m['target']
        gold=load(truth)['truth']
        z=np.stack([measure(v,gold)for v in pred])
        save(p,scores=z)
        record=dict(source=sha(__file__),sha=sha(p),bank=m['bank'],pred=digest,target=m['target'])
        write(p.with_suffix('.json'),record)
        locked[k]=record
        print(method,part,k,len(pred),flush=True)
    write(ROOT/f'scored_{method}_{part}.json',dict(seeds=seeds,rows=locked))


def table(stage):
    methods=OLD if stage=='old' else {**OLD,**NEW}
    rows=[]
    a={}
    for m,seeds in methods.items():
        for spec in GRID:
            k=cross.name(spec)
            p=file(m,k)
            assert sha(p)==get(p.with_suffix('.json'))['sha']
            x=load(p)['scores']
            assert x.shape==(len(seeds),cross.N,len(TARGET))
            z=x.mean(0)
            a[(m,spec)]=z
            meta=get(ROOT/(k+'.json'))
            row=dict(model=m,case=spec[0],gap_ms=20*spec[1],position=spec[2],
                     restart=spec[3],parents=len(z),same_sensors=meta['exact_same_packets'])
            row.update(dict(zip(TARGET,z.mean(0))))
            row['worst5_interaction']=np.sort(z[:,2])[-int(np.ceil(.05*len(z))):].mean()
            rows.append(row)
    effects=[]
    for m in methods:
        def difference(title,weights,col):
            diff=sum(factor*a[m,spec][:,col] for spec,factor in weights)
            d=diff.mean()
            half=student.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
            effects.append(dict(model=m,contrast=title,field=TARGET[col],n=len(diff),
                                difference=d,low=d-half,high=d+half))
        for pos in cross.POSITIONS:
            difference(f'1840_minus_480_at_{pos}',[(('preload',k,pos,5),v)for k,v in [(92,1),(24,-1)]],2)
        for gap in (24,92,99,150):
            difference(f'early_minus_late_at_{gap}',[(('preload',gap,k,5),v) for k,v in [(1,1),(76,-1)]],2)
        difference('delay_by_placement',[(('preload',gap,pos,5),v*w)
                    for gap,v in [(92,1),(24,-1)] for pos,w in [(1,1),(76,-1)]],2)
        for kind in cross.TYPES:
            for j in [1,2,5,8,16]:
                difference(f'{kind}_{j}_minus_0', [((kind,60,40,j),1),((kind,60,40,0),-1)],5)
    p=ROOT/('table_'+stage)
    p.mkdir(exist_ok=True)
    csvfile(p/'cells.csv',rows)
    csvfile(p/'paired.csv',effects)
    write(p/'summary.json',dict(parent_count=cross.N,conditions=len(GRID),
        cells=sha(p/'cells.csv'),within=sha(p/'paired.csv')))
    print(stage,len(rows),len(effects))


if __name__=='__main__':
    if sys.argv[1]=='table':
        table(sys.argv[2])
    else:
        one(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
