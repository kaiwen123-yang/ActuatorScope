"""Independent numerical reconciliation of 108 prespecified B1 comparisons and chronology.

No state or weight is changed. Only aggregate receipts are written below the R37 run.
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t

from base37 import D,TOP,SRC,get,sha,write,load,SEEDS

E=TOP/'experiments/r37'
AUDIT=D/'audit'


def earlier_source(name):
    # Reconstruct the bytes of three older entry scripts without writing or
    # importing any old program. Each candidate must exactly match a receipt.
    src=(SRC/name).read_text()
    if name=='feedback37.py':
        assert src.count('if model.mode!="gru":')==1
        src=src.replace('if model.mode!="gru":',"if hasattr(model,'observe'):")
    elif name=='transfer37.py':
        src=src.replace('SIGMA,rms,sha','SIGMA,sha').replace('1000*rms(error','1000*costs.rms(error')
    elif name=='cadence_eval37.py':
        src=src.replace("get(ROOT/'values'/f'{m}_{kind}.json')['files'][str(j)]",
                        "get(f.with_suffix('.json'))['files'][str(j)]")
    else:
        raise ValueError(name)
    return hashlib.sha256(src.encode()).hexdigest()


def catalog(count):
    all_jobs={};owners={};tracks={}
    for i in range(count):
        w='wave'+str(i)
        f=E/(w+'.json')
        jobs=get(f)
        for k,v in jobs.items():
            assert k not in all_jobs
            all_jobs[k]=(w,v)
            for file in v['out']:
                assert file not in owners and '..'not in Path(file).parts and not Path(file).is_absolute()
                owners[file]=k
        tracks[w]=dict(plan=sha(f),jobs=len(jobs),edges=sum(len(j.get('after',[]))for j in jobs.values()))
    waiting=dict(all_jobs);seen=set()
    while waiting:
        now=[k for k,(_,j) in waiting.items() if set(j.get('after',[]))<=seen]
        if not now:
            raise ValueError('absent dependency or cycle '+str(list(waiting)[:4]))
        for k in now:
            seen.add(k)
            del waiting[k]
    return all_jobs,tracks,len(owners)


def status(final):
    jobs,tracks,noutputs=catalog(72)
    source={};old={};prior={};times={};totals=Counter()
    records={k:get(D/'state'/f'{k}.json')for k in jobs if (D/'state'/f'{k}.json').exists()}
    objects=0;size=0;checks=0
    for k,(wave,j)in jobs.items():
        a=records.get(k,dict(status='waiting'))
        state=a['status']
        totals[state]+=1
        if final:assert state=='ok',(k,state)
        track=tracks[wave]
        track[state]=track.get(state,0)+1
        if state!='ok':
            continue
        assert a['job']==j and a['wave']==wave and a['rc']==0
        assert (D/'logs'/a['log']).is_file()and set(a['outputs'])==set(j['out'])
        for dependent in j.get('after',[]):
            # Non-final reads of a moving graph may straddle a transition.
            r=records.get(dependent,{})
            if r.get('status')!='ok'and not final:
                r=get(D/'state'/f'{dependent}.json')
            assert r['status']=='ok' and r['end']<=a['start'],(k,dependent)
            checks+=1
        for item,digest in a['outputs'].items():
            target=D/item
            assert sha(target)==digest,(k,item)
            size+=target.stat().st_size
            objects+=1
        name=j['args'][0]
        if name not in source:
            source[name]=sha(SRC/name)
        if source[name]!=a['source']:
            prev=earlier_source(name)
            assert prev==a['source']
            assert ((name=='feedback37.py'and wave=='wave4') or
                   (name=='transfer37.py'and wave in ('wave26','wave27','wave28'))or
                   (name=='cadence_eval37.py'and wave=='wave35' and j['args'][1]!='table'))
            old.setdefault(name,dict(previous=prev,current=source[name],nodes=[]))['nodes'].append(k)
        duration=a['end']-a['start']
        assert duration>=0
        times[k]=duration
        if final:
            track['job_seconds']=round(track.get('job_seconds',0.)+duration,4)
    for path in sorted((D/'state').glob('*.prior*.json')):
        a=get(path)
        key=path.name.split('.prior')[0]
        assert key in jobs and a['status']in ('error','blocked')
        if final:assert records[key]['status']=='ok'
        prior[path.stem]=dict(status=a['status'],current=records[key]['status'],
                              retained=bool(a.get('log') and (D/'logs'/a['log']).exists()))
    meta=dict(waves=tracks,planned=len(jobs),states=totals,outputs=noutputs,outputs_verified=objects,
              bytes_verified=size,edges_verified=checks,older_source=old,prior=prior,
              total_edges=sum(z['edges']for z in tracks.values()),entrypoints=source)
    if final:
        assert noutputs==objects and checks==meta['total_edges']
    print('verified',totals,objects,size,checks,flush=True)
    write(AUDIT/('final.json'if final else 'snapshot.json'),meta)


def rms(x):
    a=x.reshape(len(x),x.shape[1],-1)
    return np.linalg.norm(a,axis=2)/np.sqrt(a.shape[-1])


def per_parent(a):
    return a.reshape(-1,2).mean(1)


def new_measure(name,seed,tag,phase,truth):
    p=D/'forecasts'/f'{name}_{seed}'/f'{tag}.npz'
    locked=D/'meta'/f'locked_{name}_{seed}.json'
    assert get(locked)['files'][tag]==sha(p)
    if phase=='P1':
        y=load(p,'wave')['wave'][...,3].astype('d')
        error=(y-truth)*1000.
        effect=error[:,1:]-error[:,0:1]
        row=lambda x:np.linalg.norm(x.reshape(len(x),-1),axis=1)/np.sqrt(x.shape[1]*x.shape[2])
        return dict(q=per_parent(row(error)),effect=per_parent(row(effect)),
                    interaction=row(effect[1::2]-effect[0::2]))
    z=load(p,'mass','sequence')
    raw=z['sequence'][...,4].astype('d')
    w=z['mass'].astype('d')
    mean=np.einsum('baki,bk->bai',raw,w)
    target=truth['sequence'][...,4].astype('d')
    ref=truth['ref'].astype('d')[:,None]
    expected=np.einsum('bak,bk->ba',np.linalg.norm(raw-ref[:,:,None],axis=3)/np.sqrt(raw.shape[3]),w)
    f=1000.*(rms(mean-target)).mean(1)
    b=1000.*np.abs(expected-rms(target-ref)).mean(1)
    return dict(q50=per_parent(f),track_mrad=per_parent(b))


def recalculate():
    folder=D/'results/report_primary'
    p=folder/'paired.csv'
    assert sha(p)==get(folder/'summary.json')['tables']['paired.csv']
    original=list(csv.DictReader(p.open()))
    assert len(original)==108
    err=[];positive=Counter();counts=Counter();n=0
    signs=[];max_parent_error=0.
    for tag in sorted(set(x['group']for x in original)):
        rows=[x for x in original if x['group']==tag]
        phase=rows[0]['stage']
        if phase=='P1':
            f=D/'p1'/f'{tag}.teacher.npz'
            assert sha(f)==get(D/'meta'/f'{tag}.raw.json')['teacher']
            truth=load(f,'truth')['truth'][...,3].astype('d')
        else:
            f=D/'p2'/f'{tag}.npz'
            assert sha(f)==get(f.with_suffix('.json'))['sha']
            truth=load(f,'sequence','ref')
        all_values={};saved={}
        for name in ['port',*sorted(set(x['other']for x in rows))]:
            series=[new_measure(name,s,tag,phase,truth)for s in
                         ([0]if name in ('pooled','cloud','anchor')else SEEDS)]
            all_values[name]={k:np.stack([x[k]for x in series])for k in series[0]}
            # A different summation order can change the sign of a roundoff-size
            # difference. Check saved strict signs exactly, then compare every
            # independently recomputed numerical value without changing a decision.
            original_arrays=[]
            for seed in ([0]if name in ('pooled','cloud','anchor')else SEEDS):
                file=D/'results'/f'{name}_{seed}'/f'{tag}.npz'
                assert get(file.parent/'scored.json')['files'][tag]==sha(file)
                original_arrays.append(load(file,*series[0]))
            saved[name]={k:np.stack([x[k]for x in original_arrays])for k in series[0]}
            for k,arr in all_values[name].items():
                gap=np.abs(arr-saved[name][k])
                assert gap.max()<1.e-9
                max_parent_error=max(max_parent_error,float(gap.max()))
            n+=len(series)
        for row in rows:
            x=all_values['port'][row['metric']]
            b=all_values[row['other']][row['metric']]
            d=b-x
            values=d.mean(0)
            count=len(values)
            family=68 if phase=='P1'else 40
            margin=t.ppf(1.-.025/family,count-1)*np.sqrt(np.sum((values-values.mean())**2)/(count*(count-1)))
            low=values.mean()-margin
            assert count==int(row['n'])and family==int(row['family'])
            assert (low>0)==bool(int(row['positive']))
            assert int((d.mean(1)>0).all())==int(row['seeds_all'])
            prev=(saved[row['other']][row['metric']]-saved['port'][row['metric']]).mean(0)
            assert int((prev>0).sum())==int(row['parents_improved'])
            disagree=(values>0)!=(prev>0)
            if disagree.any():
                size=float(np.maximum(abs(values[disagree]),abs(prev[disagree])).max())
                assert size<1.e-12 and row['metric']=='track_mrad'
                signs.append(dict(group=tag,other=row['other'],metric=row['metric'],
                    original=int((prev>0).sum()),alternate=int((values>0).sum()),
                    different=int(disagree.sum()),largest_mrad=size))
            positive[phase]+=int(low>0)
            counts[phase]+=1
            err.extend([abs(float(row[k])-v)for k,v in dict(average=x.mean(),reference=b.mean(),
                  gain=values.mean(),lower=low,worst_change=values.min()).items()])
    assert max(err)<1.e-9
    write(AUDIT/'primary.json',dict(positive=positive,comparisons=counts,archive_reads=n,
           numbers=len(err),max_abs_mrad=max(err),max_parent_error=max_parent_error,
           signs=signs,summary=sha(p),source=sha(__file__)))
    print('verified',counts,positive,n,max(err),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='primary':
        recalculate()
    elif sys.argv[1]in ('snapshot','final'):
        status(sys.argv[1]=='final')
    else:
        raise ValueError(sys.argv[1])
