"""Final receipt reconciliation for the experimental graph, plus a separate CPU interface report."""
import ast
import sys
from collections import Counter
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
from base37 import D,TOP,SEEDS,SRC,get,sha,write,load
from comparison37 import summarize
from reconcile37 import catalog

AUDIT=D/'audit'


def selected(name,seed):
    if seed==6101:
        return 'cpu_revision_'+name
    if name=='full':
        return 'cpu_full_quadrature_'+str(seed)
    return f'cpu_live_test_composed_{seed}'


def native():
    summary=[];snapshots=[];sources={}
    for name in ('full','composed'):
        for seed in SEEDS:
            k=selected(name,seed)
            receipt=get(D/'state'/(k+'.json'))
            assert receipt['status']=='ok'
            for f,digest in receipt['outputs'].items():
                assert sha(D/f)==digest
                if f.endswith('_rows.json'):
                    rows=get(D/f)
                else:
                    stats=get(D/f)
            file=D/'online'/f'{name}_{seed}_reference.npz'
            assert stats['reference']==sha(file) and stats['independent_cuts']==8
            assert all(sha(TOP/f)==s for f,s in stats['source'].items())
            assert stats['histories']==8 and len(rows)==stats['cuts']==64
            assert stats['different_laws']==sum(r['different_laws']for r in rows)
            for row in rows:
                snapshots.append(dict(model=name,seed=seed,**row))
            data={}
            for key in ('known_mrad','q_mrad','weight','shape_mrad','retain_mrad','dense_A','dense_Nm',
                        'state_ms','shape_ms','retain_ms'):
                v=np.array([r[key]for r in rows])
                data[key+'_max']=v.max()
                data[key+'_median']=np.median(v)
                np.testing.assert_allclose(data[key+'_max'],stats[key]['max'],atol=1.e-12,rtol=0.)
            summary.append(dict(model=name,seed=seed,cuts=len(rows),different_laws=stats['different_laws'],
                          independent_max=stats['independent_max'],**data))
            sources[k]=receipt['outputs']
    assert len(snapshots)==384
    summarize(D/'online/report',dict(single=summary,snapshots=snapshots))
    write(D/'online/accepted.json',dict(sources=sources,tests=384,
               rejected=['cpu_live_test_composed_6101','cpu_live_test_full_6101'],
               additional_check=['cpu_live_test_full_6102','cpu_live_test_full_6103']))


def clock(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def complete():
    jobs,waves,outputs=catalog(83)
    records={k:get(D/'state'/f'{k}.json')for k in jobs}
    prior=get(AUDIT/'final.json')
    assert prior['planned']==1081 and prior['outputs_verified']==prior['outputs']
    assert prior['edges_verified']==prior['total_edges']
    accepted=get(D/'online/accepted.json')
    earlier={k for r in prior['older_source'].values()for k in r['nodes']}
    prior_events={}
    for f in (D/'state').glob('*.prior*.json'):
        r=get(f)
        k=f.name.split('.prior')[0]
        if k not in jobs: continue
        prior_events[f.stem]=dict(status=r['status'],now=records[k]['status'],
                         retained=bool(r.get('log') and (D/'logs'/r['log']).exists()))
    starts=[];epochs=[]
    bytes_verified=0;checked=0;edges=0
    entry={};drift=[];training={}
    for path in sorted(SRC.glob('*.py')):
        ast.parse(path.read_text(),path.name)
        entry[path.name]=sha(path)
    for key,(wave,spec) in jobs.items():
        r=records[key]
        assert r['status']=='ok' and r['rc']==0 and r['job']==spec and r['wave']==wave
        assert r['start']<=r['end'] and (D/'logs'/r['log']).exists()
        assert set(r['outputs'])==set(spec['out'])
        for dep in spec.get('after',[]):
            assert records[dep]['end']<=r['start'],(key,dep)
            edges+=1
        for relative,sig in r['outputs'].items():
            file=D/relative
            assert file.is_file() and sha(file)==sig
            bytes_verified+=file.stat().st_size;checked+=1
        path=spec['args'][0]
        if entry[path]!=r['source']:
            if key in earlier:
                note='identified_previous_source'
            elif key=='graph_review':
                note='interim_count_only'
            elif wave=='wave75':
                note='original_gpu_reference'
            elif wave=='wave76' and key in accepted['rejected']:
                note='invalid_recomputed'
            elif wave=='wave76' and key in accepted['additional_check']:
                note='recomputed_with_extra_check'
            else:
                raise ValueError(('entry version',key))
            drift.append(dict(task=key,wave=wave,used=r['source'],latest=entry[path],reason=note))
        full=any(v.endswith('.pt')for v in spec['out'])and wave in ('wave6','wave23','wave48','wave61')
        if full:
            b=next(f for f in spec['out'] if f.endswith('.pt'))
            x=get((D/b).with_suffix('.json'))
            assert x['sha']==r['outputs'][b]
            steps=x.get('updates',x.get('steps'))
            trained=training.setdefault(wave,dict(weights=0,updates=0,epochs=0))
            trained['weights']+=1
            trained['updates']+=steps
            trained['epochs']+=len(x['curve'])
        for mark,factor in [('start',1),('end',-1)]:
            starts.append((r[mark],factor,int(full),int(bool(spec.get('gpu')))))
    assert checked==outputs
    assert sum(x['weights']for x in training.values())==87
    assert sum(x['updates']for x in training.values())==228096
    # Overlap is based on launch/completion receipts including setup, distinct from utilization samples.
    active=np.zeros(3,dtype=int)
    peaks=active.copy()
    bins=Counter()
    events=sorted(starts)
    before=events[0][0]
    for at,d,fit,gpu in events:
        bins[int(active[1])]+=at-before
        before=at
        active+=d*np.array([1,fit,gpu])
        peaks=np.maximum(peaks,active)
    assert not active.any()
    report=dict(waves=waves,planned=len(jobs),outputs=outputs,bytes_verified=bytes_verified,
          dependencies=edges,training=training,prior_events=prior_events,source_differences=drift,
          start=clock(events[0][0]),end=clock(events[-1][0]),elapsed=events[-1][0]-events[0][0],
          peak_workers=peaks.tolist(),training_occupancy_s=dict(bins),code=entry,accepted_cpu=accepted)
    write(AUDIT/'delivery.json',report)
    print(report['planned'],report['outputs'],report['training'],report['peak_workers'],flush=True)


if __name__=='__main__':
    {'native':native,'complete':complete}[sys.argv[1]]()
