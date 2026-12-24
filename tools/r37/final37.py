"""Reconcile the additional effort experiment and the previously closed-loop graph together."""
from pathlib import Path
import sys
import ast

from base37 import D,TOP,SRC,get,sha,write
from reconcile37 import catalog
from audit_delivery37 import clock


def main():
    plan,waves,items=catalog(98)
    records={name:get(D/'state'/f'{name}.json')for name in plan}
    counts={}
    initial=get(D/'audit/delivery.json')
    assert initial['planned']==1309
    weight_count=sum(v['weights']for v in initial['training'].values())
    updates=sum(v['updates']for v in initial['training'].values())
    verified=0
    n=0
    for key,(wave,job) in plan.items():
        state=records[key]
        assert job==state['job']and state['status']=='ok' and state['rc']==0
        assert all(records[k]['end']<=state['start'] for k in job.get('after',[]))
        assert set(state['outputs'])==set(job['out'])
        if int(wave[4:])<83:
            # The first 83 waves have already received full byte verification by wave84.
            continue
        path=SRC/job['args'][0]
        assert sha(path)==state['source']
        ast.parse(path.read_text())
        assert (D/'logs'/state['log']).is_file()
        for f,digest in state['outputs'].items():
            assert sha(D/f)==digest,(f,digest)
            verified+=1
        if wave=='wave91':
            model=next(k for k in job['out'] if k.endswith('.pt'))
            record=get((D/model).with_suffix('.json'))
            assert record['steps']==960 and len(record['curve'])==20 and record['parameters']==185542
            assert record['sha']==state['outputs'][model]
            n+=1
            weight_count+=1
            updates+=record['steps']
        counts[wave]=counts.get(wave,0)+1
    assert n==12 and weight_count==99 and updates==239616
    assert items==verified+initial['outputs']
    first=min(r['start']for r in records.values())
    last=max(r['end']for r in records.values())
    report=dict(waves=len(waves),tasks=len(plan),outputs=items,edges=sum(g['edges']for g in waves.values()),
                weight_count=weight_count,updates=updates,verified_by_wave84=initial['outputs'],
                additional_outputs=verified,additional_tasks=counts,prior_report=sha(D/'audit/delivery.json'),
                first=clock(first),last=clock(last),elapsed_s=last-first)
    write(D/'audit/all.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main()
