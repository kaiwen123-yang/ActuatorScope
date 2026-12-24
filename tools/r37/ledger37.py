"""Count and verify receipts from all 102 experimental waves before the closing receipt."""
from collections import defaultdict
import sys
from pathlib import Path
from base37 import D,SRC,get,sha,write
from reconcile37 import catalog
from audit_delivery37 import clock


def main():
    jobs,waves,n=catalog(102)
    records={k:get(D/'state'/f'{k}.json')for k in jobs}
    first=get(D/'audit/all.json')
    assert first['weight_count']==99 and first['updates']==239616
    outputs=0
    duration=defaultdict(float)
    training={}
    earliest=min(r['start']for r in records.values())
    last=max(r['end']for r in records.values())
    for key,(owner,job)in jobs.items():
        state=records[key]
        assert state['status']=='ok' and state['rc']==0 and state['job']==job and state['wave']==owner
        assert all(records[j]['end']<=state['start']for j in job.get('after',[]))
        assert set(job['out'])==set(state['outputs'])
        for name,ref in state['outputs'].items():
            assert ref==sha(D/name),name
            outputs+=1
        if int(owner[4:])>=98:
            assert state['source']==sha(SRC/job['args'][0])
        duration[owner]+=state['end']-state['start']
        if owner in ('wave6','wave23','wave48','wave61','wave91') and any(x.endswith('.pt')for x in job['out']):
            summary=get(D/next(x for x in job['out']if x.endswith('.json')))
            q=training.setdefault(owner,dict(weights=0,epochs=0,updates=0))
            q['weights']+=1
            q['epochs']+=len(summary['curve'])
            q['updates']+=summary.get('steps',summary.get('updates'))
    assert sum(x['updates']for x in training.values())==first['updates']
    assert sum(x['weights']for x in training.values())==first['weight_count']
    assert n==outputs
    for name,total in duration.items():
        waves[name]['summed_worker_seconds']=round(total,3)
    old=[]
    for f in sorted((D/'state').glob('*.prior*.json')):
        v=get(f)
        task=f.name.split('.prior')[0]
        old.append(dict(attempt=f.stem,reason=v['status'],current=records[task]['status'],
                 log_retained=bool(v.get('log')and (D/'logs'/v['log']).exists())))
    result=dict(start=clock(earliest),end=clock(last),wall_seconds=last-earliest,
        tasks=len(jobs),edges=sum(v['edges']for v in waves.values()),registered_files=n,
        training=training,earlier=old,waves=waves,base=sha(D/'audit/all.json'),
        selected_cpu=sha(D/'online/accepted.json'))
    write(D/'audit/ledger.json',result)
    print('verified',len(jobs),n,training,flush=True)


if __name__=='__main__':
    main()
