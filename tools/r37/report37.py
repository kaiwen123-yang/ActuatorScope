"""Publish reproducible anonymous aggregates only, after checking source and task receipts."""
import csv
import io
import json
import re
import sys
from pathlib import Path

from base37 import D,TOP,sha,get,write,SEEDS

DEST=TOP/'experiments/r37'
REPORTS=dict(service='application/report',force='burden/report',forcecontrol='burden/loop/report',
        live='online/report',solo='online/episodes/report',delay='latency/report',
        audit='audit/ambiguity_primary',common='audit/ambiguity_new',
        held='moments/fresh/report',endpoints='moments/fresh/control/report',
        physics='moments/report',split='results/split_primary',breakdown='results/split_full',
        primary='results/report_primary',main='results/report_full',
        pretransfer='results/transfer_legacy',transfer='results/transfer_all',
        preliminary='results/transfer_main',credit='results/credit',
        preloads='cross/table_full',cadence='cadence/report_full',
        cut='readout/report_full',active='results/information_full',
        mpc='results/control_full',dense='interval/report_all',
        query='query/report',suffix='joint/report_all',retained='joint/report_main')


def verify(folder):
    f=D/folder/'summary.json'
    payload=get(f)
    record=str(f.relative_to(D))
    # Identify the publishing task by its registered output, not by filesystem recency.
    ids=[key for w in DEST.glob('wave*.json')for key,v in get(w).items()if record in v['out']]
    assert len(ids)==1,(record,ids)
    receipt=get(D/'state'/f'{ids[0]}.json')
    assert receipt['status']=='ok' and receipt['outputs'][record]==sha(f)
    if 'tables' in payload:
        expected=payload['tables']
    elif 'cells' in payload and 'within' in payload:
        expected={'cells.csv':payload['cells'],'paired.csv':payload['within']}
    else:
        expected={name+'.csv':v['sha']for name,v in payload.items()}
    for name,checksum in expected.items():
        assert re.fullmatch(r'[a-zA-Z0-9_]+\.csv|overview\.json',name)
        assert sha(f.parent/name)==checksum
    return ids[0],f,expected,payload


def emit_table(key,fields,rows):
    text=io.StringIO()
    w=csv.writer(text,lineterminator='\n')
    w.writerow(fields)
    for row in rows:
        assert len(row)==len(fields)
        w.writerow(row)
    blob=text.getvalue()
    assert re.fullmatch(r'[a-zA-Z0-9_.,+| \n"\[\]\-]+',blob)
    if len(blob.encode())>=675000:
        assert len(rows)>1
        cut=len(rows)//2
        return {**emit_table(key+'_1',fields,rows[:cut]),**emit_table(key+'_2',fields,rows[cut:])}
    assert re.fullmatch(r'[a-zA-Z0-9_]+',key)
    f=DEST/(key+'.csv')
    f.write_text(blob)
    with f.open(newline='')as fp:
        stored=list(csv.reader(fp))
        assert stored[0]==fields and stored[1:]==[[str(x)for x in row]for row in rows]
    return {f.name:dict(rows=len(rows),sha=sha(f))}


def export(alias):
    job,f,expected,payload=verify(REPORTS[alias])
    data={}
    for name,digest in expected.items():
        src=f.parent/name
        if name=='overview.json':
            path=DEST/(alias+'_overview.json')
            write(path,get(src))
            assert get(path)==get(src)
            out={path.name:dict(sha=sha(path))}
        else:
            with src.open(newline='')as fp:
                fields,*rows=csv.reader(fp)
            if name[:-4] in payload and isinstance(payload[name[:-4]],dict):
                assert len(rows)==payload[name[:-4]]['rows']
            out=emit_table(alias+'_'+name[:-4],fields,rows)
        data[name]=dict(original=digest,parts=out)
    index=dict(source=sha(f),task=job,tables=data)
    write(DEST/(alias+'_index.json'),index)
    print(job,{k:len(v['parts']) for k,v in data.items()},flush=True)


def training(which):
    stage={'core':6,'b1':6,'b2':23,'b4':48,'b6':61,'c15':91}[which]
    jobs=get(DEST/f'wave{stage}.json')
    rows=[];history=[]
    for k,job in jobs.items():
        weights=[q for q in job['out']if q.endswith('.pt')]
        if not weights:continue
        script,method,seed,*extra=job['args']
        if which=='core'and method not in ('port','gru37','direct37'):continue
        receipt=get(D/'state'/f'{k}.json')
        assert receipt['job']==job and receipt['status']=='ok' and len(weights)==1
        weights=D/weights[0]
        info=weights.with_suffix('.json')
        desc=get(info)
        for f in (weights,info):
            assert sha(f)==receipt['outputs'][str(f.relative_to(D))]
        assert desc['sha']==sha(weights)
        log=desc['curve']
        rounds={'core':24,'b1':24,'b2':8,'b4':16,'b6':12,'c15':20}[which]
        assert len(log)==rounds and [z['epoch']for z in log]==list(range(1,rounds+1))
        peak=desc.get('peak_mib',desc.get('peak',max(x.get('peak',0)for x in log)))
        params=desc.get('params',desc.get('parameters',592935))
        steps=desc.get('steps',desc.get('updates'))
        assert steps==(4608 if stage==6 else 2304 if stage==61 else 960 if stage==91 else 768)
        key=[method,seed,extra[0]if extra else 'default']
        rows.append(key+[params,steps,rounds,peak,log[-1]['seconds'],desc['sha'],sha(info),receipt['source']])
        for v in log:
            history.append(key+[v['epoch'],v['seconds'],json.dumps(v['train']),json.dumps(v.get('valid',v.get('val')))])
    assert len(rows)=={'core':9,'b1':36,'b2':24,'b4':12,'b6':15,'c15':12}[which]
    ids=['method','seed','version']
    emit_table(which+'_weights',ids+['parameters','updates','epochs','peak_MiB','elapsed_s',
                          'weight_sha256','record_sha256','script_sha256'],rows)
    emit_table(which+'_epochs',ids+['epoch','elapsed_s','training','validation'],history)
    print(which,len(rows),'models',sum(v[4]for v in rows),'updates',len(history),'epochs')


if __name__=='__main__':
    for name in sys.argv[1:]:
        if name in REPORTS:
            export(name)
        else:
            training(name)
