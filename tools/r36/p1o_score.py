"""P1O locked development scoring. No candidate selection on any evaluation root."""
import json,sys,fcntl,time
from pathlib import Path
import numpy as np,torch as t
from scipy.stats import t as student
import p1k_run as batch
from p1k_run import tr,co,D
from p1k_data import m,ph,SCALES,controls
from p1g_score import metric
CONTROLS=('best','soft','gru','attention','point','ssm','residual','nomemory','untied')
ROOTS=('m7','joint2')
def signature():
    return [co.sha(__file__),co.sha(Path(__file__).with_name('p1g_score.py')),*batch.sig(),*tr.data.sign()]
def pair(alt,main):
    x=alt-main;n=len(x);se=x.std(ddof=1)/np.sqrt(n)
    return dict(gain=float(x.mean()),lower=float(x.mean()-se*student.ppf(1-.025/18,n-1)),
        hi=float(x.mean()+se*student.ppf(.975,n-1)),lo=float(x.mean()-se*student.ppf(.975,n-1)),
        worse=int((x< -1.e-6).sum()),worst=int(x.argmin()),worst_loss=float(-x.min()))
def score(y,preds):
    vals=[metric(y,z.astype(float))for z in preds]
    p=np.stack([a['primary']for a in vals])
    raw=p.mean(0)
    out={k:float(np.mean([r[k].mean()for r in vals]))for k in vals[0]if k!='by_time'}
    out.update(seed=p.mean(1).tolist(),tail5=float(np.sort(raw)[-int(np.ceil(len(raw)*.05)):].mean()),
        by_time=np.mean([r['by_time']for r in vals],(0,1)).tolist())
    return out,raw
def archive(spec):return D/'scores'/(tr.key(*spec)+'.npz')
def check(spec):
    f=archive(spec)
    rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['source']==signature() and rec['sha']==co.sha(f) and rec['weight']==batch.receipt(spec)['sha']
    return rec
@t.inference_mode()
def predict(spec,box):
    f=archive(spec)
    if f.with_suffix('.json').exists():check(spec);return
    model=tr.load(spec)
    table={};predictions={}
    for tag in m.TEST:
        x,c,u,y=box[tag]
        pred=t.cat([model(*v)for v in zip(x.split(128),c.split(128),u.split(128))])
        assert pred.shape==y.shape and t.isfinite(pred).all()
        t.testing.assert_close(pred[:,1,:2],pred[:,3,:2],atol=3.e-5,rtol=3.e-5)
        z=pred.cpu().numpy()*SCALES
        predictions[tag]=z
        table[tag]=score(m.read(tag,['truth'])['truth'][...,:6].astype(float),[z])[0]['primary']
    co.save(f,**predictions)
    co.write(f.with_suffix('.json'),dict(source=signature(),weight=batch.receipt(spec)['sha'],sha=co.sha(f),metrics=table))
    print('SCORED',tr.key(*spec),flush=True)
def summary(tag):
    d=m.read(tag,['truth','rest'])
    y=d['truth'][...,:6].astype(float)
    w,_,_,_,_=controls(*[ph.load(k,tag)for k in ('base','bend')])
    table={};raw={}
    for name in (*w,*batch.LEARN,*batch.DIRECT):
        if name in w:preds=[w[name]]
        else:
            preds=[]
            for seed in tr.SEEDS:
                spec=batch.job(name,s=seed)
                with np.load(archive(spec))as a:preds.append(a[tag])
        table[name],raw[name]=score(y,preds)
        if name=='joint':
            # Keep predictions and teachers separate until all model inputs are assembled.
            assert len(preds)==3
    pairs={name:pair(raw[name],raw['joint'])for name in CONTROLS}if tag in ROOTS else {}
    co.save(D/'scores'/('paired_'+tag+'.npz'),**raw)
    by_rest={}
    for name,mask in [('short',d['rest']<=9),('long',d['rest']>=16)]:
        by_rest[name]=dict(n=int(mask.sum()),scores={k:float(v[mask].mean())for k,v in raw.items()})
    return dict(n=len(y),seed=m.TAGS[tag][0],metrics=table,pairs=pairs,by_rest=by_rest)
def summarize():
    signed=json.loads((D/'state'/'trained.json').read_text())
    assert signed['sig']==batch.sig()
    rows={};registry={}
    for spec in batch.jobs():
        key=tr.key(*spec)
        receipt=batch.receipt(spec)
        record=check(spec)
        assert receipt['sha']==signed['models'][key]
        rows[key]=dict(spec=spec,n=spec[2]*8192,params=receipt['params'],seconds=receipt['elapsed'],step=receipt['step'],
            peak=receipt['peak'],validation=receipt['curve'][-1]['valid'],effects=record['metrics'],
            weight=receipt['sha'],prediction=record['sha'])
        registry[key]=receipt['curve']
    # All main methods at equal elapsed training ceilings, per seed. No interpolation.
    timecheck={}
    for seed in tr.SEEDS:
        keys=[tr.key(*batch.job(mode,s=seed)) for mode in batch.LEARN]
        cap=min(rows[k]['seconds']for k in keys)
        def last(k):
            history=[r for r in registry[k] if r['seconds']<=cap]
            if not history:return None
            a=history[-1]
            return [a['step'],a['seconds'],a['valid']['angle']]
        timecheck[str(seed)]=dict(cap=cap,validation={k:last(k) for k in keys})
    roots={tag:summary(tag)for tag in m.TEST}
    assert sum(a['n']for a in roots.values())==9216
    passed=sum(rec['lower']>0 for k in ROOTS for rec in roots[k]['pairs'].values())
    matched=roots['m8']['metrics']
    guard=matched['joint']['primary']<=matched['best']['primary']*1.05
    obj=dict(scope='P1J-O independent synthetic development',hardware=False,sealed=False,source=signature(),
        roots=roots,comparisons=18,positive=passed,all_primary=passed==18,matched_guard=guard,
        models=len(rows),updates=sum(v['step']for v in rows.values()))
    assert obj['models']==60 and obj['updates']==184320
    out=D/'reports'
    co.write(out/'primary.json',obj)
    co.write(out/'capacity.json',dict(source=signature(),trained=rows,seconds_diagnostic=timecheck))
    co.write(out/'curves.json',registry)
    co.write(D/'state'/'scored.json',dict(source=signature(),results={k:co.sha(out/(k+'.json')) for k in ('primary','capacity','curves')}))
    print('SIGNED',obj['models'],obj['updates'],passed,guard,flush=True)
def main():
    co.verify()
    with (D/'state'/'score.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tr.setup(4611)
        assert json.loads((D/'state'/'trained.json').read_text())['sig']==batch.sig()
        box={tag:tr.inputs([tag])for tag in m.TEST}
        for spec in batch.jobs():predict(spec,box)
        summarize()
if __name__=='__main__':main()
