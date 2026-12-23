"""CPU streaming audit against signed T and U forecasts. The calibration service sees 48 past pairs only."""
from pathlib import Path
import json,time,sys,os,fcntl,subprocess as sp
import numpy as np,torch as t
import p1t_stream as online
import p1t_predict as T
import p1u_predict as U
from p1t_stream import tr,co,q,d,SCALE
TAGS=('check',*d.TEST)
PERF=('normal','up','rest92','idle_j')
def stamp():return [co.sha(__file__),*online.sign(),*U.source()]
def dataset(kind,tag):
    if kind=='t':return d.read(tag,['commands','rx','plans'])
    return U.data.observations(tag)
def refit(kind):
    # Batch different single-device calibration requests. This is only the initialization.
    signals=[dataset(kind,tag)for tag in TAGS]
    ids=np.arange(512)%len(signals)
    u=np.stack([x['commands'][1,:48]for x in signals])[ids]
    sensors=np.stack([x['rx'][1,:48]for x in signals])[ids]
    start=time.perf_counter()
    initial=online.M.fit.bank.calibrate(u,sensors)
    cal=online.M.refine(initial,u,sensors)
    elapsed=time.perf_counter()-start
    return {tag:{k:v[i:i+1].copy()for k,v in cal.items()}for i,tag in enumerate(TAGS)},elapsed
def clock():return time.perf_counter_ns()/1.e6
def timing(v):
    q=np.asarray(v)[12:]
    return dict(n=len(q),median=float(np.median(q)),p95=float(np.percentile(q,95)),p99=float(np.percentile(q,99)),
               maximum=float(q.max()),beyond_20=int((q>20.).sum()))
def gap(a,b):return float(abs(a-b).max())
def expect_exception(fn):
    try:fn()
    except RuntimeError:return
    raise AssertionError('missing state-order guard')
@t.inference_mode()
def one(kind,spec,tag,system,cal,threads=4):
    x=dataset(kind,tag)
    u,rx,plans=[x[name][1]for name in ('commands','rx','plans')]
    test=tag in PERF
    model=system if kind=='t'else system.backbone
    instance=online.Stream(model,u[:48],rx[:48],cal,threads)
    if kind=='t':
        fo=T.forecast(spec,tag)
        thresholds=T.read(T.locked(spec))['gates']
        ref=T.tr.tensors(tag,False)
    else:
        fo=U.forecast(spec,tag)
        cut=U.read(U.locked(spec))['thresholds']['phase']['1']
        ref=tuple(t.from_numpy(z)for z in U.data.visible(tag))
    context=gap(ref[0][1].numpy(),instance.context[0].numpy())
    assert context<2.e-5,(tag,context)
    prior=[];supports=[];coordinates=[];times=[];request=[];response=[];cost=[];times1=[]
    for i in range(48,160):
        start=clock()
        prior.append(instance.predict(u[i]))
        if i==48:
            expect_exception(lambda:instance.predict(u[i]))
            expect_exception(lambda:instance.forecast(plans[-1]))
        instance.consume(rx[i]);post=clock()
        if i==48:expect_exception(lambda:instance.consume(rx[i]))
        if (i+1)%8==0:
            supports.append(instance.support[0].numpy().copy())
            coordinates.append(instance.taps[0].numpy().copy())
        if test:
            if kind=='t':instance.choose(plans[-1],thresholds)
            else:instance.phase(system,plans[-1],cut)
            end=clock()
            times.append(end-start);times1.append(post-start)
        if i+1 in d.CUTS:
            cut_id=d.CUTS.index(i+1)
            saved=[a.clone()for a in instance.state]
            phys=instance.physical.copy();theta=instance.pack.copy()
            if kind=='t':
                r=instance.choose(plans[cut_id],thresholds)
                response.append(r['y']);cost.append(r['risk']);request.append([r['original'],r['strict']])
            else:
                r=instance.phase(system,plans[cut_id],cut)
                response.append(r['y'])
            for a,b in zip(saved,instance.state):t.testing.assert_close(a,b,rtol=0,atol=0)
            np.testing.assert_array_equal(instance.physical,phys);np.testing.assert_array_equal(instance.pack,theta)
    report=dict(profile=context,evidence=gap(np.stack(supports),ref[3][1].numpy()),
        pose=gap(np.stack(coordinates),ref[4][1].numpy()),incoming=instance.samples,steps=instance.n)
    assert instance.n==instance.samples==112
    if test:report.update(full_ms=timing(times),incremental_ms=timing(times1))
    if kind=='t':
        report.update(prior=gap(np.asarray(prior),fo['one'][1]),trajectory=gap(np.asarray(response),fo['y'][1]),
             risk=gap(np.asarray(cost),fo['r'][1]))
        old=[]
        for k,cmd in enumerate(plans):
            y=fo['y'][1:2,k];r=fo['r'][1:2,k];arg=cmd[None]
            idx,quality=T.C.scores(y,r,arg,'learn')
            one=int(T.C.apply(idx,quality,thresholds['8']['original'])[0])
            scores=T.strict.score(y,r,arg)['joint'][0]
            two=int(scores.argmax())if scores.max()>thresholds['8']['strict']['joint']['1']else 0
            old.append([one,two])
        report.update(action=request,expected=old,match=bool(request==old))
    else:
        y=response[-1]
        report.update(trajectory=gap(y,fo['y'][1]),phase=gap(r['trajectory'],fo['wave'][1]),
            dense=gap(r['dense'],fo['dense'][1]),support=gap(r['support'],fo['probability'][1]),
            risk=gap(r['outcome'],fo['envelope'][1]))
        scores=U.scores(fo,x['plans'][:,2])['phase'][1]
        choice=int(scores.argmax())if scores.max()>cut else 0
        report.update(action=r['choice'],expected=choice,match=bool(r['choice']==choice))
    assert np.isfinite(report['trajectory'])and np.isfinite(report['risk'])
    report['agrees']=bool(report['match']and report['trajectory']<.00025 and report['risk']<.003)
    return report
def verify(kind,mode,follow):
    if kind=='t':p,queue,spec=T,'as-p1tforecast',T.q.spec(mode)
    else:p,queue,spec=U,'as-p1uforecast',U.q.spec(mode)
    while not p.receipt(spec).exists():
        if not follow or (sp.run(['tmux','has-session','-t','='+queue],capture_output=True).returncode and not p.receipt(spec).exists()):
            raise RuntimeError('Missing forecast',spec)
        time.sleep(24)
    meta=p.certify(spec)
    m=T.model(spec,'cpu')if kind=='t'else U.tr.model(spec,'cpu')
    profiles,elapsed=refit(kind)
    rows={}
    for tag in TAGS:
        rows[tag]=one(kind,spec,tag,m,profiles[tag])
        item=rows[tag]
        print(kind,mode,tag,item['trajectory'],item['risk'],item['match'],item.get('full_ms',{}).get('p95'),flush=True)
    target=(T.D if kind=='t'else U.D)/'reports'/('stream_'+mode+'.json')
    co.write(target,dict(source=stamp(),weight=meta['weight'],forecast=co.sha(p.receipt(spec)),cases=rows,
        verified=sum(row['agrees']for row in rows.values()),calibration_batch_seconds=elapsed,threads=4,
        timing='12 warm-up steps per group; 100 timing observations; concurrent D57; no hardware qualification'))
def main(kind,follow):
    co.verify();T.tr.setup()
    assert kind in ('t','u')
    with (T.D/'state'/('stream_'+kind+'.lock')).open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in (('joint','gru')if kind=='t'else ('phase','gru')):verify(kind,k,follow)
if __name__=='__main__':main(sys.argv[1],'follow'in sys.argv)
