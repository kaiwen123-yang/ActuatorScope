"""Second continuous root. Hold the physical predictions fixed across three evidence interventions."""
from pathlib import Path
import json,os,time,sys,fcntl
import numpy as np,torch as t
from scipy.stats import t as student
import p1p_stream as st
from p1p_stream import n,D,d,co,q,SCALES,CUTS
from p1p_score import movement,norms
SEED=397310
TREAT=('fixed','adaptive','hold','cost','both')
def source():
    return [co.sha(__file__),co.sha(co.TOP/'experiments/r36/p1p_refresh.md'),*st.code()]
@t.inference_mode()
def prepare():
    q.tr.setup(4711)
    old=d.TAGS['stream']
    try:
        d.TAGS['stream']=(SEED,128,7)
        z,x,u,eps,*_=d.simulate('stream')
    finally:d.TAGS['stream']=old
    h=d.m.simulate(z,x,u)[0]
    rx=np.rint((h[:,:,:3]+eps)/d.p.UNIT)*d.p.UNIT
    view=dict(commands=x.astype('f'),rx=rx.astype('f'),valid=np.ones_like(rx,'f'))
    plans=u.astype('f')
    base=st.keep(view,slice(0,48))
    libs={k:n.library(k)for k in ('base','bend')}
    family,par,c,arm,early=st.calibrate(base)
    replay=n.Reference(arm,early,libs).run(base['commands'][:,None])[:,0,:,:3]
    engine=st.LoadState(base,replay,libs,family,par,c,(arm,early))
    store={};picks={}
    for end in range(48,289):
        if end>48:engine.update(st.keep(view,slice(end-1,end)))
        picks[end]=engine.choice.copy()
        if end not in CUTS:continue
        static=engine.inputs(plans,False)
        recent,ctx,cmd=engine.inputs(plans,True)
        hold=recent.copy();cost=ctx.copy()
        values=rx[:,end-48:end]
        innov=values-st.columns(engine.replay,engine.choice)
        penalty=np.log1p(.25*(innov/np.array([.0012,.045,.03]))**2).mean((1,2))
        cost[:,9]=np.log1p(penalty)
        if end-20 in picks:
            # States propagated independently all the way from calibration; the choice is twenty reports old.
            prior=st.columns(engine.replay,picks[end-20])[:,-20:]
            hold[:,-20:,10:13]=np.arcsinh((values[:,-20:]-prior)/np.array([.002,.06,.05]))*.25
        for k,items in zip(TREAT,[static,(recent,ctx,cmd),(hold,ctx,cmd),(recent,cost,cmd),(hold,cost,cmd)]):
            for field,val in zip(('x','c','p'),items):store.setdefault(k+field,[]).append(val)
    # No labels or switch index were passed to the estimator.
    ys=[d.m.simulate(z,x[:,:i],u)[1][...,:6]for i in CUTS]
    f=D/'tmp'/'refresh.npz'
    co.save(f,**{k:np.stack(r)for k,r in store.items()},labels=np.stack(ys),change=z[:,16])
    co.write(D/'state'/'refresh.json',dict(source=source(),seed=SEED,sha=co.sha(f)))
    print('refresh inputs frozen',flush=True)
@t.inference_mode()
def score():
    t.set_num_threads(6);t.backends.mha.set_fastpath_enabled(False);t.backends.cuda.matmul.allow_tf32=True
    f=D/'tmp'/'refresh.npz'
    rec=json.loads((D/'state'/'refresh.json').read_text())
    assert rec['source']==source()and rec['sha']==co.sha(f)
    with np.load(f)as z:box={k:z[k]for k in z.files}
    labels=box['labels'];when=box['change'];ticks=np.asarray(CUTS)
    for k in TREAT[2:]:np.testing.assert_array_equal(box[k+'p'],box['adaptivep'])
    mask=ticks[:,None]-when[None]>40
    def late(pred):
        e=norms(movement(pred)-movement(labels)).mean(0)
        return (e*mask).sum(0)/mask.sum(0)
    base={k:st.analyze(labels,[box[k+'p'][...,1:]*SCALES],ticks,when)for k in TREAT[:2]}
    stats={};tests={};fingerprints={}
    for mode in ('port','gru'):
        models=[q.tr.load(q.job(mode,seed=s),device='cpu')for s in q.tr.SEEDS]
        fingerprints[mode]=[q.tr.receipt(q.job(mode,seed=s))['sha']for s in q.tr.SEEDS]
        rows={};metrics={}
        for key in TREAT:
            x,c,p=[t.from_numpy(box[key+field]).flatten(0,1)for field in ('x','c','p')]
            a=[]
            for m in models:
                out=t.cat([m(*args)for args in zip(x.split(256),c.split(256),p.split(256))])
                assert t.isfinite(out).all()
                a.append(out.reshape(len(ticks),128,4,10,6).numpy()*SCALES)
            scores=st.analyze(labels,a,ticks,when)
            metrics[key]=scores;rows[key]=late(np.stack(a))
            np.testing.assert_allclose(rows[key].mean(),scores['late']['average'])
            print(mode,key,scores['late'],flush=True)
        stats[mode]=metrics
        for key in TREAT[2:]:
            v=rows['adaptive']-rows[key]
            lower=v.mean()-student.ppf(1.-.025/6,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
            tests[mode+'_'+key]=dict(gain=float(v.mean()),lower=float(lower),worse=int((v<0).sum()))
    out=D/'reports'/'refresh.json'
    co.write(out,dict(seed=SEED,n=128,source=rec,weights=fingerprints,scope='secondary, no retraining, simulated',
                      physics=base,networks=stats,paired=tests))
    print('SIGNED',co.sha(out),flush=True)
if __name__=='__main__':
    co.verify()
    with (D/'state'/'refresh.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (D/'state'/'refresh.json').exists():prepare()
        score()
