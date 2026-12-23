"""P1S matched old-menu motion, direction errors and equal-coverage decision comparisons."""
import sys,os,json,time,fcntl,subprocess as sp
from pathlib import Path
import numpy as np
from scipy.stats import t as student,rankdata
from scipy.special import expit
import p1s_predict as pred
import p1s_base as base
import p1s_risk as C
import p1s_data as d
from p1s_predict import tr,q,co,D,TEST,read
R=D/'reports'
REST=('rest24','rest60','rest92','sticky')
CHANGE=('up','down','friction','spring','joint')
PHYS=('fixed','map','soft')
NAMES=(*PHYS,*q.PRIMARY,*q.DIAG,'abc_small','gru_small','abc_large','gru_large')
def sign():return [co.sha(__file__),co.sha(base.__file__),*pred.sign()]
def method(spec):return spec[0]+(''if spec[1]==1 else '_small'if spec[1]==0 else '_large')
def items(mode):return [s for s in q.jobs()if method(s)==mode]
def cases(tag):
    if tag in REST:return [('preload','interaction',2)]
    if tag in CHANGE:return [('early','changed',1),('late','changed',2)]
    return [('final','average',2)]
def effect(y):
    q=y[:,:,:4,:,3].astype(float)
    return (q[:,:,1:]-q[:,:,:1])*1000.
def rms(x):return np.sqrt(np.mean(x*x,(-1,-2)))
def evaluate(truth,y):
    a=effect(y);b=effect(truth)
    error=rms(a-b)
    delta=y[:,:,:4].astype(float)-truth[:,:,:4]
    result=dict(average=C.paired(error),changed=error[1::2],stable=error[::2],
        interaction=rms((a[1::2]-a[::2])-(b[1::2]-b[::2])),
        amplitude=rms(a[1::2]-a[::2]),zero=rms(b[1::2]-b[::2]),
        time=C.paired(np.sqrt(np.mean((a-b)**2,2))))
    for name,j,unit in [('load',3,1000.),('current',5,1.),('shaft',4,1.),('encoder',0,1000.)]:
        result[name]=C.paired(rms(delta[...,j]*unit))
    return result
def diff(v,count):
    n=len(v);se=float(v.std(ddof=1))/np.sqrt(n)
    return dict(gain=float(v.mean()),lower=float(v.mean()-student.ppf(1-.025/count,n-1)*se),
                n=n,worse=int((v<-1.e-7).sum()),better=int((v>1e-7).sum()),worst=float(max(0.,-v.min())))
def calculate(mode,tag,truth,plans,values,locks):
    entries=[evaluate(truth.astype(float),r['y']) for r in values]
    means={key:np.mean([v[key]for v in entries],0)for key in entries[0]}
    stats={key:v.mean(0).tolist()for key,v in means.items()}
    raw={'interaction':means['interaction'][:,2]};actions={}
    for label,field,at in cases(tag):
        err=means[field][:,at]
        stats['tail_'+label]=float(np.sort(err)[-int(np.ceil(len(err)*.05)):].mean())
        stats['seed_'+label]=[float(e[field][:,at].mean())for e in entries]
        raw[label]=err
        if label=='preload':raw['zero']=means['zero'][:,at]
    decision={}
    for width in (4,8):
        collected=[]
        for i,r in enumerate(values):
            risk=None if mode in PHYS else r['risk'][:,2,:width]
            w=None if mode in PHYS else locks[i][str(width)]
            row,chosen=C.eval_row(truth[:,2,:width],r['y'][:,2,:width],risk,plans[:,2,:width],w,mode not in PHYS)
            collected.append(row)
            for k,index in chosen.items():actions.setdefault(str(width)+'_'+k,[]).append(index.astype('i1'))
        summary,source=C.reduce(collected)
        decision[str(width)]=summary
        for k,a in source.items():raw[str(width)+'_'+k]=a
    return dict(motion=stats,decision=decision),{**raw,**{'choice_'+k:np.stack(v)for k,v in actions.items()}}
def root_predictions(mode,tag):
    if mode in PHYS:return [dict(y=base.physical(tag)[mode])],[]
    rows=[];locks=[]
    for spec in items(mode):
        r=pred.forecast(spec,tag)
        lock=read(pred.calibrator(spec))
        assert lock['source']==pred.sign() and lock['model']==tr.receipt(spec)['sha']
        rows.append(r);locks.append(lock['locks'])
    assert len(rows)==(3 if mode in q.PRIMARY else 1)
    return rows,locks
def inputs(mode):return [co.sha(pred.signed(spec))for spec in items(mode)]
def rec_file(mode):return D/'scores'/(mode+'.json')
def raw_file(mode,tag):return D/'scores'/(mode+'_'+tag+'.npz')
def validate(mode):
    r=read(rec_file(mode))
    assert r['code']==sign()and r['sources']==inputs(mode)
    assert all(co.sha(raw_file(mode,k))==v['sha']for k,v in r['roots'].items())
    return r
def run_method(mode):
    if rec_file(mode).exists():validate(mode);return
    for spec in items(mode):pred.cert(spec)
    rows={}
    for tag in ('check',*TEST):
        x=d.read(tag,['truth','plans'])
        forecasts,locks=root_predictions(mode,tag)
        stats,raw=calculate(mode,tag,x['truth'],x['plans'],forecasts,locks)
        stats['parents']=len(x['truth'])//2
        if mode not in PHYS:
            # Forecast before assimilation. Labels used only to compute metrics.
            y=d.read(tag,['history'])['history'][:,48:].astype(float)
            stats['one_step']={str(j):float(np.mean([np.sqrt(np.mean((f['one'][...,j]-y[...,j])**2,1)).mean()for f in forecasts]))for j in (0,1,2,3,4,5)}
            for name in ('cause',):
                raw[name]=np.stack([expit(f[name]).astype('f')for f in forecasts])
        f=raw_file(mode,tag)
        co.save(f,**raw);stats['sha']=co.sha(f)
        rows[tag]=stats
    co.write(rec_file(mode),dict(code=sign(),method=mode,sources=inputs(mode),roots=rows))
    print('METHOD',mode,time.strftime('%F %T'),flush=True)
def arr(method,tag,fields):
    with np.load(raw_file(method,tag))as f:return {k:f[k]for k in fields}
def comparisons():
    motion={};risk={}
    for tag in TEST:
        if tag!='exact':
            for case,field,at in cases(tag):
                z=arr('abc',tag,[case])[case]
                for k in (*PHYS,'gru',*(['zero']if tag in REST else [])):
                    control=arr('abc'if k=='zero'else k,tag,[k if k=='zero'else case])
                    motion[f'{tag}_{case}_{k}']=diff(next(iter(control.values()))-z,72)
        x=arr('abc',tag,['8_learn10_bad','8_learn10_gain','8_wave10_bad','8_wave10_gain'])
        y=arr('gru',tag,['8_learn10_bad','8_learn10_gain'])
        for k,v,field in [('wave',x,'wave10'),('gru',y,'learn10')]:
            risk[tag+'_'+k+'_bad']=diff(v['8_'+field+'_bad']-x['8_learn10_bad'],52)
            risk[tag+'_'+k+'_gain']=diff(x['8_learn10_gain']-v['8_'+field+'_gain'],52)
    assert len(motion)==72 and len(risk)==52
    fixed=read(rec_file('fixed'))['roots']['exact']['motion']['average'][2]
    abc=read(rec_file('abc'))['roots']['exact']['motion']['average'][2]
    locked=read(rec_file('abc'))['roots']['check']['decision']['8']['locked']
    return dict(motion=motion,risk=risk,motion_positive=sum(v['lower']>0 for v in motion.values()),
         risk_positive=sum(v['lower']>0 for v in risk.values()),matched=abc<=fixed*1.05,check=locked)
def initial():
    out=R/'early.json'
    result=comparisons()
    co.write(out,dict(source=sign(),results=result,rows={k:co.sha(rec_file(k))for k in (*PHYS,'abc','gru')}))
    print('PRIMARY',result['motion_positive'],result['risk_positive'],result['matched'],result['check']['all_seeds_check'],flush=True)
def ready(mode):return all(pred.signed(k).exists()for k in items(mode))
def main(follow=False):
    co.verify();(D/'scores').mkdir(exist_ok=True)
    with (D/'state'/'score.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=list(NAMES);first=False
        while tasks:
            available=[k for k in tasks if ready(k)]
            if not available:
                if not follow or (D/'state'/'forecast.json').exists():raise RuntimeError(tasks)
                if sp.run(['tmux','has-session','-t','as-p1sforecast'],capture_output=True).returncode and not (D/'state'/'forecast.json').exists():raise RuntimeError('Missing signed forecasts')
                time.sleep(8);continue
            for mode in available:
                run_method(mode);tasks.remove(mode)
                if not first and not set(tasks)&set((*PHYS,'abc','gru')):
                    initial();first=True
        for mode in NAMES:validate(mode)
        assert comparisons()==read(R/'early.json')['results']
        co.write(D/'state'/'scored.json',dict(code=sign(),files={k:co.sha(rec_file(k))for k in NAMES}))
        print('SCORED',len(NAMES),flush=True)
if __name__=='__main__':main('follow'in sys.argv)
