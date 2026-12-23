"""P1T scoring after signature lock. Preserve development failures. Separate the unchanged-controls test."""
import time,sys,os,json,fcntl,subprocess as sp
from pathlib import Path
import numpy as np
from scipy.special import expit
import p1t_predict as p
import p1s_score as s
from p1t_predict import q,d,D,co,feat,strict,C,tr,fit,read,SCALE,TEST
from p1t_data import STRESS
OLD=('fixed','map','soft')
NEW=('anchor','selected','pooled')
PHYS=(*OLD,*NEW)
ALL=(*PHYS,*p.LEGACY,*q.PRIMARY,*q.DIAG)
BASE=(*PHYS,'joint','gru')
R=D/'reports'
def source():return [co.sha(__file__),*s.sign(),*p.sign()]
def alias(k):
    if k=='rest99':return 'rest92'
    if k in STRESS:return 'joint'
    return k
def members(mode):return [spec for spec in p.jobs()if spec[0]==mode]
def signed(mode):return D/'scores'/(mode+'.json')
def file(mode,tag):return D/'scores'/(mode+'_'+tag+'.npz')
def origin(mode):
    if mode in OLD:return [co.sha(D/'state'/'reference.json')]
    if mode in NEW:return [co.sha(D/'state'/'pack.json')]
    return [co.sha(p.receipt(k))for k in members(mode)]
def validate(mode):
    z=read(signed(mode))
    assert z['code']==source()and z['inputs']==origin(mode)and z['method']==mode
    assert set(z['roots'])==set(p.TAGS[1:])
    assert all(co.sha(file(mode,k))==v['sha']for k,v in z['roots'].items())
    return z
def physical_selection(a):
    # Always select the time axis explicitly. Combining multiple advanced indices could
    # move the three cutoffs ahead of the batch and break parent alignment.
    mass=np.take(a['supports'][...,16],np.asarray(feat.OFFSETS)-1,axis=1)
    n=len(a['branch'])
    assert mass.shape==(n,3,8)
    np.testing.assert_allclose(mass.sum(-1),1.,atol=2e-6)
    views=a['branch'][...,1:].reshape(n,3,8,10,8,6)
    ix=mass.argmax(-1)
    sharp=np.take_along_axis(views,ix[:,:,None,None,None,None],axis=4)[...,0,:]
    pooled=np.einsum('ncatus,ncu->ncats',views,mass,optimize=False)
    for i in (0,n-1):
        for j,at in enumerate(feat.OFFSETS):
            row=a['supports'][i,at-1,:,16]
            np.testing.assert_array_equal(sharp[i,j],views[i,j,:,:,row.argmax()])
            np.testing.assert_allclose(pooled[i,j],(views[i,j]*row[:,None]).sum(-2),rtol=2e-6,atol=2e-6)
    return dict(anchor=views[...,0,:]*SCALE,selected=sharp*SCALE,pooled=pooled*SCALE)
def get(mode,tag):
    if mode in OLD:
        b=fit.reference(tag)
        if mode=='map':y=b['hard']
        else:y=(b['plan'][...,1:7]if mode=='fixed'else b['plan'][...,7:13])*SCALE
        return [dict(y=y)],[]
    if mode in NEW:
        a=d.get('features',tag,feat.signature(tag),['supports','branch'])
        return [dict(y=physical_selection(a)[mode])],[]
    rows=[];locks=[]
    for spec in members(mode):
        y=p.forecast(spec,tag)
        y['risk']=y.pop('r')
        rows.append(y);locks.append(read(p.locked(spec))['gates'])
    return rows,locks
def warning(truth,forecasts):
    # Evaluate sampled shaft and current peaks. No inference of inter-sample maxima.
    metrics={}
    for j,k in enumerate(('shaft','current'),4):
        y=truth[:,2,:,:,j].astype(float)
        peak=abs(y).max(-1)
        when=abs(y).argmax(-1)
        rises=peak[:,1:]-peak[:,:1]
        stats=[]
        for sample in forecasts:
            p=sample['y'][:,2,:,:,j].astype(float)
            estimate=abs(p).max(-1)
            detected=abs(p).argmax(-1)
            pred=estimate[:,1:]-estimate[:,:1]
            miss=(rises>1e-7)&(pred<=1e-7)
            happens=rises>1e-7
            stats.append(dict(error=float(abs(estimate-peak).mean()),under=float(np.maximum(peak-estimate,0.).mean()),
              late=float((abs(when-detected)>1).mean()),delay_ms=float((abs(when-detected)*20.).mean()),
              missed=int(miss.sum()),events=int(happens.sum()),pairs=int(len(y)//2),exposures=int(miss.size),
              conditional=float(miss.sum()/max(1,happens.sum()))))
        metrics[k]=stats
    return metrics
def strict_result(values,locks,truth,plans):
    z={}
    for k in (4,8):
        gold=truth[:,2,:k];u=plans[:,2,:k];delta=C.signal(gold)
        rows={};output={}
        for a,lock in zip(values,locks):
            scores=strict.score(a['y'][:,2,:k],a['risk'][:,2,:k,:12],u)
            choice=strict.assign(scores,lock[str(k)]['strict'])
            for policy in ('joint_1','joint_4','joint_20','unpaired_1','event_1','learn_1'):
                rows.setdefault(policy,[]).append(strict.summary(delta,choice[policy]))
                if policy=='joint_1':output.setdefault(k,[]).append(choice[policy].astype('i1'))
        z[str(k)]={rule:dict(mean={key:np.mean([v[key]for v in entries],0).tolist()for key in (
                'gain','change','bad','harm','bad_parents','changed_parents','failure_rate','burden')},
               goal=bool(all(e['goal']for e in entries)),runs=entries if rule=='joint_1'else [])for rule,entries in rows.items()}
        z[str(k)]['action']=np.stack(output[k])
    return z
def history(tag,rows,raw):
    h=d.read(tag,['history','params'])
    actual=h['history'][:,48:].astype(float)
    metrics={}
    for name,j,scale in [('motor_mrad',0,1000.),('load_mrad',3,1000.),('current_A',5,1.),('shaft_Nm',4,1.)]:
        metrics[name]=float(np.mean([np.sqrt(np.mean((a['one'][...,j]-actual[...,j])**2,1))*scale for a in rows]))
    logits=np.stack([x['cause']for x in rows])
    if logits.shape[2]==14:
        label=d.labels(h['params'])[:,7::8]
        pi=expit(logits)
        metrics['prior']=False
        metrics['mean_write']=np.mean([a['write'].mean((0,1))for a in rows],0).tolist()
        metrics['mean_weights']=np.mean([a['probability'].mean((0,1))for a in rows],0).tolist()
        raw['write']=np.mean([a['write']for a in rows],0).astype('f')
    else:
        label=d.labels(h['params'])[:,6::8,:3];pi=expit(logits[:,:,7::8])
        metrics['prior']=True
    raw['probability']=pi.mean(0).astype('f')
    raw['label']=label
    metrics['raw_brier']=np.mean((pi-label[None])**2,(0,1,2)).tolist()
    metrics['positive_final']=np.mean(pi.mean(0)[:,-1]>.5,0).tolist()
    return metrics
def paired_budget(mode,values,plans,truth,raw,record):
    # Only for the impossible-to-distinguish negative control. Taking an odd number of histories
    # can otherwise split a tie within a parent. Rank the 1024 distinct visible inputs directly.
    record['split_ties_in_unpaired_ranking']={}
    np.testing.assert_array_equal(plans[::2],plans[1::2])
    for width in (4,8):
        chosen={};rows=[];z=C.signal(truth[:,2,:width])
        for i,r in enumerate(values):
            result={}
            for rule in (('wave',)if mode in PHYS else C.RULES):
                risk=None if mode in PHYS else r['risk'][:,2,:width]
                ix,score=C.scores(r['y'][:,2,:width],risk,plans[:,2,:width],rule)
                np.testing.assert_array_equal(ix[::2],ix[1::2])
                np.testing.assert_array_equal(score[::2],score[1::2])
                for rate in C.RATES:
                    name=rule+str(rate)
                    a=C.select(ix[::2],score[::2],rate).repeat(2)
                    result[name]=C.outcome(z,a)
                    chosen.setdefault(name,[]).append(a.astype('i1'))
            rows.append(result)
        updates,fields=C.reduce(rows)
        record['decision'][str(width)].update(updates)
        for k,v in fields.items():raw[str(width)+'_'+k]=v
        for k,v in chosen.items():
            name='choice_'+str(width)+'_'+k
            old=raw[name]
            record['split_ties_in_unpaired_ranking'][name]=int((old[:,::2]!=old[:,1::2]).sum())
            raw[name]=np.stack(v)
def calculate(mode,tag,values,locks):
    a=d.read(tag,['truth','plans'])
    truth=a['truth'];plans=a['plans']
    nominal=[{w:v['original']for w,v in item.items()}for item in locks]
    record,raw=s.calculate('fixed'if mode in PHYS else mode,alias(tag),truth,plans,values,nominal)
    record['parents']=len(truth)//2
    record['peak']=warning(truth,values)
    if mode not in PHYS:
        z=strict_result(values,locks,truth,plans)
        for k in ('4','8'):raw['strict_'+k]=z[k].pop('action')
        record['strict']=z
        record['history']=history(tag,values,raw)
    if tag=='unseen':
        paired_budget(mode,values,plans,truth,raw,record)
        for key,u in raw.items():
            if key.startswith(('choice_','strict_')):np.testing.assert_array_equal(u[:,::2],u[:,1::2])
        for a in values:np.testing.assert_array_equal(a['y'][::2],a['y'][1::2])
        b=s.effect(truth);lower=s.rms(b[1::2]-b[::2])[:,-1]*.5
        raw['unseen_bound']=lower
        assert (np.asarray(record['motion']['average'])[-1]+1e-6)>=lower.mean()
        record['unseen']={'half_pair_distance':float(lower.mean()),'parents':len(lower)}
    return record,raw
def one(mode):
    if signed(mode).exists():validate(mode);return
    for spec in members(mode):p.certify(spec)
    rows={}
    for k in p.TAGS[1:]:
        data,locks=get(mode,k)
        row,raw=calculate(mode,k,data,locks)
        f=file(mode,k);co.save(f,**raw)
        row['sha']=co.sha(f);rows[k]=row
    co.write(signed(mode),dict(method=mode,inputs=origin(mode),code=source(),roots=rows))
    print('SCORED',mode,time.strftime('%T'),flush=True)
def fetch(mode,k,*keys):
    with np.load(file(mode,k),allow_pickle=False)as a:return {key:a[key]for key in keys}
def col(mode,k,name):return fetch(mode,k,name)[name]
def primary():
    groups={'old':{},'strong':{},'decision':{},'extra':{}}
    for tag in TEST:
        if tag not in STRESS and tag!='exact':
            for case,_,_ in s.cases(tag):
                z=col('joint',tag,case)
                for name,models,count in [('old',(*OLD,'gru',*(['zero']if tag in s.REST else [])),72),('strong',NEW,51)]:
                    for opponent in models:
                        base=col('joint',tag,'zero')if opponent=='zero'else col(opponent,tag,case)
                        groups[name]['_'.join([tag,case,opponent])]=s.diff(base-z,count)
        if tag not in STRESS:
            for opponent,kind in (('joint','wave10'),('gru','learn10')):
                for field,sgn in (('bad',1),('gain',-1)):
                    x=col('joint',tag,'8_learn10_'+field)
                    y=col(opponent,tag,'8_'+kind+'_'+field)
                    groups['decision']['_'.join([tag,'wave'if opponent=='joint'else 'gru',field])]=s.diff((y-x)*sgn,52)
        if tag in STRESS and tag!='unseen':
            case=s.cases(alias(tag))[-1][0]
            z=col('joint',tag,case)
            for opponent in (*OLD,*NEW,'gru',*(['zero']if tag=='rest99'else [])):
                base=col('joint',tag,'zero')if opponent=='zero'else col(opponent,tag,case)
                groups['extra'][tag+'_'+opponent]=s.diff(base-z,50)
    assert [len(g)for g in groups.values()]==[72,51,52,50]
    ref=read(signed('fixed'))['roots']['exact']['motion']['average'][2]
    main=read(signed('joint'))['roots']
    ratio=main['exact']['motion']['average'][2]/ref
    check=main['check']
    return dict(comparisons=groups,positive={k:sum(z['lower']>0 for z in rows.values())for k,rows in groups.items()},
         exact_ratio=ratio,matched=ratio<=1.05,original_gate=check['decision']['8']['locked']['all_seeds_check'],
         strict_gate=check['strict']['8']['joint_1']['goal'],unseen=main['unseen'])
def ready(mode):
    if mode in OLD:return (D/'state'/'reference.json').exists()
    if mode in NEW:return (D/'state'/'pack.json').exists()
    return all(p.receipt(spec).exists()for spec in members(mode))
def main(follow):
    co.verify()
    with (D/'state'/'score.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=list(ALL);first=False
        while left:
            available=[k for k in left if ready(k)]
            if not available:
                if not follow or (sp.run(['tmux','has-session','-t','=as-p1tforecast'],capture_output=True).returncode and not (D/'state'/'forecasts.json').exists()) or (D/'state'/'forecasts.json').exists()and any(not ready(k)for k in left):raise RuntimeError(left)
                time.sleep(10);continue
            for k in available:
                one(k);left.remove(k)
                if not first and not set(left)&set(BASE):
                    values=primary()
                    co.write(R/'first.json',dict(source=source(),entries={k:co.sha(signed(k))for k in BASE},results=values))
                    print('PRIMARY',values['positive'],values['matched'],values['strict_gate'],flush=True);first=True
        for name in ALL:validate(name)
        assert primary()==read(R/'first.json')['results']
        co.write(D/'state'/'scored.json',dict(source=source(),methods={k:co.sha(signed(k))for k in ALL}))
if __name__=='__main__':main('follow'in sys.argv)
