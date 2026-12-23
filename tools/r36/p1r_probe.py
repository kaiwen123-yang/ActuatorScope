"""A x B x C. Information experiment on precomputed twin forks, not closed-loop qualification."""
import json,time,sys,fcntl
import numpy as np,torch as t
import p1r_score as s
from p1r_score import q,tr,C,A,d,D,SCALE,co
from scipy.stats import t as student
H=112-d.START
METHODS=('joint','gru','nopair')
POLICIES=('wait','fixed','matched','active','masked','blindpulse','blindwait')
def signature():return [co.sha(__file__),*s.sign()]
def evidence_views():
    # These arrays contain no teacher trajectories. Future measured history outside H is not used.
    f=d.load('probe',['rx','commands','plans','probe','probe_rx'])
    b=A.world.load('probe')
    u=f['commands'][:,d.START:112];rx=f['rx'][:,d.START:112]
    h=b['h'][:,:,1:H+1].transpose(0,2,1,3)
    cost=A.evidence(rx,h)
    x,o,weights=A.log_tape(u,rx,h,b['j'],cost)
    m=weights[:,-1];pulses=f['probe']
    future=np.broadcast_to(f['plans'][:,None,1],(len(u),3,4,10)).copy()
    events=b['events'].transpose(0,2,3,1,4)
    suffix=b['suffix'].transpose(0,2,3,4,1,5)
    before=A.features(pulses,events,m[:,None,None],b['j'])
    plans=A.features(future,suffix,m[:,None,None,None],b['j'])
    return dict(context=b['context'],x=x,o=o,cost=cost[:,-1],mass=m,events=events,suffix=suffix,
                commands=pulses,plans=future,j=b['j'],before=before,prior=plans,packets=f['probe_rx'])
def decide(mass,events,suffix,pred):
    # Only predictions before probing. Translate all world responses by the same learned increment.
    worlds=suffix[:,0].transpose(0,3,1,2,4).astype(float)
    center=np.sum(mass[:,:,None,None,None]*worlds,axis=1)
    merits=C.load_cost(worlds+(pred-center)[:,None])
    winner=merits.argmin(-1)
    # Pair mass is nonzero only when two physical explanations imply different preferred actions.
    p=mass[:,:,None]*mass[:,None,:]
    disagree=p*(winner[:,:,None]!=winner[:,None,:])
    ambiguity=disagree.sum((1,2))
    # Loss incurred if the other world's action were used in this world.
    regret=np.take_along_axis(merits,winner[:,None,:],axis=-1)-merits.min(-1,keepdims=True)
    value=disagree*(regret+regret.transpose(0,2,1))
    sensor=(events[...,:3]/A.SENSOR).transpose(0,1,3,2,4).reshape(len(mass),3,8,12)
    norm=(sensor**2).mean(-1)
    dist=np.maximum(norm[:,:,:,None]+norm[:,:,None,:]-2*(sensor@sensor.transpose(0,1,3,2))/12,0.)
    utility=(value[:,None]*np.log1p(dist)).sum((-2,-1))
    # The time cost is four ticks in every arm. Waiting is always available.
    choice=utility.argmax(1)
    choice=np.where((ambiguity>=.02)&(utility.max(1)>utility[:,0]+1.e-7),choice,0)
    return choice,ambiguity,utility
def make_after(a):
    n=len(a['x']);results=[]
    # Collect the three potential continuations separately. A policy is allowed to read only its own.
    for j in range(3):
        ev=a['events'][:,j];measure=a['packets'][:,j]
        new=A.evidence(measure,ev,a['cost'])
        x,o,m=A.log_tape(a['commands'][:,j],measure,ev,a['j'],new)
        suffix=A.features(a['plans'][:,j],a['suffix'][:,j],m[:,-1,None,None,:],a['j'])
        np.testing.assert_allclose(x[:,0],a['before'][:,j,0],rtol=1e-6,atol=2e-6)
        results.append((x,o,suffix,m[:,-1]))
    return tuple(np.stack(w,1)for w in zip(*results))
def join(prefix,y):
    return np.concatenate([np.broadcast_to(prefix[:,None],(len(y),y.shape[1],prefix.shape[1],6)),y],2)
def open_physics(a):
    return a['prior'][:,0,:,:,1:7]*SCALE
def convert(v):return t.from_numpy(np.ascontiguousarray(v)).cuda()
@t.inference_mode()
def prior(m,a):
    if m is None:return None,open_physics(a)
    state=m.scan(m.initial(convert(a['context'])),convert(a['x']),convert(a['o']))[0]
    after=m.scan(state,convert(a['before'][:,0]))[0]
    pred=m.forecast(after,convert(a['prior'][:,0])).cpu().numpy()*SCALE
    return state,pred
@t.inference_mode()
def suffix(m,state,inputs,observe):
    x,o,plan=inputs
    if m is None:body=x[...,1:7]*SCALE;pred=plan[...,1:7]*SCALE
    else:
        branch,seq,_=m.scan(state,convert(x),convert(o)if observe else None)
        body=seq.cpu().numpy()*SCALE
        pred=m.forecast(branch,convert(plan)).cpu().numpy()*SCALE
    return join(body,pred)
def infer(m,a,post,offset=0):
    n=len(a['x'])
    state,pred=prior(m,a)
    idx,amb,scores=decide(a['mass'],a['events'],a['suffix'],pred)
    # The random sign is independent of the initial trajectory, model, evidence and labels.
    random=np.repeat(np.random.default_rng([398777,offset]).integers(1,3,n//2),2)
    actions=dict(active=idx,masked=idx,wait=np.zeros(n,int),fixed=random,blindpulse=random,blindwait=np.zeros(n,int),matched=np.where(idx>0,random,0))
    record={'ambiguity':amb,'utility':scores}
    for k,j in actions.items():
        observe=k not in ('masked','blindpulse','blindwait')
        if not observe:
            chosen=C.pick(a['before'],j),None,C.pick(a['prior'],j)
            mass=a['mass']
        else:
            x,o,v,mass=[C.pick(z,j)for z in post]
            chosen=x,o,v
        trajectories=suffix(m,state,chosen,observe)
        assert np.isfinite(trajectories).all()
        np.testing.assert_allclose(trajectories[:,1,:6],trajectories[:,3,:6],rtol=.0002,atol=.0002)
        record[k+'_probe']=j
        record[k+'_open']=C.choose(trajectories,False)
        record[k+'_guard']=C.choose(trajectories,True)
        record[k+'_entropy']=-(mass*np.log(mass+1.e-12)).sum(-1)
        record[k+'_forecast']=trajectories[:,:,4:,:]
    np.testing.assert_array_equal(record['active_probe'],record['masked_probe'])
    assert np.array_equal(record['matched_probe']>0,record['active_probe']>0)
    return record
def policies(records,truth):
    raw={}
    for mode in ('open','guard'):
        for k in POLICIES:
            probe=records[k+'_probe'];plan=records[k+'_'+mode]
            y=join(C.pick(truth['probe_label'],probe),C.pick(truth['probe_truth'],probe))
            scores=C.outcome(y,plan)
            scores.update(rate=(probe!=0).astype(float),entropy=records[k+'_entropy'],
                    cross_wait=(C.burden(C.pick(y,plan))>C.burden(np.concatenate(
                       [truth['probe_label'][:,0],truth['probe_truth'][:,0,0]],1))+1.e-7).any(1).astype(float),
                    effect=C.rms(C.effects(y[:,:,4:])-C.effects(records[k+'_forecast'])))
            for key,v in scores.items():raw[mode+'_'+k+'_'+key]=C.paired(v)
    return raw
def paired_summary(raw):
    # Active minus passive costs include changes in the physical trajectory.
    # Active vs masked uses the same probe, isolating information.
    out={};tests={}
    for mode in ('open','guard'):
        out[mode]={}
        for k in POLICIES:
            prefix=mode+'_'+k+'_'
            out[mode][k]={name[len(prefix):]:np.mean(v,axis=0).tolist()for name,v in raw.items()if name.startswith(prefix)}
        def get(k,measure):return raw[mode+'_'+k+'_'+measure]
        for alt in ('masked','wait','matched','fixed'):
            # Prefix and suffix are both charged in the full tracking metric.
            g=s.compare(get(alt,'full'),get('active','full'),8)
            g['task_gain']=float((get(alt,'tracking')-get('active','tracking')).mean())
            g['burden_delta']=(get('active','burden')-get(alt,'burden')).mean(0).tolist()
            g['all_nonincreasing']=all(x<=0 for x in g['burden_delta'])
            tests[mode+'_'+alt]=g
    checks={}
    for mode in ('open','guard'):
        for first,last in (('fixed','blindpulse'),('wait','blindwait')):
            checks[mode+'_'+first]=s.compare(raw[mode+'_'+last+'_full'],raw[mode+'_'+first+'_full'],4)
    return dict(policies=out,comparisons=tests,secondary=checks)
def run():
    tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    a=evidence_views()
    preds={};sources={}
    # Prediction stage never opens the physical future label channels.
    post=make_after(a)
    for mode in ('physical',*METHODS):
        rows=[];sources[mode]=[]
        for seed in ([None]if mode=='physical'else tr.SEEDS):
            m=None
            if seed is not None:
                spec=q.spec(mode,seed)
                m=tr.load(spec);sources[mode].append(tr.receipt(spec)['sha'])
            record={}
            for i in range(0,len(a['x']),256):
                narrow={k:v[i:i+256]for k,v in a.items()}
                # Use the same pairwise random directions across all methods.
                chunk=infer(m,narrow,[x[i:i+256]for x in post],i)
                for name,val in chunk.items():record.setdefault(name,[]).append(val)
            values={k:np.concatenate(v)for k,v in record.items()}
            rows.append(values)
        preds[mode]=rows
        print('POLICY',mode,flush=True)
    target=d.load('probe',['probe_truth','probe_label'])
    stats={};history={}
    for mode,rows in preds.items():
        terms=[policies(row,target)for row in rows]
        agg={k:np.mean([r[k]for r in terms],0)for k in terms[0]}
        stats[mode]=paired_summary(agg)
        out=D/'pred'/('policy_'+mode+'.npz')
        co.save(out,**{k:np.stack([v[k]for v in rows])for k in rows[0]})
        history[mode]=co.sha(out)
    f=D/'reports'/'probe.json'
    co.write(f,dict(source=signature(),scope='offline synthetic branches',n=1024,weights=sources,
        order=['task_current_peak','task_current_rms','task_shaft_peak','task_shaft_rms',
               'full_current_peak','full_current_rms','full_shaft_peak','full_shaft_rms'],
        stats=stats,archives=history))
    co.write(D/'state'/'probed.json',dict(code=signature(),sha=co.sha(f)))
    print('DONE probe',flush=True)
if __name__=='__main__':
    co.verify()
    with (D/'state'/'probe.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
