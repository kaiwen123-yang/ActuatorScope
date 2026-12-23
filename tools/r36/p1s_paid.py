"""Read only frozen two-stage choices to compare total benefit, information and effort on each parent."""
import time,subprocess as sp,json,sys,fcntl
import numpy as np
from scipy.stats import t
import p1s_active as z
from p1s_active import R,raw,pred,co,C,q,read,TEST,G,N,MODELS,ROUTES,SCHEDULE,tr
def sign():return [co.sha(__file__),*z.sign()]
def receipt(s):return R/'state'/(tr.key(s)+'.json')
def validate(s):
    h=read(receipt(s))
    assert h['source']==z.sign()and h['model']==pred.cert(s)['weight']
    for tag in raw.ROOTS:
        assert h['verified'][tag]==[co.sha(z.receipt(k,s,tag))for k in ('decision','post')]
def predictions(s,tag):
    before=raw.load('decision',z.uid(s,tag),z.version(s,tag))
    after=raw.load('post',z.uid(s,tag),z.deps(s,tag))
    return before,after
def signed_inputs(s,tag):
    return all(z.receipt(role,s,tag).is_file()for role in ('decision','post'))
def quantities(tag):
    a=raw.load('label',tag,raw.source())
    u=a['prefix'];v=a['future']
    # Every physical row is evaluated once, independently of model and seed.
    Q=np.stack([z.quantities(u,v[:,:,:,k])for k in range(8)],3)
    assert Q.shape==(len(u),N,G,8,10)
    return Q,v[...,3]
def selected(Q,sched,post):
    n=len(sched);i=np.arange(n);j=np.arange(G)
    actions=post[i,sched]
    return Q[i[:,None],sched[:,None],j[None],actions],actions
def monitor(q,base):
    d=q-base
    violation=(d[...,2:]>1.e-7).any(-1)
    return dict(gain=-d[...,0],final_gain=-d[...,1],burden=d[...,2:],violation=violation,
                harm=d[...,0]>1.e-7,win=(d[...,0]<-.01)&~violation)
def measure(q,act,sched,base,wait):
    x=monitor(q,base);y=monitor(q,wait)
    return dict(**x,vs_wait=y['gain'],wait_risk=y['violation'],wait_burden=y['burden'],
        final_vs_wait=y['final_gain'],cost=q[...,0],terminal=q[...,1],probe=sched>0,
        task=act!=0,choice=act,selected=sched,parent_breach=x['violation'].any(1),
        parent_wait_breach=y['violation'].any(1))
def support(Q):
    base=Q[:,0,:,0]
    eligible=(Q[...,2:]<=base[:,None,:,None,2:]+1.e-7).all(-1)
    gain=base[:,None,:,None,0]-Q[...,0]
    oracle=np.where(eligible,gain,-np.inf).max(3)
    # One first decision for all hidden states. Oracle terminal choice may adapt within that schedule.
    joint=oracle.min(2)>.01
    feasible=np.isfinite(oracle).all(2)
    bind=np.where(feasible,oracle.mean(2),-np.inf)
    return dict(parents=len(Q),wait_mean=float(oracle[:,0].mean()),
        active_mean=float(bind.max(1).mean()),eligible_probe=int(feasible[:,1:].any(-1).sum()),
        all_five_improve=int(joint[:,1:].any(-1).sum()),
        active_advantage=int((bind[:,1:].max(1)>bind[:,0]+.01).sum()),
        any_improve=(oracle>.01).mean((0,2)).tolist())
def paired(values,number=12):
    x=np.asarray(values)
    assert x.ndim==1
    n=len(x);se=x.std(ddof=1)/np.sqrt(n)
    return dict(n=n,delta=float(x.mean()),lower=float(x.mean()+t.ppf(.025/number,n-1)*se),
       positive=int((x>1e-7).sum()),negative=int((x< -1e-7).sum()),worst=float(x.min()))
def avg(s):
    return np.mean(s,0)
def report(rows):
    # Preserve tail events inside individual variants; do not threshold a mean across seeds.
    out={}
    for k in ('gain','final_gain','burden','violation','harm','win','vs_wait','wait_risk','wait_burden',
               'final_vs_wait','cost','terminal','probe','task','parent_breach','parent_wait_breach'):
        v=np.stack([row[k]for row in rows])
        out[k]=v.mean((0,1,2)if v.ndim>=3 else (0,1)).tolist()
        if k in ('wait_burden','burden'):out['worst_'+k]=v.max((0,1,2)).tolist()
        if k in ('gain','vs_wait'):
            out['minimum_'+k]=float(v.min());out['mechanism_'+k]=v.mean((0,1)).tolist()
    out['choices']=np.bincount(np.concatenate([row['selected']for row in rows]),minlength=N).tolist()
    return out
def one_seed(a,b,tag,Q,angles,route,refs):
    n=len(Q);ids=np.arange(n)
    zero=np.zeros(n,int)
    waitact=b[route+'_read']
    sched=a[route+'_joint']
    wait=selected(Q,zero,waitact)[0]
    base=Q[:,0,:,0]
    entries={'joint':(sched,'read'),'mask':(sched,'masked'),'blind':(sched,'blind'),
          'wait':(zero,'read'),'wait_mask':(zero,'masked'),'wait_blind':(zero,'blind'),
          'net':(a[route+'_net'],'read'),'info':(a['info_choice'],'read'),
          'sensor':(a['sensor_choice'],'read'),'mix':(np.roll(sched,n//2+7),'read')}
    for i,name in enumerate(SCHEDULE[1:],1):entries[name]=(np.full(n,i),'read')
    for name,front in refs.items():entries['first_'+name]=(front[route+'_joint'],'read')
    response={}
    for name,(p,mode)in entries.items():
        q,act=selected(Q,p,b[route+'_'+mode])
        response[name]=measure(q,act,p,base,wait)
    np.testing.assert_array_equal(response['blind']['choice'],np.repeat(response['blind']['choice'][:,:1],G,1))
    # Difference between the original four planned actions: no oracle choices.
    idx=np.stack([sched,zero],1)
    error={}
    for method in ('read','masked'):
        delta=b[method+'_angles'].astype(float)-angles
        d=1000*(delta[:,:,:,1:4]-delta[:,:,:,:1])
        rms=np.sqrt((d*d).mean((-1,-2)))
        for k,name in enumerate(('joint','wait')):
            error[name+'_'+method]=rms[ids,idx[:,k]]
    return response,error
def analyze(tag,modes):
    Q,angles=quantities(tag)
    all_sets={k:[predictions(q.spec(k,j),tag)for j in tr.SEEDS]for k in modes}
    r={'space':support(Q),'routes':{}}
    for route in ROUTES:
        stats={};parent={}
        for k,pairs in all_sets.items():
            rows=[];motion=[]
            for i,(a,b)in enumerate(pairs):
                refs={name:all_sets[name][i][0]for name in ('abc','gru')if k!=name}
                item,e=one_seed(a,b,tag,Q,angles,route,refs)
                rows.append(item);motion.append(e)
            stats[k]={key:report([v[key]for v in rows])for key in rows[0]}
            # Count changes induced by reading at fixed schedule and fixed restart.
            for nom,mask in (('joint','mask'),('wait','wait_mask')):
                stats[k][nom]['action_changed_by_read']=float(np.mean([row[nom]['choice']!=row[mask]['choice']for row in rows]))
                stats[k][nom]['same_action_read']=float(np.mean([row[mask]['cost']-row[nom]['cost']for row in rows]))
            stats[k]['prediction']={key:avg([x[key]for x in motion]).mean(0).tolist()for key in motion[0]}
            parent[k]={name:avg([v[name]['cost']for v in rows]).mean(-1)for name in rows[0]}
        a=parent['abc'];g=parent['gru']
        read_effect=a['mask']-a['joint']
        tests=dict(vs_wait=paired(a['wait']-a['joint']),vs_mask=paired(read_effect),
            information_increment=paired(read_effect-(a['wait_mask']-a['wait'])),
            vs_gru=paired(g['joint']-a['joint']))
        crosses=dict(second_stage_abc_first=paired(g['first_abc']-a['joint']),
                     second_stage_gru_first=paired(g['joint']-a['first_gru']),
                     first_stage_abc_second=paired(a['first_gru']-a['joint']),
                     first_stage_gru_second=paired(g['joint']-g['first_abc']),
                     dose=paired(a['mix']-a['joint']))
        r['routes'][route]=dict(results=stats,tests=tests,cross=crosses)
    return r
def publish(modes,f,follow):
    local=[s for s in z.specs()if s[0]in modes]
    while not all(receipt(s).exists()for s in local):
        if not follow or (sp.run(['tmux','has-session','-t','as-p1sactive'],capture_output=True).returncode and not all(receipt(s).exists()for s in local)):
            raise RuntimeError('Waiting for two-stage actions')
        time.sleep(9)
    for s in local:validate(s)
    rows={tag:analyze(tag,modes)for tag in TEST}
    tests=[q for a in rows.values()for q in a['routes']['locked']['tests'].values()]
    assert len(tests)==12
    good=sum(v['lower']>0 for v in tests)
    co.write(R/'reports'/f,dict(code=sign(),positive=good,groups=rows,
       models={tr.key(s):co.sha(receipt(s))for s in local},labels={k:co.sha(R/'label'/(k+'.npz'))for k in TEST}))
    print('PAID',f,len(local),good,len(tests),time.strftime('%T'),flush=True)
def main():
    co.verify()
    with (R/'state'/'scoring.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for modes,path in [(MODELS[:2],'first.json'),(MODELS,'full.json')]:publish(modes,path,'follow'in sys.argv)
        a,b=(read(R/'reports'/k)for k in ('first.json','full.json'))
        for tag in TEST:
            for route in ROUTES:
                u,v=(r['groups'][tag]['routes'][route]for r in (a,b))
                for key in ('tests','cross'):assert u[key]==v[key]
                for method in MODELS[:2]:assert u['results'][method]==v['results'][method]
        co.write(R/'state'/'scored.json',dict(source=sign(),results=co.sha(R/'reports'/'full.json')))
if __name__=='__main__':main()
