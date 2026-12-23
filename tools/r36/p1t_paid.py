"""Score equal-time sensing, matched passive restart, and crossed stages for the T generation."""
import os,time,json,sys,subprocess as sp,fcntl
import numpy as np
import p1t_active as a
from p1t_active import data,world,R,co,q,tr,read,phases,P,G
import p1s_paid as matched
def sign():return [co.sha(__file__),co.sha(matched.__file__),*a.sign()]
def rows(s,tag):
    rec=read(a.marker(s))
    assert rec['code']==a.sign()and rec['weight']==a.pred.certify(s)['weight']
    ref=a.identity(s,tag)
    assert [co.sha(data.path(name,ref))for name in ('decisions','actions')]==rec['files'][tag]
    return data.get('decisions',ref,a.before_sign(s,tag)),data.get('actions',ref,a.post_sign(s,tag))
def evaluate(Q,choice,post):
    k=np.arange(len(choice))
    b=post[k,choice]
    selected=Q[k[:,None],choice[:,None],np.arange(G)[None],b]
    return selected,b
def gold(tag):
    label=data.get('gold',tag)
    future=label['final'];history=label['history']
    Q=np.stack([phases.quantities(history,future[:,:,:,i])for i in range(8)],3)
    return Q,future[...,3]
def simulation(front,post,Q,y,route,paired):
    n=len(Q);first=front[route+'_probe'];wait=np.zeros(n,int)
    wait_resp=post[route+'_read']
    end=evaluate(Q,wait,wait_resp)[0]
    choices={'active':(first,'read'),'masked':(first,'skipped'),'blind':(first,'blind'),
        'wait':(wait,'read'),'wait_masked':(wait,'skipped'),'wait_blind':(wait,'blind'),
        'no_disagreement':(front[route+'_unrestricted'],'read'),'signal':(front['signal'],'read'),
        'shuffled':(np.roll(first,n//2+7),'read')}
    choices.update({name:(np.full(n,i),'read')for i,name in enumerate(data.PREFIXES[1:],1)})
    for key,v in paired.items():choices['first_'+key]=(v[route+'_probe'],'read')
    output={}
    for name,(selected,mode)in choices.items():
        z,c=evaluate(Q,selected,post[route+'_'+mode])
        output[name]=matched.measure(z,c,selected,Q[:,0,:,0],end)
    np.testing.assert_array_equal(output['blind']['choice'],np.repeat(output['blind']['choice'][:,:1],G,axis=1))
    error={}
    for name,mode in [('active','read'),('masked','skipped'),('wait','read'),('wait_masked','skipped')]:
        tag=choices[name][0];i=np.arange(len(tag))
        v=(post[mode+'_angles'][i,tag,:,:4].astype(float)-y[i,tag,:,:4])*1000.
        error[name]=np.sqrt(((v[:,:,1:]-v[:,:,:1])**2).mean((-1,-2)))
    return output,error
def analyze(tag,methods):
    Q,y=gold(tag)
    p=matched.support(Q)
    p['all_six_improve']=p.pop('all_five_improve')
    entries={k:[rows(q.spec(k,i),tag)for i in q.SEEDS]for k in methods}
    result=dict(bounds=p,policies={})
    for r in a.ROUTES:
        stats={};cost={}
        for k,sets in entries.items():
            outputs=[];forecasts=[]
            for i,(f,z)in enumerate(sets):
                overlap={name:entries[name][i][0]for name in ('joint','gru')if name!=k}
                data0,err=simulation(f,z,Q,y,r,overlap)
                outputs.append(data0);forecasts.append(err)
            cost[k]={name:np.mean([v[name]['cost']for v in outputs],axis=(0,2))for name in outputs[0]}
            stats[k]={name:matched.report([o[name]for o in outputs])for name in outputs[0]}
            for name,mask in (('active','masked'),('wait','wait_masked')):
                changed=np.mean([o[name]['choice']!=o[mask]['choice']for o in outputs])
                stats[k][name]['action_revised']=float(changed)
            stats[k]['motion']={name:np.mean([v[name]for v in forecasts],axis=(0,1)).tolist()for name in forecasts[0]}
        j=cost['joint'];b=cost['gru'];observed=j['masked']-j['active']
        effects=dict(vs_wait=matched.paired(j['wait']-j['active']),vs_mask=matched.paired(observed),
           difference=matched.paired(observed+j['wait']-j['wait_masked']),vs_gru=matched.paired(b['active']-j['active']))
        cross=dict(first_shared_joint=matched.paired(b['first_joint']-j['active']),
          first_shared_gru=matched.paired(b['active']-j['first_gru']),
          second_shared_joint=matched.paired(j['first_gru']-j['active']),
          second_shared_gru=matched.paired(b['active']-b['first_joint']),
          same_dose=matched.paired(j['shuffled']-j['active']))
        result['policies'][r]=dict(results=stats,effects=effects,cross=cross)
    return result
def stage(methods,file,follow):
    jobs=[s for s in a.specs()if s[0]in methods]
    while not all(a.marker(s).exists()for s in jobs):
        if not follow or (sp.run(['tmux','has-session','-t','=as-p1tactive'],capture_output=True).returncode and not all(a.marker(s).exists()for s in jobs)):
            raise RuntimeError('missing probe decisions')
        time.sleep(14)
    results={k:analyze(k,methods)for k in data.TEST}
    comparisons=[v for row in results.values()for v in row['policies']['strict']['effects'].values()]
    assert len(comparisons)==12
    positive=sum(v['lower']>0 for v in comparisons)
    co.write(R/'reports'/file,dict(source=sign(),positive=positive,results=results,
          models={tr.key(s):co.sha(a.marker(s))for s in jobs},labels={k:co.sha(data.path('gold',k))for k in data.TEST}))
    print('ACTIVE TEST',file,positive,len(comparisons),time.strftime('%T'),flush=True)
def main(follow):
    co.verify()
    with (R/'state'/'score.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage(a.MODES[:2],'first.json',follow)
        stage(a.MODES,'full.json',follow)
        early,all_data=(read(R/'reports'/file)for file in ('first.json','full.json'))
        for k in data.TEST:
            for rule in a.ROUTES:
                init,whole=(row['results'][k]['policies'][rule]for row in (early,all_data))
                for key in ('cross','effects'):assert init[key]==whole[key]
                for key in a.MODES[:2]:assert init['results'][key]==whole['results'][key]
        co.write(R/'state'/'score.json',dict(source=sign(),results=co.sha(R/'reports'/'full.json')))
if __name__=='__main__':main('follow'in sys.argv)
