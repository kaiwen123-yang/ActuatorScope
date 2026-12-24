"""Counterfactual scoring for the two decisions. Execute the same disturbance stream for all arms."""
import sys
import numpy as np
from base37 import D,UNIT,SIGMA,load,save,sha,get,write,sign,pair
from information37 import R,PREFIX,H,EDITS,READS,POST,program,relative_risk,policy,select,posterior
import draw37 as draw
import plant37 as plant
import laws37 as laws
import information37 as info


def truth(tag):
    # Invoke only after the first policy has locked simulated predictions.
    f=R/'forecasts'/f'cloud_0_{tag}.npz'
    assert get(f.with_suffix('.json'))['sha']==sha(f)
    a,b=draw.basic_paths(tag)
    obs=load(a,'commands')
    gold=load(b,'param','end')
    z=gold['param']
    u=obs['commands']
    probe,target=program(tag,u)
    n,p,l=probe.shape
    count=n*p
    actions=len(EDITS)
    tile=lambda a:np.repeat(a,p,0)
    further=lambda a:np.repeat(a,actions,0)
    x,first,df=plant.propagate(tile(z),probe.reshape(count,l),tile(gold['end']),
                              tile(u[:,-1]),u.shape[1],4,True)
    rng=np.random.default_rng([draw.SET[tag][0],3730])
    noise=draw.duplicate(rng.normal(size=(n//2,PREFIX+H,3))*SIGMA)
    packet=plant.receive(first,tile(noise[:,:PREFIX]))
    y=packet.reshape(n,p,l,3)
    start=further(x)
    previous=further(probe[:,:,-1].reshape(-1))
    sensor=further(packet[:,-1])
    params=further(tile(z))
    integrated=np.zeros_like(previous)
    correction=np.tile(EDITS,count)
    ref=further(tile(target))
    error=further(tile(noise[:,PREFIX:]))
    waves=[];dens=[];issued=[]
    for j in range(H):
        sent,integrated=laws.reference_action(laws.CONTINUE,sensor,ref[:,j],
                                              integrated,previous,correction if j==0 else 0.)
        start,actual,d=plant.propagate(params,sent[:,None],start,previous,u.shape[1]+PREFIX+j,4,True)
        sensor=plant.receive(actual[:,0],error[:,j])
        previous=sent
        waves.append(actual[:,0,:6])
        dens.append(d[:,0])
        issued.append(sent)
    wave=np.stack(waves,1).reshape(n,p,actions,1,H,6)
    before=first[:,:,:6].reshape(n,p,1,l,6)
    costs=relative_risk(before,wave,target)[:,:,0]
    den=np.stack(dens,1).reshape(n,p,actions,H,6)
    df=df.reshape(n,p,1,l,6)
    begin=np.broadcast_to(df,(n,p,actions,l,6))
    all_epochs=np.concatenate([begin,den],3)
    def fields(v):
        return np.stack([v[...,0].max(-1),np.sqrt(v[...,1].mean(-1)),
                         v[...,2].max(-1),np.sqrt(v[...,3].mean(-1))],-1)
    fine=np.concatenate([fields(den),fields(all_epochs)],-1)
    # Time of packet use, second-decision command and actual consequences are separate.
    initial=issued[0].reshape(n,p,actions)
    path=R/'real'/f'{tag}.npz'
    save(path,values=costs,fine=fine,packet=y,first=initial)
    write(path.with_suffix('.json'),dict(source=sign(__file__,info.__file__,plant.__file__),
          input=sha(b),visible=sha(a),sha=sha(path),count=n,branches=count*actions))
    print('independent',tag,count*actions,flush=True)


def rows(name,seed,tag):
    f=R/'forecasts'/f'{name}_{seed}_{tag}.npz'
    meta=get(f.with_suffix('.json'))
    assert sha(f)==meta['sha'] and meta['source'][str('tools/r37/information37.py')]==sha(info.__file__)
    z=load(f)
    fore=policy(z['predicted'],z['prior'],z['values'])
    for k in POST:
        np.testing.assert_array_equal(fore[k],z[k])
    real=R/'real'/f'{tag}.npz'
    assert sha(real)==get(real.with_suffix('.json'))['sha']
    # The previously committed prefix is fixed at this point. Only its sensor sequence
    # may condition the second choice. Revealing t packets hides all later ones.
    seen=load(real,'packet')['packet']
    n,p=seen.shape[:2]
    decisions=[]
    for k in READS:
        read=seen[:,:,None,:k]
        w=posterior(z['predicted'],z['prior'],read)
        decisions.append(select(w,z['values'])[:,:,0])
    d=np.stack(decisions,2)
    np.testing.assert_array_equal(d[:,:,0],z['prior_action'])
    answers=load(real,'values','fine','first')
    truth=answers['values']
    idx=np.arange(n)
    ii,jj=np.indices(d.shape[:2])
    def replay(key):
        return answers[key][ii[:,:,None],jj[:,:,None],d]
    c=replay('values')
    fine=replay('fine')
    cmd=replay('first')
    result={}
    for label in POST:
        probe=z[label]
        own=c[idx,probe]
        extra=fine[idx,probe]
        first=cmd[idx,probe]
        wait=c[:,0,-1]
        gain=wait-own[:,-1]
        read=own[:,0,0]-own[:,-1,0]
        wait_read=c[:,0,0,0]-c[:,0,-1,0]
        net=read-wait_read
        bad=(gain[:,1:]< -1.e-7).any(1)
        dense_bad=(fine[:,0,-1]-extra[:,-1]< -1.e-7).any(1)
        delayed=own[:,0:1,0]-own[:,:,0]
        changed=np.abs(first[:,0]-first[:,-1])>1e-7
        result[label+'_gain']=pair(gain)
        result[label+'_time']=pair(delayed-(c[:,0,0:1,0]-c[:,0,:,0]))
        # Mechanical + paid information gives the full policy advantage exactly.
        mech=c[:,0,0,0]-own[:,0,0]
        np.testing.assert_allclose(mech+net,gain[:,0],atol=1.e-9)
        fields=np.column_stack([probe!=0,read,wait_read,net,mech,changed,bad,dense_bad,
                                gain[:,0]<-1.e-7,z['expected'][idx,probe]-z['expected'][:,0]])
        result[label+'_fields']=pair(fields)
        result[label+'_joint_fail']=(bad|dense_bad).reshape(-1,2).any(1)
        result[label+'_prefix']=probe.astype('i1')
        result[label+'_actions']=d[idx,probe].astype('i1')
    save(R/'scores'/f'{name}_{seed}_{tag}.npz',**result)
    return sha(R/'scores'/f'{name}_{seed}_{tag}.npz')


if __name__=='__main__':
    if sys.argv[1]=='truth':
        for k in sys.argv[2:]:
            truth(k)
    else:
        name=sys.argv[1]
        seed=int(sys.argv[2])
        seen={k:rows(name,seed,k)for k in sys.argv[3:]}
        write(R/'scores'/f'{name}_{seed}_{sys.argv[3]}.json',dict(sha=seen,source=sha(__file__)))
        print('evaluated',name,seed,len(seen))
