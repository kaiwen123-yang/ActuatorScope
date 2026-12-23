"""Offline diagnostic: commit the same terminal ten commands before various restart measurements arrive.
All first decisions, calibration thresholds, exposure choices and underlying response archives are fixed.
"""
import os,sys,json,time,fcntl,subprocess as sp
import torch as t
import numpy as np
import p1s_paid as paid
import p1s_active as a
from p1s_active import q,tr,co,C,A,D,raw,bank,read,SCALE,R,G
CUTS=(0,8,11,13,15,16)
SCHEDULES=('wait','selected','weak','strong')
K=len(SCHEDULES)
FOLDER=R/'audit'
def sign():return [co.sha(__file__),*paid.sign()]
def schedules(first):
    return np.stack([np.zeros_like(first),first,np.ones_like(first),np.full_like(first,5)],1)
@t.inference_mode()
def partial(model,state,x,which,measurements,visible,threshold):
    n=len(which)
    assert which.shape==(n,K)and 0<visible<=16
    idx=np.repeat(np.arange(n),K*G)
    slot=np.repeat(which.reshape(-1),G)
    twin=np.tile(np.arange(G),K*n)
    y=measurements[idx,slot,twin,:visible]
    u=x['pulses'][idx,slot];p=x['worlds'][idx,slot]
    step,events,mass,_,_=A.assemble(u[:,:visible],y,p[:,:visible],x['j'][idx],
                     x['derivative'][idx,slot,:visible],x['cost'][idx],x['Q'][idx])
    init=tuple(z.repeat_interleave(K*G,0)for z in state)
    c=lambda v:a.convert(v,model)
    current=model.scan(init,c(step),c(events))[0]
    posterior=mass[:,-1]
    if visible<16:
        blind=A.collapse(u[:,visible:],p[:,visible:],posterior[:,None],x['j'][idx])
        current=model.scan(current,c(blind))[0]
    f=A.collapse(x['plans'][idx],x['planned'][idx,slot],posterior[:,None,None],x['j'][idx])
    future,risk=model.forecast(current,c(f))
    future=future.cpu().numpy()*SCALE
    r=risk.cpu().numpy()
    decisions,_=a.summarize(future,r,x['plans'][idx],threshold)
    return decisions['locked'].reshape(n,K,G),future.reshape(n,K,G,8,10,6)[...,3]
def path(s,tag):return FOLDER/('lock_'+tr.key(s)+'_'+tag+'.npz')
def compute(model,s,tag):
    f=path(s,tag)
    version=[co.sha(a.receipt('post',s,tag)),co.sha(a.receipt('decision',s,tag)),*sign()]
    if f.with_suffix('.json').exists():
        meta=read(f.with_suffix('.json'))
        assert meta['code']==version and meta['sha']==co.sha(f)
        return
    first,post=paid.predictions(s,tag)
    choices=schedules(first['locked_joint']);n=len(choices);i=np.arange(n)[:,None]
    pts=raw.load('packet',tag,raw.source())['measured']
    features=bank.get(tag)
    actions={'k0':post['locked_blind'][i,choices],'k16':post['locked_read'][i,choices]}
    angles={'q16':post['read_angles'][i,choices]}
    locks=a.policy_lock(s)
    for offset,x in a.blocks(features,40):
        hi=offset+len(x['context'])
        ids=choices[offset:hi];data=pts[offset:hi]
        state=a.init(model,x)
        for k in CUTS[1:-1]:
            d,y=partial(model,state,x,ids,data,k,locks)
            actions.setdefault('k'+str(k),[]).append(d)
            angles.setdefault('q'+str(k),[]).append(y)
        if offset==0:
            d,y=partial(model,state,x,ids,data,16,locks)
            np.testing.assert_array_equal(d,actions['k16'][:hi])
            np.testing.assert_allclose(y,angles['q16'][:hi],atol=1e-5,rtol=2e-5)
            altered=data.copy();altered[:,:,:,11:]+=99.
            d,y=partial(model,state,x,ids,altered,11,locks)
            np.testing.assert_array_equal(d,actions['k11'][0])
            np.testing.assert_allclose(y,angles['q11'][0],atol=1e-5,rtol=2e-5)
    values={k:np.concatenate(v)if isinstance(v,list)else v for k,v in {**actions,**angles}.items()}
    assert all(np.isfinite(v).all()for v in values.values())
    co.save(f,choice=choices,**values)
    co.write(f.with_suffix('.json'),dict(code=version,sha=co.sha(f),n=n))
    print('LOCK TIMES',tr.key(s),tag,time.strftime('%T'),flush=True)
def analyze(tag):
    Q,y=paid.quantities(tag)
    n=len(Q);i=np.arange(n)[:,None,None];j=np.arange(G)[None,None]
    out={}
    # 3 roots x 2 systems x 3 non-wait schedules x 5 nontrivial moments x 3 diagnostics.
    for mode in ('abc','gru'):
        rows=[]
        for seed in tr.SEEDS:
            s=q.spec(mode,seed)
            file=path(s,tag)
            assert read(file.with_suffix('.json'))['sha']==co.sha(file)
            with np.load(file)as vals:
                p=vals['choice'];take=p[:,:,None];ref=Q[:,0,:,0]
                actual=y[i,take,j];records={}
                for k in CUTS:
                    a=vals['k'+str(k)]
                    trial=Q[i,take,j,a]
                    z=trial[...,0];burden=trial[...,2:]-ref[:,None,:,2:]
                    records[k]=dict(cost=z,task=a,burden=burden,changed=(a!=0).astype(float),
                        bad=(burden>1e-7).any(-1),worse=(z>ref[:,None,:,0]+1.e-7),
                        bad_wait=((trial[...,2:]-trial[:,:1,:,2:])>1e-7).any(-1),trigger=(p>0))
                    if k:
                        err=vals['q'+str(k)][...,:4,:].astype(float)-actual[...,:4,:]
                        records[k]['rms']=1000.*np.sqrt(np.mean((err[...,1:,:]-err[...,:1,:])**2,(-2,-1)))
                rows.append(records)
        result={}
        for k in CUTS:
            collect={key:np.stack([r[k][key]for r in rows])for key in rows[0][k]}
            prior=np.stack([r[0]['cost']for r in rows])
            new=collect['cost']
            report={}
            for s,name in enumerate(SCHEDULES):
                gain=prior[:,:,s]-new[:,:,s]
                relative=new[:,:,0]-new[:,:,s]
                info=gain-(prior[:,:,0]-new[:,:,0])
                stats={field:float(collect[field][:,:,s].mean())for field in ('cost','bad','bad_wait','changed','trigger','worse')}
                stats['change_after_read']=float(np.mean([r[k]['task'][:,s]!=r[0]['task'][:,s]for r in rows]))
                stats['mean_burden']=collect['burden'][:,:,s].mean((0,1,2)).tolist()
                for key,quantity in [('read',gain),('net',relative),('increment',info)]:
                    stats[key]=paid.paired(quantity.mean((0,2)),270)
                if k:stats['motion']=float(collect['rms'][:,:,s].mean())
                report[name]=stats
            result[str(k)]=report
        out[mode]=result
    return out
def main():
    co.verify();tr.setup()
    with (D/'state'/'locks.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for mode in ('abc','gru'):
            for seed in tr.SEEDS:
                s=q.spec(mode,seed);paid.validate(s);m=tr.load(s)
                for tag in raw.TEST:compute(m,s,tag)
        results={k:analyze(k)for k in raw.TEST}
        co.write(D/'reports'/'lock_times.json',dict(source=sign(),groups=results,scope='post-hoc, original weights and probes'))
if __name__=='__main__':main()
