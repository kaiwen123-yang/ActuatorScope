"""Independent scoring arithmetic and coverage of the fresh U roots, including the held-out phase direction."""
import argparse,json,time,sys,fcntl,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student
import p1u_score as s
from p1u_score import co,D,p,clock,data,dense,tr,ROOTS,read
def provenance():return [co.sha(__file__),*s.source()]
def outcomes(g):
    # Direct independent calculation including full trajectories and fine-grid summaries.
    wave=g['w'].astype(float)
    q,f,i=[wave[...,j]for j in range(3)]
    rms=lambda a:np.linalg.norm(a,axis=-1)/np.sqrt(10.)
    sample=np.stack((-1000.*rms(q),abs(i).max(-1),rms(i),abs(f).max(-1),rms(f)),-1)
    high=g['dense'][...,:5].copy()
    high[...,0]*=-1.
    all_rows=np.concatenate((sample,high),1)
    delta=all_rows-all_rows[:,:,:1,:]
    worst=delta.max(1);worst[...,0]=delta[...,0].min(1)
    return worst
def check_inputs():
    import hashlib
    seen=[set(),set()]
    d=data.d
    for k in ('pilot','valid',*d.TRAIN,'cal','check',*d.TEST):
        u=d.read(k,['commands'])['commands'][::2]
        for key,end in zip(seen,(48,160)):key.update(hashlib.sha256(row[:end].tobytes()).digest()for row in u)
    assert len(seen[0])==len(seen[1])==97536
    total=0
    for k in ROOTS:
        x=data.observations(k);y=data.read(k);a=data.visible(k)
        np.testing.assert_array_equal(x['rx'][:,48:]/data.d.SCALE[:3],a[2])
        np.testing.assert_array_equal(x['plans']/.08,a[-1][...,0])
        u=x['commands'][::2]
        total+=len(u)
        for key,end in zip(seen,(48,160)):key.update(hashlib.sha256(row[:end].tobytes()).digest()for row in u)
        assert len(seen[0])==len(seen[1])==97536+total
        np.testing.assert_allclose(outcomes(y),p.compare(y['w'],y['dense']),atol=1e-9)
        f=read(data.file(k).with_suffix('.json'))
        assert max(f['maxgap'])==0
        if k=='unseen':
            for q in a:np.testing.assert_array_equal(q[::2],q[1::2])
    assert total==29696
    co.write(D/'reports'/'input_audit.json',dict(source=provenance(),fresh=total,
      unique48=len(seen[0]),unique160=len(seen[1]),pack=co.sha(D/'state'/'pack.json'),
      labels=co.sha(D/'state'/'roots.json')))
    print('DEVELOPMENT ROOTS',total,len(seen[0]),len(seen[1]),flush=True)
def replay(method):
    signed=s.validate(method)
    for spec in s.members(method):
        meta=p.certify(spec)
        assert read(p.locked(spec))==p.calibrate(spec)
        assert all(co.sha(p.file(spec,k))==a for k,a in meta['files'].items())
    records={}
    for k in ROOTS[1:]:
        row=signed['rows'][k];v=data.read(k);z=outcomes(v)
        cmd=data.observations(k)['plans'][:,2]
        acts=np.load(s.file(method,k))['main_choice']
        nums=[];errs=[]
        for j,spec in enumerate(s.members(method)):
            forecast=p.forecast(spec,k)
            key=p.best_key(spec)
            scores=p.scores(forecast,cmd)[key]
            if not p.old(spec):
                np.testing.assert_allclose(forecast['wave'].mean(1),forecast['y'][...,3:],atol=2.e-5,rtol=2.e-5)
            cut=read(p.locked(spec))['thresholds'][key]['1']
            idx=np.where(scores.max(1)>cut,scores.argmax(1),0)
            np.testing.assert_array_equal(idx,acts[j])
            x=z[np.arange(len(idx)),idx]
            bad=(x[...,1:]>1e-7).any(-1)
            gain=x[:,0].reshape(-1,2).mean(1)
            r=row['policies']['main']['individual'][j]
            assert int((idx>0).sum())==r['changed']
            assert int(bad.sum())==r['breach_count']and int(bad.reshape(-1,2).any(1).sum())==r['breach_parents']
            lower=gain.mean()+student.ppf(.025/3,len(gain)-1)*gain.std(ddof=1)/np.sqrt(len(gain))
            np.testing.assert_allclose([gain.mean(),lower],[r['minimum_gain'],r['lower']],atol=1e-10)
            nums.append([r['changed'],r['breach_count'],r['failed_parents']])
            e=forecast['y'][:,:4,:,3].astype(float)-v['truth'][:,:4,:,3]
            diff=e[:,1:]-e[:,:1]
            err=lambda a:np.sqrt(np.mean(a*a,axis=(-1,-2)))*1000
            if k.startswith(('rest','sticky')):out=err(diff[::2]-diff[1::2])
            elif k in ('normal','far','check','unseen','heavy','exact'):out=err(diff).reshape(-1,2).mean(1)
            else:out=err(diff[1::2])
            errs.append(out)
        np.testing.assert_allclose(np.mean(errs,0),np.load(s.file(method,k))['motion'],atol=1e-9)
        records[k]=nums
    print('VERIFIED',method,len(records),flush=True)
    return records
def main():
    co.verify()
    if 'inputs'in sys.argv:return check_inputs()
    assert read(D/'state'/'trained.json')['code']==p.q.code()
    assert read(D/'state'/'forecast.json')['source']==p.source()
    assert read(D/'state'/'scored.json')['main']==co.sha(s.R/'primary.json')
    with ProcessPoolExecutor(3)as pool:rows=dict(zip(s.ALL,pool.map(replay,s.ALL)))
    assert s.compare()==read(s.R/'primary.json')['results']
    co.write(s.R/'audit.json',dict(code=provenance(),primary=co.sha(s.R/'primary.json'),selection=rows))
if __name__=='__main__':main()
