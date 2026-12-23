"""Lock marginal and single-query risk thresholds before any independent evaluation forecasts.
Both generations are evaluated on the new roots. Train labels are never read by this file.
"""
from pathlib import Path
import os,sys,time,json,fcntl,subprocess as sp
import torch as t,numpy as np
import p1t_queue as q
import p1t_fit as fit
import p1s_predict as older
import p1s_strict as strict
import p1t_data as d
from p1t_queue import tr,co,D
from p1t_train import feat,read
from p1t_data import SCALE,TEST
from p1s_predict import risk as C
TAGS=('cal','check',*TEST)
LEGACY=('p1s_abc','p1s_gru')
def jobs():
    return [*q.jobs(),*(('p1s_'+k,24,j)for j in older.tr.SEEDS for k in ('abc','gru'))]
def legacy(s):return s[0]in LEGACY
def prior(s):return older.q.spec(s[0].split('_')[1],s[2])
def weight(s):return older.tr.path(prior(s))if legacy(s)else tr.path(s)
def artifact(s):return older.tr.receipt(prior(s))if legacy(s)else tr.receipt(s)
def model(s,device='cuda'):return older.tr.load(prior(s),device)if legacy(s)else tr.load(s,device)
def sign():return [co.sha(__file__),co.sha(strict.__file__),*q.signature(),*older.sign()]
def folder(s):return D/'forecasts'/tr.key(s)
def file(s,k):return folder(s)/(k+'.npz')
def locked(s):return folder(s)/'locked.json'
def receipt(s):return folder(s)/'receipt.json'
def input_source(s,k):
    if legacy(s):return [d.digest('calibration',k+'_old'),*fit.pref(k)]
    return [d.digest('features',k),d.digest('refine',k+'_taps'),*feat.signature(k)]
def certify(s):
    a=read(receipt(s))
    assert a['code']==sign()and a['weight']==artifact(s)['sha']and a['calibration']==co.sha(locked(s))
    assert set(a['hashes'])==set(TAGS)
    return a
def forecast(s,k):
    f=file(s,k)
    meta=read(f.with_suffix('.json'))
    assert meta['code']==sign()and meta['input']==input_source(s,k)and meta['weight']==artifact(s)['sha']
    assert meta['sha']==co.sha(f)and meta['calibration']==(None if k=='cal'else co.sha(locked(s)))
    with np.load(f,allow_pickle=False)as a:return {j:a[j]for j in a.files}
def inputs(s,k):
    if legacy(s):
        x=fit.reference(k)
        return tuple(t.from_numpy(x[name])for name in ('initial','prior','event','plan'))
    return tr.tensors(k,False)
@t.inference_mode()
def batch(s,m,b,check=False):
    if legacy(s):
        if check:older.tr.checks(m,b)
        obs,y,r,cause=m(*b)
        result=dict(one=obs,y=y,r=r,cause=cause)
    else:
        if check:tr.check(m,b)
        obs,y,r,cause,write,weight=m(*b)
        result=dict(one=obs,y=y,r=r,cause=cause,write=write,probability=weight)
    a={k:v.cpu().numpy()for k,v in result.items()}
    a['one']*=SCALE;a['y']*=SCALE
    assert all(np.isfinite(v).all()for v in a.values())
    np.testing.assert_allclose(a['y'][:,:,1,:2],a['y'][:,:,3,:2],rtol=3.e-5,atol=2.e-5)
    return a
def make(s,m,k):
    f=file(s,k)
    if f.with_suffix('.json').exists():forecast(s,k);return
    if k!='cal':assert locked(s).exists()
    x=inputs(s,k)
    rows=[]
    for i,items in enumerate(zip(*(v.split(256)for v in x))):
        b=tuple(v.cuda()for v in items)
        rows.append(batch(s,m,b,i==0 and k in ('check','joint','rest99','unseen')))
    out={j:np.concatenate([z[j]for z in rows])for j in rows[0]}
    if k=='unseen':
        for key,v in out.items():np.testing.assert_array_equal(v[::2],v[1::2])
    if k in ('up','down','friction','spring','joint','clock','combined'):
        for field in ('y','r'):
            a=out[field][:,0]
            np.testing.assert_allclose(a[::2],a[1::2],atol=1e-5,rtol=2e-5)
    co.save(f,**out)
    co.write(f.with_suffix('.json'),dict(code=sign(),input=input_source(s,k),weight=artifact(s)['sha'],
        calibration=None if k=='cal'else co.sha(locked(s)),sha=co.sha(f)))
def calibrate(s):
    v=forecast(s,'cal')
    labels=d.read('cal',['truth','plans'])
    gold=labels['truth'][:,2]
    args=labels['plans'][:,2]
    limits={}
    for width in (4,8):
        y=v['y'][:,2,:width];r=v['r'][:,2,:width,:12];u=args[:,:width];z=gold[:,:width]
        limits[str(width)]=dict(original=C.lock(z,y,r,u),strict=strict.gate(strict.score(y,r,u),z))
    return dict(cal=co.sha(file(s,'cal')),source=sign(),weight=artifact(s)['sha'],gates=limits)
def one(s):
    if receipt(s).exists():certify(s);return
    artifact(s)
    folder(s).mkdir(exist_ok=True,parents=True)
    m=model(s)
    make(s,m,'cal')
    if not locked(s).exists():co.write(locked(s),calibrate(s))
    assert read(locked(s))==calibrate(s)
    for k in TAGS[1:]:make(s,m,k)
    co.write(receipt(s),dict(code=sign(),weight=artifact(s)['sha'],calibration=co.sha(locked(s)),
              hashes={k:co.sha(file(s,k))for k in TAGS}))
    print('LOCKED',tr.key(s),time.strftime('%T'),flush=True)
def ready(s):
    return weight(s).with_suffix('.json').exists()and (D/'state'/('reference.json'if legacy(s)else 'pack.json')).exists()and (D/'state'/'taps.json').exists()
def pending(s):
    name='as-p1strain'if legacy(s)else'as-p1ttrain'
    return sp.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
def main(follow):
    co.verify();tr.setup()
    with (D/'state'/'predict.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=jobs()
        while left:
            current=[s for s in left if ready(s)]
            if not current:
                if not follow:raise RuntimeError(left)
                for s in left:
                    if not weight(s).with_suffix('.json').exists()and not pending(s)and not weight(s).with_suffix('.json').exists():raise RuntimeError(s)
                time.sleep(12);continue
            for s in current:
                one(s);t.cuda.empty_cache();left.remove(s)
        co.write(D/'state'/'forecasts.json',dict(code=sign(),hashes={tr.key(s):co.sha(receipt(s))for s in jobs()}))
if __name__=='__main__':main('follow'in sys.argv)
