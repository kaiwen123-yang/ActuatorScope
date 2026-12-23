"""Forecast first. Only the fresh calibration root is used to learn a scalar policy threshold."""
import os,json,time,sys,subprocess as sp,fcntl
import numpy as np,torch as t
from scipy.special import expit
import p1t_predict as T
import p1u_queue as q
from p1u_queue import co,tr,net,SEEDS,D,parent,read
from p1u_train import data,clock,dense
from p1t_data import SCALE
from p1s_strict import score as previous_score
RANK=(1,4,20)
LEGACY=('t_joint','t_gru')
ROOTS=tuple(data.ROOTS)
def source():return [co.sha(__file__),*q.code(),*T.sign()]
def specs():return [*((k,28,i)for i in SEEDS for k in LEGACY),*q.jobs()]
def old(s):return s[0]in LEGACY
def prior(s):return parent.spec(s[0].split('_')[1],s[2])
def weight(s):return T.tr.path(prior(s))if old(s)else tr.path(s)
def trained(s):return T.tr.receipt(prior(s))if old(s)else tr.receipt(s)
def folder(s):return D/'pred'/tr.key(s)
def file(s,k):return folder(s)/(k+'.npz')
def locked(s):return folder(s)/'locked.json'
def receipt(s):return folder(s)/'signed.json'
def certify(s):
    meta=read(receipt(s))
    assert meta['source']==source()and meta['weight']==trained(s)['sha']
    assert meta['locked']==co.sha(locked(s))and set(meta['files'])==set(ROOTS)
    return meta
def forecast(s,k):
    f=file(s,k);info=read(f.with_suffix('.json'))
    assert info['source']==source()and info['weight']==trained(s)['sha']
    assert info['sha']==co.sha(f)and info['input']==co.sha(D/'features'/(k+'.npz'))
    assert info['gate']==(None if k=='cal'else co.sha(locked(s)))
    with np.load(f,allow_pickle=False)as a:return {name:a[name]for name in a.files}
def joint(w,v):
    return dict(sampled=clock.effect(w),dense=dense.difference(v))
def collapse(z):
    return np.concatenate([z[...,:1].min(1),z[...,1:].max(1)],axis=-1)
def compare(w,v):
    groups=joint(w,v)
    all_phase=np.concatenate([groups['sampled'],groups['dense']],axis=1)
    return collapse(all_phase)
def best_key(s):return 'previous'if old(s)else 'phase'
def scores(v,commands):
    raw=previous_score(v['y'],v['risk'][...,:12],commands)
    z=dict(previous=raw['joint'],event=raw['event'])
    if 'envelope'in v:
        y=compare(v['wave'],v['dense'])
        normalized=y/np.asarray([8.,.32,.20,.23,.14])
        z.update(phase=v['envelope'][...,5].astype(float),geometry=
            np.minimum(normalized[...,0],-normalized[...,1:].max(-1)))
    different=abs(commands-commands[:,:1]).max(-1)>1e-7
    for name in z:
        assert np.isfinite(z[name][different]).all()
        z[name]=np.where(different,z[name],-np.inf)
    return z
def limits(scores,z):
    n=len(z)//2;assert n==4096
    bad=(z[...,1:]>1e-7).any(-1)|(z[...,0]<=.01)
    out={}
    for key,a in scores.items():
        parent=np.where(bad,a,-np.inf).reshape(n,-1).max(1)
        v=np.sort(parent)
        item={}
        for r in RANK:
            cut=float(v[-r])
            assert np.isfinite(cut)and int((parent>cut).sum())<r
            item[str(r)]=cut
        out[key]=item
    return out
def apply(scores,limits):
    chosen={}
    for key,a in scores.items():
        idx=a.argmax(1);highest=a.max(1)
        for level,cut in limits[key].items():
            chosen[key+'_'+level]=np.where(highest>cut,idx,0).astype('i1')
    return chosen
@t.inference_mode()
def network(model,s,batch,verify=False):
    if old(s):
        if verify:T.tr.check(model,batch)
        core=model(*batch);extra={}
    else:
        if verify:tr.check(model,batch)
        core,(support,wave,high,labels)=model(*batch)
        extra=dict(probability=support.sigmoid().cpu().numpy(),wave=wave.cpu().numpy()*tr.UNITS,
                   dense=high.cpu().numpy(),envelope=labels.cpu().numpy())
    vals=dict(y=core[1][:,-1].cpu().numpy()*SCALE,risk=core[2][:,-1].cpu().numpy(),**extra)
    assert all(np.isfinite(v).all()for v in vals.values())
    np.testing.assert_allclose(vals['y'][:,1,:2],vals['y'][:,3,:2],atol=1e-5,rtol=1e-5)
    if extra:
        np.testing.assert_allclose(vals['wave'].mean(1),vals['y'][...,3:],atol=1e-5,rtol=1e-5)
        np.testing.assert_allclose(vals['wave'][:,:,1,:2],vals['wave'][:,:,3,:2],atol=1e-5,rtol=1e-5)
    return vals
def make(model,s,k):
    f=file(s,k)
    if f.with_suffix('.json').exists():forecast(s,k);return
    if k!='cal':assert locked(s).exists()
    # No simulator-side arrays.
    features=data.visible(k)
    rows=[]
    for i in range(0,len(features[0]),256):
        args=tuple(t.from_numpy(r[i:i+256]).cuda()for r in features)
        rows.append(network(model,s,args,i==0 and k in ('cal','check','joint','rest99','unseen')))
    packed={name:np.concatenate([v[name]for v in rows])for name in rows[0]}
    if k=='unseen':
        for array in packed.values():np.testing.assert_array_equal(array[::2],array[1::2])
    co.save(f,**packed)
    co.write(f.with_suffix('.json'),dict(source=source(),weight=trained(s)['sha'],tag=k,sha=co.sha(f),
         input=co.sha(D/'features'/(k+'.npz')),gate=None if k=='cal'else co.sha(locked(s))))
def calibrate(s):
    y=forecast(s,'cal')
    cmd=data.observations('cal')['plans'][:,2]
    ranked=scores(y,cmd)
    v=data.read('cal',['w','dense'])
    thresholds=limits(ranked,compare(v['w'],v['dense']))
    return dict(code=source(),weight=trained(s)['sha'],labels=co.sha(data.file('cal')),
                input=co.sha(file(s,'cal')),thresholds=thresholds)
def one(s):
    folder(s).mkdir(exist_ok=True,parents=True)
    if receipt(s).exists():certify(s);return
    model=T.tr.load(prior(s))if old(s)else tr.model(s)
    make(model,s,'cal')
    if not locked(s).exists():co.write(locked(s),calibrate(s))
    assert read(locked(s))==calibrate(s)
    for k in ROOTS[1:]:make(model,s,k)
    co.write(receipt(s),dict(source=source(),weight=trained(s)['sha'],locked=co.sha(locked(s)),
              files={k:co.sha(file(s,k))for k in ROOTS}))
    print('SIGNED',tr.key(s),time.strftime('%T'),flush=True)
def alive(s):
    name='as-p1ttrain'if old(s)else'as-p1utrain'
    return sp.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
def main(follow):
    co.verify();tr.setup()
    with (D/'state'/'prediction.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=specs()
        while todo:
            available=[s for s in todo if weight(s).with_suffix('.json').exists()]
            if not available:
                for s in todo:
                    if not follow or (not alive(s)and not weight(s).with_suffix('.json').exists()):raise RuntimeError(s)
                time.sleep(18);continue
            for s in available:one(s);todo.remove(s);t.cuda.empty_cache()
        co.write(D/'state'/'forecast.json',dict(source=source(),items={tr.key(s):co.sha(receipt(s))for s in specs()}))
if __name__=='__main__':main('follow'in sys.argv)
