"""Freeze P1S trajectories before any check-root labels are opened. Calibrate on the separate split first."""
import os,sys,json,time,fcntl,subprocess as sp
from pathlib import Path
import numpy as np,torch as t
import p1s_queue as q
import p1s_risk as risk
import p1s_data as d
from p1s_queue import tr,co,D
from p1s_train import read
from p1s_data import TEST,SCALE
TAGS=('cal','check',*TEST)
REG=co.TOP/'experiments/r36/p1s_eval.md'
def sign():return [co.sha(__file__),co.sha(risk.__file__),co.sha(REG),*q.signature()]
def folder(spec):return D/'pred'/tr.key(spec)
def path(spec,tag):return folder(spec)/(tag+'.npz')
def calibrator(spec):return folder(spec)/'threshold.json'
def signed(spec):return folder(spec)/'signed.json'
def cert(spec):
    v=read(signed(spec))
    assert v['code']==sign()and v['weight']==tr.receipt(spec)['sha'] and v['threshold']==co.sha(calibrator(spec))
    assert set(v['paths'])==set(TAGS)
    return v
def forecast(spec,tag):
    f=path(spec,tag);a=read(f.with_suffix('.json'))
    assert a['source']==sign()and a['model']==tr.receipt(spec)['sha']and a['sha']==co.sha(f)
    with np.load(f,allow_pickle=False)as z:return {k:z[k]for k in z.files}
@t.inference_mode()
def make(spec,m,tag):
    f=path(spec,tag)
    if f.with_suffix('.json').exists():forecast(spec,tag);return
    # The inference surface never loads target, one, change, parameters or group.
    if tag!='cal':assert calibrator(spec).exists()
    data=tr.A.load(tag,False);assert len(data)==4
    trajectory=[];timed=[];risk=[];cause=[];checks={}
    for i in range(0,len(data[0]),256):
        args=tuple(t.from_numpy(x[i:i+256]).cuda()for x in data)
        y,future,readout,prior=m(*args)
        assert all(t.isfinite(a).all()for a in (y,future,readout,prior))
        t.testing.assert_close(future[:,:,1,:2],future[:,:,3,:2],atol=2.e-5,rtol=1.e-5)
        if i==0 and tag in ('check','rest92','joint'):
            checks=tr.checks(m,args)
            m.eval()
        trajectory.append(future.cpu().numpy()*SCALE)
        timed.append(y.cpu().numpy()*SCALE)
        risk.append(readout.cpu().numpy())
        cause.append(prior.cpu().numpy())
    results=dict(y=np.concatenate(trajectory),one=np.concatenate(timed),risk=np.concatenate(risk),cause=np.concatenate(cause))
    if tag in ('up','down','friction','spring','joint'):
        for field in ('y','risk'):
            val=results[field]
            np.testing.assert_allclose(val[::2,0],val[1::2,0],atol=1.e-5,rtol=1.e-5)
        np.testing.assert_allclose(results['one'][::2,:44],results['one'][1::2,:44],atol=1.e-5,rtol=1.e-5)
    co.save(f,**results)
    co.write(f.with_suffix('.json'),dict(model=tr.receipt(spec)['sha'],source=sign(),tag=tag,
       sha=co.sha(f),checks=checks,threshold=None if tag=='cal'else co.sha(calibrator(spec))))
def compute(spec):
    folder(spec).mkdir(exist_ok=True,parents=True)
    if signed(spec).exists():cert(spec);return
    net=tr.load(spec)
    make(spec,net,'cal')
    sf=calibrator(spec)
    if not sf.exists():
        outputs=forecast(spec,'cal')
        z=d.read('cal',['truth','plans'])
        locks={str(width):risk.lock(z['truth'][:,2,:width],outputs['y'][:,2,:width],
                      outputs['risk'][:,2,:width],z['plans'][:,2,:width])for width in (4,8)}
        co.write(sf,dict(locks=locks,source=sign(),model=tr.receipt(spec)['sha'],cal=co.sha(path(spec,'cal'))))
    lock=read(sf)
    assert lock['source']==sign()and lock['model']==tr.receipt(spec)['sha']and lock['cal']==co.sha(path(spec,'cal'))
    for tag in TAGS[1:]:make(spec,net,tag)
    co.write(signed(spec),dict(code=sign(),weight=tr.receipt(spec)['sha'],threshold=co.sha(sf),
       paths={k:co.sha(path(spec,k))for k in TAGS}))
    print('FROZEN',tr.key(spec),time.strftime('%T'),flush=True)
def main(follow):
    co.verify();tr.setup()
    with (D/'state'/'forecast.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=q.jobs()
        while left:
            ready=[k for k in left if tr.path(k).with_suffix('.json').exists()]
            if not ready:
                if not follow or (D/'state'/'trained.json').exists():raise RuntimeError(left)
                if sp.run(['tmux','has-session','-t','as-p1strain'],capture_output=True).returncode and not (D/'state'/'trained.json').exists():
                    raise RuntimeError('trainer not active')
                time.sleep(9);continue
            for k in ready:compute(k);left.remove(k)
        co.write(D/'state'/'forecast.json',dict(source=sign(),models={tr.key(k):co.sha(signed(k))for k in q.jobs()}))
if __name__=='__main__':main('follow'in sys.argv)
