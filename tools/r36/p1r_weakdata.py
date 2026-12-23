"""Fresh equal-duration, low-amplitude intervention after inspecting original opportunity bounds."""
from pathlib import Path
import hashlib,json,fcntl
import torch as t, numpy as np
import p1r_opportunity as e
from p1r_data import D,co,p
ROOTS=dict(benign=398400,hard=398401)
N=512
def file(tag):return D/'tmp'/('weak_'+tag+'.npz')
def sig():return [co.sha(__file__),*e.signature(),co.sha(co.TOP/'experiments/r36/p1r_weak.md')]
def get(tag):
    f=file(tag);r=json.loads(f.with_suffix('.json').read_text())
    assert r['source']==sig() and r['sha']==co.sha(f)
    with np.load(f)as q:return {k:q[k]for k in q.files}
def one(tag):
    seed=ROOTS[tag]
    # Repeat the matched source design at an independent seed. All five pulses are frozen in advance.
    previous=e.ROOTS[tag];e.ROOTS[tag]=seed
    try:
        original=e.teachers(tag)
    finally:e.ROOTS[tag]=previous
    task=original['plans'];pulses=original['pulses']*(.012/.043)
    assert np.isclose(abs(pulses).max(),.012)
    u=original['u'];rx=original['rx']
    group='normal'if tag=='benign'else 'heavy'
    old=e.d.TAGS[group];e.d.TAGS[group]=(seed,N*2)
    try:z,x,_,eps,*_=e.d.sample(group)
    finally:e.d.TAGS[group]=old
    z[1::2]=z[::2];x[1::2]=x[::2];eps[1::2]=eps[::2]
    rng=np.random.default_rng(seed)
    z[:,0]=rng.uniform(.004,.008,N).repeat(2);z[:,15]=z[:,0];z[:,16]=500
    z[1::2,15]=rng.uniform(.015,.019,N);z[1::2,16]=112
    x[:,80:112]=0.
    y=[];packets=[]
    for k in range(5):
        cmd=np.column_stack([x[:,:112],pulses[:,k].repeat(2,axis=0)])
        h,f=e.m.simulate(z,cmd,task.repeat(2,axis=0))
        y.append(np.concatenate([np.broadcast_to(h[:,None,112:128,:6],(2*N,4,16,6)),f[...,:6]],2))
        reports=np.rint((h[:,:,:3]+eps[:,:128])/p.UNIT)*p.UNIT
        np.testing.assert_array_equal(reports[:,:112].astype('f'),rx.repeat(2,0))
        packets.append(reports[:,112:])
    label=np.stack(y,1).astype('f')
    np.testing.assert_allclose(label[:,0],original['truth'][:,0],rtol=1.e-4,atol=1.e-4)
    features=dict(u=u,rx=rx,pulses=pulses,plans=task,goal=original['goal'])
    worlds=e.worlds(features)
    target=file(tag)
    co.save(target,**features,**worlds,truth=label,packets=np.stack(packets,1).astype('f'))
    co.write(target.with_suffix('.json'),dict(seed=seed,source=sig(),sha=co.sha(target)))
    print('WEAK',tag,N,flush=True)
if __name__=='__main__':
    co.verify();t.set_num_threads(1)
    with (D/'state'/'weakdata.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ROOTS:one(tag)
