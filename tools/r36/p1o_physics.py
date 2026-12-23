"""P1O physics controls. Each worker owns its own kernel. No changes to legacy files."""
import os,json,time,sys,fcntl
import numpy as np
import torch as t
import p1m as m
import p1h_bank as h
from p1m import p,D,co
BASIC=(0.,.2,.4,.6,.8)
def init(kind):
    # Legacy kernel takes a switch with multiplier 0.32. New input is a fraction.
    assert p.CPP.count('p.hidden*R(.32)')==1
    p.CPP=p.CPP.replace('p.hidden*R(.32)','p.hidden')
    h.ETA=BASIC
    if kind=='bend':
        p.CPP=p.CPP.replace('return p.k*d+', 'return p.k*d*(1.f+.35f*sat(d*d*1.e4f,4.f))+')
        p.CPP=p.CPP.replace('R slip=ab','dry*=1.f+.4f*sat(ab(f),2.f); R slip=ab')
        p.CPP=p.CPP.replace('120.f*(u-x.r)','96.f*(u-x.r)').replace('R(2.6)','R(2.15)')
        assert '.35f*sat(d*d' in p.CPP and 'dry*=' in p.CPP
    else:assert kind=='base'
    p.lib.cache_clear()
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.16)
    t.backends.cuda.matmul.allow_tf32=False
def signature(kind):
    return [kind,co.sha(__file__),co.sha(m.__file__),*h.src()]
def check():
    # Same stationary double-memory family, independent implementations.
    z,u,v,*_=m.sample('m8')
    a,b=m.simulate(z,u,v)
    q,r=p.simulate(z[:,None,:9].copy(),u,v,sub=4)
    diff=float(np.max(abs(b[...,:6]-r[:,0,:,:,:6])))
    assert diff<1.e-7
    g=p.simulate(*[h.T(x)for x in (z[:,None,:9].copy(),u,v)],sub=4)[1].cpu().numpy()
    gpu=float(np.sqrt(((g[:,0,:,:,3]-b[...,3])**2).mean())*1.e3)
    assert gpu<.03
    co.write(D/'reports'/'eta.json',dict(cpu=diff,cuda_rms_mrad=gpu,n=len(z),signature=signature('base')))
def file(kind,tag):return D/'pred'/('phys_'+kind+'_'+tag+'.npz')
def load(kind,tag):
    f=file(kind,tag)
    z=json.loads(f.with_suffix('.json').read_text())
    assert z['sig']==signature(kind) and z['sha']==co.sha(f) and z['data']==co.sha(m.path(tag))
    with np.load(f,allow_pickle=False)as w:return {k:w[k]for k in w.files}
@t.inference_mode()
def fit(kind,tag):
    f=file(kind,tag)
    if f.with_suffix('.json').exists():load(kind,tag);return
    d=m.read(tag,['commands','rx','valid','plans'])
    plans=d.pop('plans')
    assert len(plans)%512==0
    start=time.monotonic();rows=[]
    for i in range(0,len(plans),512):
        vis={k:v[i:i+512] for k,v in d.items()}
        theta=h.fit(vis)
        out=h.propagate(vis,plans[i:i+512],theta)
        rows.append({k:out[k].cpu().numpy()for k in ('physical','wide','cost','theta')})
    arrays={k:np.concatenate([x[k]for x in rows])for k in rows[0]}
    assert all(np.isfinite(v).all()for v in arrays.values())
    np.testing.assert_array_equal(arrays['physical'][:,:,1,:2],arrays['physical'][:,:,3,:2])
    elapsed=time.monotonic()-start
    co.save(f,**arrays)
    co.write(f.with_suffix('.json'),dict(sig=signature(kind),sha=co.sha(f),data=co.sha(m.path(tag)),seconds=elapsed))
    print('fit',tag,elapsed,flush=True)
def main(kind):
    co.verify()
    with (D/'state'/('physics_'+kind+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        init(kind)
        if kind=='base':check()
        for tag in ('valid',*m.TEST):fit(kind,tag)
        co.write(D/'state'/('physics_'+kind+'.json'),dict(sig=signature(kind),files=[co.sha(file(kind,a)) for a in ('valid',*m.TEST)]))
if __name__=='__main__':main(sys.argv[1])
