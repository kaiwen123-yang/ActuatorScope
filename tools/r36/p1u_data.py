"""New P1U roots matched to P1T, with separate observable features and simulation-only outcomes."""
import time,os,sys,fcntl,json,subprocess as sp
import numpy as np
import p1u_clock as clock
import p1u_dense as dense
from p1u_clock import D,d,s,co,p
REG=co.TOP/'experiments/r36/p1u_plan.md'
TEST=d.TEST
ROOTS={'cal':(910002,4096),'check':(910003,4096),
     **{k:(910100+i,1024)for i,k in enumerate(TEST)}}
for path in ('evaluation910','sensor910'):(D/path).mkdir(exist_ok=True)
def code():return [co.sha(__file__),co.sha(REG),*dense.sign()]
def file(k):return D/'evaluation910'/(k+'.npz')
def read(k,keys=None):
    f=file(k);rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['version']==code()and rec['seed']==ROOTS[k][0]and rec['sha']==co.sha(f)
    with np.load(f,allow_pickle=False)as z:return {name:z[name]for name in (keys or z.files)}
def observations(k):
    f=D/'sensor910'/(k+'.npz');rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['version']==code()and rec['seed']==ROOTS[k][0]and rec['sha']==co.sha(f)
    with np.load(f,allow_pickle=False)as z:return {name:z[name]for name in z.files}
def fresh(k):
    # Change a sampling key locally, for the duration of the pure generator only.
    old=d.TAGS[k]
    d.TAGS[k]=ROOTS[k]
    try:return d.draw(k)
    finally:d.TAGS[k]=old
def one(k):
    f=file(k)
    if f.with_suffix('.json').exists():read(k,['origin']);observations(k);return
    z,u,v,eps,g,r=fresh(k)
    waves,valid,rx,target,gap=clock.alternatives(z,u,v,eps)
    high,samples=dense.simulate(z,u,v)
    np.testing.assert_array_equal(waves,samples)
    real=z[:,7].astype('i1');nominal=waves[np.arange(len(real)),real]
    np.testing.assert_array_equal(nominal,target[...,3:])
    x=D/'sensor910'/(k+'.npz')
    co.save(x,commands=u.astype('f'),rx=rx.astype('f'),plans=v.astype('f'))
    co.write(x.with_suffix('.json'),dict(version=code(),seed=ROOTS[k][0],sha=co.sha(x)))
    co.save(f,origin=real,w=waves.astype('f'),valid=valid,dense=high,truth=target.astype('f'),lag=z[:,16].astype('i2'))
    co.write(f.with_suffix('.json'),dict(version=code(),seed=ROOTS[k][0],sha=co.sha(f),parents=len(z)//2,
      maxgap=gap.tolist(),source=co.sha(x)))
    print('FRESH',k,len(z)//2,time.strftime('%T'),flush=True)
def build(k):
    import p1t_motor as motor,p1t_fit as fit,p1t_coordinates as coord,p1t_evidence as feature
    motor.setup()
    f=D/'features'/(k+'.npz')
    if f.with_suffix('.json').exists():visible(k);return
    x=observations(k);n=len(x['rx'])
    initial=fit.bank.calibrate(x['commands'][:,:48],x['rx'][:,:48])
    rows=[]
    for start in range(0,n,512):
        r=slice(start,start+512)
        obs={name:v[r]for name,v in x.items()}
        u,y,z=(obs[name]for name in ('commands','rx','plans'))
        calib=motor.refine({key:v[r]for key,v in initial.items()},u[:,:48],y[:,:48])
        world=feature.beam.run(calib['param'],u,y,z)
        taps=coord.run(calib['param'],u,y,z,world)
        a=feature.construct(obs,calib,world)
        a['taps']=taps
        rows.append(a)
    v={name:np.concatenate([r[name]for r in rows])for name in rows[0]}
    assert all(t.dtype==np.float32 and np.isfinite(t).all()for t in v.values())
    if k=='unseen':
        for item in v.values():np.testing.assert_array_equal(item[::2],item[1::2])
    co.save(f,**v)
    co.write(f.with_suffix('.json'),dict(source=feature_source(k),sha=co.sha(f),parents=n//2))
    print('VISIBLE',k,n//2,time.strftime('%T'),flush=True)
def feature_source(k):
    import p1t_coordinates as coord,p1t_evidence as feature
    return [*code(),co.sha(D/'sensor910'/(k+'.npz')),*coord.source(),*feature.source()]
def visible(k):
    f=D/'features'/(k+'.npz');rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['sha']==co.sha(f)and rec['source']==feature_source(k)
    with np.load(f,allow_pickle=False)as z:return tuple(z[key]for key in ('context','coast','received','supports','taps','branch'))
def main(mode,follow):
    co.verify()
    assert mode in ('roots','pack')
    with (D/'state'/(mode+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=set();first=set()
        if mode=='roots':
            for k in ('pilot','valid',*d.TRAIN,'cal','check',*d.TEST):
                z=d.read(k,['commands'])['commands'][::2]
                seen.update(x.tobytes()for x in z)
                first.update(x[:48].tobytes()for x in z)
            assert len(seen)==len(first)==97536
        for k in ROOTS:
            if mode=='roots':
                one(k);old=len(seen)
                cmd=observations(k)['commands'][::2]
                seen.update(v.tobytes()for v in cmd);first.update(v[:48].tobytes()for v in cmd)
                assert len(seen)==len(first)==old+ROOTS[k][1]
            else:
                a=file(k).with_suffix('.json')
                while not a.exists():
                    if not follow or (sp.run(['tmux','has-session','-t','=as-p1uroots2'],capture_output=True).returncode and not a.exists()):raise RuntimeError(k)
                    time.sleep(8)
                build(k)
        group='evaluation910'if mode=='roots'else'features'
        co.write(D/'state'/(mode+'.json'),dict(source=code(),parents=sum(x[1]for x in ROOTS.values()),
            files={k:co.sha(D/group/(k+'.npz'))for k in ROOTS}))
if __name__=='__main__':main(sys.argv[1],'follow'in sys.argv)
