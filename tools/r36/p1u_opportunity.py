"""What the clock-equivalent labels permit, before choosing any learned method."""
import json,sys,os,fcntl,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import p1u_dense as g
from p1u_dense import clock,co,d,D
def sign():return [co.sha(__file__),*g.sign()]
def count(x,mask):
    index=x[mask]
    return dict(histories=int(index.sum()),parents=int((x&mask).reshape(-1,2).any(1).sum()))
def score(sample,dense,origin,valid,change):
    a=clock.effect(sample);b=g.difference(dense)
    positive=lambda x:(x[...,1:]<=1.e-7).all(-1)&(x[...,0]>.01)
    breach=lambda x:(x[...,1:]>1.e-7).any(-1)
    A=positive(a);B=positive(b);M=breach(a);N=breach(b)
    ok=A&B;score=np.minimum(a[...,0],b[...,0])
    assert a.shape==b.shape==(*valid.shape,8,5)
    robust=ok.all(1)
    favorable=ok.any(1)
    row=np.arange(len(origin))
    where=(row,origin)
    rule={'any_valid_sampled':A.any(1).any(1),'robust_sampled':A.all(1).any(1),
          'robust_dense':B.all(1).any(1),'any_joint':favorable.any(1),'robust_joint':robust.any(1),
          'lost_to_phase':favorable.any(1)&~robust.any(1),
          'phase_breach_flip_sampled':(M.any(1)&~M.all(1)).any(1),
          'phase_breach_flip_dense':(N.any(1)&~N.all(1)).any(1),
          'nominal_sampled_ok_dense_bad':(A[where]&N[where]).any(1),
          'nominal_dense_ok_sampled_bad':(B[where]&M[where]).any(1)}
    best=np.where(robust,score.min(1),0.).max(1)
    out={}
    for name,flag in [('all',np.ones(len(a),bool)),('stationary',~change),('unknown_event_time',change)]:
        if not flag.any():continue
        out[name]=dict(histories=int(flag.sum()),parents=int(flag.reshape(-1,2).any(1).sum()),
          opportunities={k:count(x,flag)for k,x in rule.items()},
          robust_gain_oracle_mrad=float(best[flag].mean()),
          by_action=robust[flag].sum(0).tolist(),distinct_assignments=int(valid[flag].sum()))
    return out
def one(k):
    a=clock.load(k);v=g.load(k);change=d.read(k,['params'])['params'][:,16]<170
    info=json.loads(clock.path(k).with_suffix('.json').read_text())
    assert info['input']==d.rawsha(k)and max(info['gap'])==0.
    metrics=score(a['w'],v,a['origin'],a['valid'],change)
    return metrics
def main():
    co.verify()
    with (D/'state'/'sweep.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        refs={}
        for stage in ('labels','dense'):
            f=D/'state'/(stage+'.json')
            refs[stage]=co.sha(f)
            o=json.loads(f.read_text())
            assert o['version'if stage=='labels'else'code']==(clock.sign()if stage=='labels'else g.sign())
            for k,sha in o['digests'].items():assert co.sha((clock if stage=='labels'else g).path(k))==sha
        keys=list(o['digests'])
        with ProcessPoolExecutor(int(os.environ.get('U_CPUS','8')))as pool:
            results=dict(zip(keys,pool.map(one,keys)))
        n=sum(z['all']['parents']for z in results.values())
        assert n==97536
        co.write(D/'reports'/'opportunity.json',dict(verified=refs,source=sign(),parents=n,blocks=results))
        print('CLOCK ORBITS',len(keys),n,results['valid']['all'],flush=True)
if __name__=='__main__':main()
