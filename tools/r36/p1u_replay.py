"""After the fact: which T and transferred S decisions fail at a different sensor phase or finer mesh?
Use only existing choices; the recalibrated U comparison uses a disjoint split.
"""
import sys,os,json,fcntl,time,subprocess as sp
import numpy as np
import p1u_clock as low
import p1u_dense as high
import p1t_score as t
from p1u_clock import co,D,d
def source():return [co.sha(__file__),*high.sign(),*t.source()]
def describe(idx,signals):
    n=len(idx);item=(np.arange(n),idx)
    change=idx!=0
    result={'histories':n,'parents':n//2,'changed':int(change.sum()),'changed_parents':int(change.reshape(-1,2).any(1).sum())}
    for key,cost in signals.items():
        outcome=cost[item]
        payment=(outcome[:,1:]>1.e-7).any(-1)
        risk=payment|((outcome[:,0]<=.01)&change)
        result[key]=dict(violations=int(payment.sum()),parents=int(payment.reshape(-1,2).any(1).sum()),
            all_fail=int(risk.sum()),gain=float(outcome[:,0].mean()),
            high=outcome[:,1:].max(0).tolist(),bad_rows=np.flatnonzero(payment)[:4].tolist())
    return result
def targets(k):
    w=low.load(k);dense=high.load(k)
    a=low.effect(w['w']);b=high.difference(dense)
    i=np.arange(len(a));q=w['origin']
    worst=lambda z:np.concatenate((z[...,:1].min(1),z[...,1:].max(1)),axis=-1)
    return dict(sample=a[i,q],fine=b[i,q],sample_all=worst(a),fine_all=worst(b),both=worst(np.concatenate((a,b),1)))
def study(name):
    rec=t.validate(name)
    rows={}
    for k in ('check',*d.TEST):
        v=t.fetch(name,k,'choice_8_locked','strict_8','choice_8_learn10')
        z=targets(k)
        out={};entry=rec['roots'][k]
        for field,key in [('choice_8_locked','locked'),('strict_8','strict'),('choice_8_learn10','matched')]:
            stats=[describe(idx,z)for idx in v[field]]
            if key!='matched':
                base=entry['strict']['8']['joint_1']['runs']if key=='strict'else entry['decision']['8']['locked']['seeds']
                for x,b in zip(stats,base):
                    assert x['sample']['parents']==b['bad_parents']
                    np.testing.assert_allclose(x['sample']['gain'],b['gain'],atol=1e-10)
            out[key]=stats
        rows[k]=out
    result=dict(method=name,signature=source(),scores=co.sha(t.signed(name)),rows=rows)
    print(name,'check',(lambda v:[[r['changed'],r['sample']['parents'],r['fine']['parents'],r['both']['parents']]for r in v])(rows['check']['strict']),flush=True)
    return result
def main(follow):
    co.verify()
    queue=(*t.p.LEGACY,'joint','gru','equal','nochart','nopeak','noc')
    with (D/'state'/'historical.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out={}
        while len(out)<len(queue):
            ready=[k for k in queue if k not in out and t.signed(k).exists()]
            if not ready:
                if not follow or (sp.run(['tmux','has-session','-t','=as-p1tscore3'],capture_output=True).returncode and not (t.D/'state'/'scored.json').exists()):
                    raise RuntimeError('T score omitted')
                time.sleep(11);continue
            for k in ready:
                r=study(k)
                f=D/'reports'/('evaluated_'+k+'.json')
                co.write(f,r);out[k]=co.sha(f)
        co.write(D/'state'/'historical.json',dict(source=source(),rows=out))
if __name__=='__main__':main('follow'in sys.argv)
