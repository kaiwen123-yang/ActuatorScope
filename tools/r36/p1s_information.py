"""Offline information accounting on a declared finite family, without changing any deployed choice.
The likelihood diagnostic knows all the synthetic branches. It is not an input, policy or real-world bound.
"""
import sys,os,fcntl,time,json
import numpy as np
from scipy.special import ndtr,softmax
from concurrent.futures import ProcessPoolExecutor
import p1s_paid as paid
import p1t_paid as later
from p1s_score import co,D,C,d
from p1s_active import raw,R,q,tr,read
REPS=48
PART=32
def source():
    return [co.sha(__file__),co.sha(paid.__file__),co.sha(later.__file__),*paid.sign(),*later.sign()]
def sources(version,tag):
    if version=='S':
        file=R/'reports'/'first.json'
        v=raw.load('label',tag,raw.source())
        h=v['prefix'];y=v['future']
        first=[paid.predictions(q.spec('abc',i),tag)[0]['locked_joint']for i in tr.SEEDS]
        skipped=11
        assert read(file)['code']==paid.sign()
    else:
        file=later.R/'reports'/'first.json'
        v=later.data.get('gold',tag)
        h=v['history'];y=v['final']
        first=[later.rows(later.q.spec('joint',i),tag)[0]['strict_probe']for i in later.q.SEEDS]
        skipped=8
        assert read(file)['source']==later.sign()
    Q=np.stack([paid.z.quantities(h,y[:,:,:,j])for j in range(8)],axis=3)
    # Compare each schedule to a wait followed by the same zero action, under the same hidden world.
    base=Q[:,:1,:,:1]
    g=base[...,0]-Q[...,0]
    loads=Q[...,2:]-base[...,2:]
    feasible=(loads<=1.e-7).all(-1)
    penalty=np.maximum(0.,(loads/np.tile(C.UNIT[1:],2)).max(-1))
    value=g-8.*penalty
    return h[...,:3],g,feasible,value,np.stack(first),skipped,co.sha(file)
def complete(good,gain):
    # Mean utility with every hidden branch constrained, but the second choice may use its identity.
    adaptive=np.where(good,gain,-np.inf).max(3).mean(2)
    common=np.where(good.all(2),gain.mean(2),-np.inf).max(-1)
    assert np.isfinite(adaptive[:,0]).all() and np.isfinite(common[:,0]).all()
    assert np.all(common<=adaptive+1.e-9)
    return dict(oracle_adaptive=float(adaptive.max(1).mean()),oracle_common=float(common.max(1).mean()),
       adaptive_wait=float(adaptive[:,0].mean()),common_wait=float(common[:,0].mean()),
       ever_admissible=int(np.isfinite(adaptive[:,1:]).any(1).sum()),
       same_task_possible=int(np.isfinite(common[:,1:]).any(1).sum()),
       worth_it_even_vs_perfect_wait=int((adaptive[:,1:].max(1)>adaptive[:,0]+.01).sum()),
       different_task_required=int((np.isfinite(adaptive[:,1:])&~np.isfinite(common[:,1:])).any(1).sum()))
def experiment(y,utility,eps,skip):
    # y is the pre-noise source-time sensor value. Use independent simulated noise replicates.
    # Exact bin mass Phi(b) - Phi(a); use symmetry to avoid cancellation near the upper tail.
    n,p,g,h,_=y.shape
    scale=d.p.SIGMA
    tick=d.p.UNIT
    half=tick/(2.*scale)
    x=y.astype(float)
    z=np.rint((x[:,:,:,None]+eps)/tick)*tick
    # Parent x schedule x actual mechanism x Monte Carlo replicate x assumed mechanism.
    before=np.zeros((n,p,g,REPS,g));after=np.zeros_like(before)
    for trial in range(g):
        v=abs(z-x[:,:,None,None,trial])/scale
        prob=ndtr(half-v)-ndtr(-half-v)
        log=np.log(np.maximum(1e-300,prob)).sum(-1)
        before[...,trial]=log[...,:skip].sum(-1)
        after[...,trial]=log[...,skip:].sum(-1)
    hidden=np.arange(g)[None,None,:,None]
    out={}
    for name,score in [('only_restart',after),('all',before+after)]:
        posterior=softmax(score,axis=-1)
        u=np.einsum('npirj,npja->npira',posterior,utility,optimize=True)
        # Average over every true world and noise draw; do not optimize the first choice on these runs.
        choices=u.argmax(-1)
        actual=np.take_along_axis(utility,choices,axis=3)
        # Both the preposterior value and actual realized value are unbiased at fixed schedules.
        out[name+'_value']=u.max(-1).mean((2,3))
        out[name+'_realized']=actual.mean((2,3))
        out[name+'_correct']=(posterior.argmax(-1)==hidden).mean((2,3))
    out['reveal']=utility.max(-1).mean(-1)
    out['common']=utility.mean(-2).max(-1)
    return out
def worker(job):
    i,y,u,skip,seed=job
    rng=np.random.default_rng([seed,i,714])
    eps=rng.normal(size=(len(y),1,1,REPS,y.shape[-2],3))*d.p.SIGMA
    return experiment(y,u,eps,skip)
def analyze(version,tag,pool):
    y,g,ok,u,first,skip,sha=sources(version,tag)
    seed=(raw.ROOTS if version=='S'else later.data.ROOTS)[tag][0]+4673
    n,p,g0,h,_=y.shape
    results=list(pool.map(worker,[(i,y[i:i+PART],u[i:i+PART],skip,seed)for i in range(0,n,PART)]))
    a={key:np.concatenate([r[key]for r in results])for key in results[0]}
    methods={'chosen':first,'wait':np.zeros_like(first)}
    methods.update({label:np.full_like(first,i)for i,label in enumerate(raw.SCHEDULE[1:],1)})
    stats={};gains={}
    for name,chosen in methods.items():
        z={k:v[np.arange(n)[None],chosen].mean(0)for k,v in a.items()}
        effect=z['all_realized']-z['only_restart_realized']
        stats[name]={k:float(v.mean())for k,v in z.items()}
        stats[name].update(paid_read_mrad=float(effect.mean()),read_se=float(effect.std(ddof=1)/np.sqrt(n)),
          identity_headroom=float((z['reveal']-z['only_restart_value']).mean()))
        gains[name]=effect
    contrast=gains['chosen']-gains['wait']
    out=dict(parents=n,mechanisms=g0,samples=REPS,oracle=complete(ok,g),methods=stats,
        contrast=float(contrast.mean()),se=float(contrast.std(ddof=1)/np.sqrt(n)),input=sha)
    print(version,tag,out['oracle'],stats['chosen'],out['contrast'],flush=True)
    return out
def main(version):
    assert version in ('S','T')
    co.verify()
    with (D/'state'/('information_'+version+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(int(os.environ.get('I_WORKERS','12')))as pool:
            result={k:analyze(version,k,pool)for k in ('ordinary','nonlinear','long')}
        co.write(D/'reports'/('information_'+version+'.json'),dict(source=source(),version=version,values=result))
if __name__=='__main__':main(sys.argv[1])
