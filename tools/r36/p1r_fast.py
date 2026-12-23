"""Parallel physical branches of Online on D57 CPU. The within-world order is unchanged."""
from pathlib import Path
import torch as t
import numpy as np
import fcntl,ctypes as ct,hashlib,subprocess as sp
import p1r_online as live
from p1r_online import reference as n,D,co,q,tr,d,A
def kernel(kind,threads):
    if threads==1:return n.library(kind)
    n.select(kind)
    # A row owns a complete inertia hypothesis, including its seven clock trajectories.
    assert n.SUFFIX.count(' for(int row=0;row<n;row++){')==1 and threads in (4,8)
    src=n.p.CPP.split('FN X record')[0]+n.SUFFIX.replace(' for(int row=0;row<n;row++){',
             f'#pragma omp parallel for schedule(static) num_threads({threads})\n for(int row=0;row<n;row++)'+'{')
    f=D/'tmp'/('branch_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not f.exists():
        cpp=f.with_suffix('.cpp');cpp.write_text(src)
        tmp=f.with_suffix('.part')
        sp.run(['g++','-fopenmp','-shared','-O3','-std=c++17','-ffp-contract=off','-fPIC',str(cpp),'-o',str(tmp)],check=True)
        tmp.replace(f)
    lib=ct.CDLL(str(f)).next
    lib.argtypes=[ct.c_int]*4+[ct.c_void_p]*5;lib.restype=None
    return lib
def libraries(threads):
    return {k:kernel(k,threads)for k in ('base','bend')}
@t.inference_mode()
def run():
    co.verify();tr.setup(4811)
    versions=[1,4,8];libs={k:libraries(k)for k in versions}
    model=tr.load(q.spec('joint'),device='cpu')
    result={};alltimes={}
    for tag in ('normal','up','rest60'):
        u,y,plans=[a[1]for a in d.load(tag,['commands','rx','plans']).values()]
        f,p,w,j,c=A.world.bank(tag)
        init=(f[1],p[1:2],w[1:2],j[1:2],c[1:2])
        agents={v:live.Online(model,u[:48],y[:48],init,libs[v])for v in versions}
        timing={v:[]for v in versions}
        for i in range(48,160):
            each={}
            for v in versions[i%3:]+versions[:i%3]:
                agent=agents[v];start=live.clock()
                prior=agent.predict_step(u[i]);agent.consume(y[i])
                answer=agent.compare(plans[-1])
                timing[v].append(live.clock()-start)
                each[v]=(prior,agent.weight,answer['y'],answer['guard'],answer['open'])
            for k in (4,8):
                for a,b in zip(each[1],each[k]):np.testing.assert_array_equal(a,b)
        for v in versions:
            name=tag+'_'+str(v)
            alltimes[name]=np.array(timing[v])
            result[name]=live.timing(timing[v])
            print(name,result[name],flush=True)
    ledger=D/'tmp'/'latency.npz';co.save(ledger,**alltimes)
    co.write(D/'reports'/'latency.json',dict(source=[co.sha(__file__),*live.sign()],weight=tr.receipt(q.spec('joint'))['sha'],
            hardware=False,scope='CPU single model; only world rows parallel; initial fit and probe search excluded',
            runs=result,raw=co.sha(ledger),ordered_equal=True))
if __name__=='__main__':
    with (D/'state'/'parallel.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
