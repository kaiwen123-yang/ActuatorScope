"""Post-hoc sensitivity of P2 feasibility flips at 50 Hz and with dense quadrature."""
import sys
import ctypes as ct
import fcntl
import hashlib
import subprocess
import numpy as np

from base37 import D,save,write,sha,get,load,metrics,delta,sign
import p1u_dense as dense
from draw37 import P2,basic_paths
from table37 import csvfile

# Reuse the two-sided integration at a switch, but pass 4 x 50 feedback inputs.
SRC=(dense.EXT.replace('for(int b=0;b<8;b++)','for(int b=0;b<4;b++)')
     .replace('i*8+b','i*4+b').replace('j<10;j++','j<50;j++')
     .replace('(row*8+b)*10+j','(row*4+b)*50+j')
     .replace('(i*4+b)*10+j','(i*4+b)*50+j'))
assert 'i*8+b' not in SRC and '*10+j' not in SRC and 'j<50' in SRC
FOLDER=D/'timing'


def simulate(z,u,cmd,sub):
    fn=D/'tmp'/('alias_'+hashlib.sha256(SRC.encode()).hexdigest()[:16]+'.so')
    with (D/'tmp'/'alias.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not fn.exists():
            tmp=fn.with_suffix('.part')
            subprocess.run(['g++','-x','c++','-std=c++17','-ffp-contract=off','-O3','-shared','-fPIC',
                            '-fopenmp','-','-o',str(tmp)],input=SRC,text=True,check=True)
            tmp.replace(fn)
    f=ct.CDLL(str(fn)).measure
    f.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    f.restype=None
    n=len(z)
    result=np.zeros((n,7,4,7));sample=np.zeros((n,7,4,50,3))
    args=[np.ascontiguousarray(x,'d')for x in (z,u,cmd,result,sample)]
    assert z.shape==(n,23) and cmd.shape==(n,4,50) and u.shape==(n,160)
    f(n,sub,*[x.ctypes.data for x in args])
    loc,_=dense.clock.feasible(z)
    i=np.arange(n)[:,None]
    return result[i,loc,:,1:5],metrics(sample[i,loc])[...,1:],sample[i,loc]


def differences(b):
    return b[:,:,1:]-b[:,:,:1]


def criteria(cost,tol):
    d=differences(cost)
    allowed=(d<=tol).all(-1)
    flip=allowed.any(1)&~allowed.all(1)
    # At least one phase is feasible under the original rule, and some other phase
    # increases at least one physical measure by more than tol.
    original=(d<=1.e-7).all(-1)
    large=original.any(1)&(d>tol).any((1,3))
    active=(d<=1e-7).any(1)&(d>tol).any(1)
    return dict(flip=int(flip.any(-1).sum()),cross=int(large.any(-1).sum()),
                parents=int(large.reshape(len(d)//2,-1).any(1).sum()),
                separate=[int(x) for x in active.any(1).sum(0)])


def one(tag):
    a,b=basic_paths(tag)
    z=load(b,'param')['param']
    u=load(a,'commands')['commands']
    path=D/'p2'/(tag+'.npz')
    assert sha(path)==get(path.with_suffix('.json'))['sha']
    y=load(path)
    cmd=y['sequence'][...,0]
    n=len(z)
    i=np.arange(n);real=z[:,7].astype(int)
    hi,sm,sample=simulate(z,u,cmd,4)
    np.testing.assert_array_equal(sample[i,real],y['sequence'][...,4:])
    dense_true=y['dense']
    exact=np.stack([dense_true[...,0].max(-1),np.sqrt(dense_true[...,1].mean(-1)),
        dense_true[...,2].max(-1),np.sqrt(dense_true[...,3].mean(-1))],-1)
    np.testing.assert_allclose(hi[i,real],exact,rtol=2.e-12,atol=2.e-12)
    assert criteria(sm,1.e-7)['flip']==get(FOLDER/(tag+'.json'))['feasibility_flip_histories']
    rows=[]
    for k in (1.e-7,.0001,.001,.005,.01,.02,.05,.1):
        for label,arr in [('sample',sm),('dense',hi)]:
            q=criteria(arr,k)
            rows.append(dict(root=tag,resolution=label,tolerance=k,histories=n,
                    changed_at_threshold=q['flip'],changed_from_zero=q['cross'],parents=q['parents'],
                    **dict(zip(['ip','ir','tp','tr'],q['separate']))))
    fixed_sample=(differences(sm)<=1.e-7).all(-1)
    fixed_dense=(differences(hi)<=1.e-7).all(-1)
    discrepancy=(fixed_sample[i,real]!=fixed_dense[i,real]).any(1)
    # Same issued commands, refine integration only. No new feedback generated from refined states.
    check,slow,_=simulate(z[:64],u[:64],cmd[:64],8)
    max_drift=np.max(abs(check-hi[:64]),(0,1,2))
    fp=FOLDER/(tag+'_alias.npz')
    save(fp,dense=hi,sampled=sm)
    result=dict(rows=rows,resolution_flip=int(discrepancy.sum()),
        dense_drift=max_drift.tolist(),sha=sha(fp),source=sign(__file__,dense.__file__))
    write(fp.with_suffix('.json'),result)
    print(tag,rows[0],rows[1],rows[8],rows[9],max_drift,flush=True)


def collect():
    records=[get(FOLDER/(k+'_alias.json')) for k in P2]
    rows=[r for z in records for r in z['rows']]
    csvfile(FOLDER/'sensitivity.csv',rows)
    write(FOLDER/'sensitivity.json',dict(rows=len(rows),out=sha(FOLDER/'sensitivity.csv'),
           switches=[r['resolution_flip']for r in records],
           maximum_refinement=np.max([r['dense_drift']for r in records],0).tolist(),
           original=[get(FOLDER/(k+'.json')) for k in P2]))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect()
    else:
        one(sys.argv[1])
