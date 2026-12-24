"""Same closed-loop sensor sequence, different allocations of command and source time.

Diagnostic only. Uses the *realized* P2 command sequences after forecast lock, never
as a model input. Focus on what even a known transition cannot disambiguate.
"""
import ctypes as ct
import subprocess
import hashlib
import fcntl
import sys
from pathlib import Path
import numpy as np

from base37 import D,SEEDS,sha,sign,write,save,get,load,metrics,pair,rms,digest_arrays
from draw37 import basic_paths,P2
import p1u_clock as clock
from table37 import csvfile

FOLDER=D/'timing'
SRC=clock.SRC.split('extern "C" void certify')[0]+r"""
extern "C" void contrast37(int n,int actions,int length,int sub,const double *param,
 const double *cmd,const double *future,double *wave,double *past){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n*7;i++){
  int row=i/7,h=i%7;
  const double *p=param+23*row;
  int shift=h-int(p[7]),event=int(p[16])*20-shift;
  Model a=before(p),b=after(a,p);a.tx-=shift;b.tx-=shift;
  if(a.tx<1||a.tx>18||b.tx<1||b.tx>18)continue;
  S x={};double old=0.,packet[6];
  for(int j=0;j<160;j++){
    double u=cmd[row*160+j];
    x=shifted(x,a,b,j,event,h,old,u,sub,packet);
    for(int q=0;q<3;q++)past[(i*160+j)*3+q]=packet[q];
    old=u;
  }
  for(int k=0;k<actions;k++){
   S z=x;double prev=old;
   for(int j=0;j<length;j++){
    double u=future[(row*actions+k)*length+j];
    z=shifted(z,a,b,160+j,event,h,prev,u,sub,wave+((i*actions+k)*length+j)*6);
    prev=u;
   }
  }
 }
}
"""


def paths(tag):
    a,b=basic_paths(tag)
    meta=get(D/'meta'/f'{tag}.raw.json')
    assert sha(a)==meta['visible'] and sha(b)==meta['teacher']
    u=load(a,'commands')['commands']
    z=load(b,'param')['param']
    test=D/'p2'/(tag+'.npz')
    assert sha(test)==get(test.with_suffix('.json'))['sha']
    truth=load(test,'sequence','ref')
    actual=truth['sequence']
    n,m,h,_=actual.shape
    so=D/'tmp'/('times_'+hashlib.sha256(SRC.encode()).hexdigest()[:14]+'.so')
    with (D/'tmp'/'timing.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not so.is_file():
            tmp=so.with_suffix('.part')
            subprocess.run(['g++','-x','c++','-std=c++17','-ffp-contract=off','-O3',
                '-fPIC','-fopenmp','-shared','-','-o',str(tmp)],input=SRC,text=True,check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).contrast37
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
    f.restype=None
    y=np.zeros((n,7,m,h,6))
    hist=np.zeros((n,7,160,3))
    args=[np.ascontiguousarray(x,'d')for x in [z,u,actual[...,0],y,hist]]
    f(n,m,h,4,*[x.ctypes.data for x in args])
    _,valid=clock.feasible(z)
    source=z[:,7].astype(int)
    i=np.arange(n)
    np.testing.assert_array_equal(y[i,source],actual[...,1:])
    np.testing.assert_array_equal(hist[valid],np.broadcast_to(hist[i,source,None],hist.shape)[valid])
    np.testing.assert_array_equal(y[...,:3][valid],np.broadcast_to(actual[:,None,...,1:4],y[...,:3].shape)[valid])
    # The same fixed sensor noise realization produces the same quantized inputs to each law,
    # which implies equal command prefixes by induction, since the initial law state also agrees.
    ref=truth['ref'][:,None,None]
    outcome=metrics(y[...,3:6],ref)
    weights=valid/valid.sum(1,keepdims=True)
    mean=lambda x:np.einsum('np,np...->n...',weights,x)
    q=y[...,3]*1000
    center=mean(q)
    var=mean((q-center[:,None])**2).mean((1,2))
    near=outcome[...,0]
    best=near.argmin(-1)
    flip=((best!=best[i,source,None])&valid).any(1)
    regret=mean(near).min(1)-mean(near.min(-1))
    assert regret.min()>-1.e-10
    accept=(outcome[...,1:]<=outcome[:,:,:1,1:]+1e-7).all(-1)
    different=((accept!=accept[i,source,None,:])&valid[:,:,None]).any((1,2))
    spread=np.zeros((n,m))
    for a in range(7):
        for b in range(a+1,7):
            width=rms(q[:,a]-q[:,b])*(valid[:,a]&valid[:,b])[:,None]
            spread=np.maximum(spread,width)
    motion_floor=.5*spread
    clock_labelled=np.column_stack((valid.sum(1),np.sqrt(var),motion_floor.mean(1),flip,
                                    regret,different))
    f=FOLDER/(tag+'.npz')
    save(f,probes=clock_labelled,center=center,variance=var)
    stamp=dict(group=tag,parents=n//2,phase_count=int(valid.sum()),same_observations=True,
               no_event_histories=int((z[:,16]>1000).sum()),multi=int((valid.sum(1)>1).sum()),
               ranking_flip_histories=int(flip.sum()),feasibility_flip_histories=int(different.sum()),
               minimum_uniform_rmse=float(np.sqrt(var.mean())),mean_half_diameter=float(motion_floor.mean()),
               mean_controller_regret_floor=float(regret.mean()),data=sha(f),
               source=sign(__file__,clock.__file__),truth=sha(test))
    write(f.with_suffix('.json'),stamp)
    print('equivalent',stamp,flush=True)


def score(stage):
    methods={'anchor':[0],'cloud':[0],'equal':[5011,5012,5013],'joint':[5011,5012,5013],
             'gru':[5011,5012,5013]}
    if stage=='all':
        methods.update({k:SEEDS for k in ['port','direct37','gru37','portclosed','gru37closed']})
    rows=[]
    for tag in P2:
        path=FOLDER/(tag+'.npz')
        assert sha(path)==get(path.with_suffix('.json'))['data']
        stats=load(path)
        for method,seeds in methods.items():
            errors=[]
            for seed in seeds:
                f=D/'forecasts'/f'{method}_{seed}'/(tag+'.npz')
                assert sha(f)==get(f.with_suffix('.json'))['sha']
                z=load(f,'sequence','mass')
                prediction=np.einsum('nq,naqh->nah',z['mass'].astype('d'),
                                    z['sequence'][...,4].astype('d'))*1000
                errors.append(((prediction-stats['center'])**2).mean((1,2)))
            spread=stats['variance'].mean()
            excess=np.mean(errors)
            rows.append(dict(method=method,root=tag,parents=len(stats['variance'])//2,
                             mixture_rms_mrad=np.sqrt(spread+excess),floor_mrad=np.sqrt(spread),
                             center_rms_mrad=np.sqrt(excess),fraction=spread/(spread+excess)))
    csvfile(FOLDER/(stage+'.csv'),rows)
    write(FOLDER/(stage+'.json'),dict(rows=len(rows),file=sha(FOLDER/(stage+'.csv'))))


if __name__=='__main__':
    if sys.argv[1] in P2:
        paths(sys.argv[1])
    else:
        score(sys.argv[1])
