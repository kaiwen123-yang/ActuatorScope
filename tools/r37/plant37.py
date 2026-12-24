"""Offline independent double-precision simulator. No controller in the plant."""
import ctypes as ct
import fcntl
import hashlib
from functools import lru_cache
import subprocess
import numpy as np

from base37 import D, SIGMA, UNIT
import p1t_data as teacher

# Inherit the pinned R36 equations, numeric integration and continuous switch convention.
# New variable-length stepping takes a snapshot at any packet. The dense probes are
# quadratures of physical values, excluding diagnostics from the virtual sensor path.
CORE = teacher.CXX.split('extern "C" void run(')[0]
CORE = CORE.replace('double *y)const{','double *y,double *cost)const{')
CORE = CORE.replace('x.shaft=0;', '''x.shaft=0;
 double im=0,sm=0,ii=0,ss=0,qq=0,meanq=0;
 auto point=[&](double weight){
   double s=mesh(x);
   im=max(im,abs(x.i));sm=max(sm,abs(s));
   ii+=weight*x.i*x.i;ss+=weight*s*s;qq+=weight*x.q*x.q;meanq+=weight*x.q;
 };
 if(cost)point(.5);''')
CORE = CORE.replace('plus(d,dt/6);','''plus(d,dt/6);
 if(cost)point((m==19&&t==sub-1)?.5:1.);''')
CORE = CORE.replace('y[9]=x.shaft/.02;', '''y[9]=x.shaft/.02;
 if(cost){
  double n=20*sub;
  cost[0]=im;cost[1]=ii/n;cost[2]=sm;cost[3]=ss/n;
  cost[4]=qq/n;cost[5]=meanq/n;
 }''')
CORE += r"""
static_assert(sizeof(S)==10*sizeof(double));
extern "C" void integrate37(int n,int len,int k0,int sub,int dense,
 const double* param, const S* start,const double* old,const double* u,
 S* end, double* wave, double* cost){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++){
   const double *p=param+i*23; Model m0=before(p),m1=after(m0,p);
   S x=start[i];double prev=old[i];
   for(int j=0;j<len;j++){
     int at=i*len+j,k=k0+j;
     x=(k<p[16]?m0:m1).frame(x,prev,u[at],k,sub,wave+at*10,dense?cost+at*6:nullptr);
     prev=u[at];
   }
   end[i]=x;
 }
}
"""


@lru_cache(None)
def kernel():
    path = D/'tmp'/('reference_'+hashlib.sha256(CORE.encode()).hexdigest()[:16]+'.so')
    with (D/'tmp'/'reference.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not path.exists():
            tmp = path.with_suffix('.part')
            subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-ffp-contract=off',
                            '-fPIC','-shared','-x','c++','-','-o',str(tmp)],
                           input=CORE,text=True,check=True)
            tmp.replace(path)
    fn = ct.CDLL(str(path)).integrate37
    fn.argtypes = [ct.c_int]*5+[ct.c_void_p]*7
    fn.restype = None
    return fn


def propagate(parameters,commands,start=None,previous=None,offset=0,sub=4,dense=False):
    n,length = commands.shape
    if start is None:
        start,previous = np.zeros((n,10)),np.zeros(n)
    assert parameters.shape==(n,23) and start.shape==(n,10) and previous.shape==(n,)
    assert length and sub in (2,4,8,16)
    q = np.empty((n,length,10))
    cost = np.empty((n,length,6)) if dense else np.empty(0)
    end = np.empty_like(start,dtype='d',order='C')
    args = [np.ascontiguousarray(a,dtype='d') for a in
            (parameters,start,previous,commands,end,q,cost)]
    kernel()(n,length,offset,sub,int(dense),*[a.ctypes.data for a in args])
    if not np.isfinite(q).all() or not np.isfinite(cost).all():
        raise FloatingPointError('non-finite teacher response')
    return end,q,cost


def receive(w,noise):
    return np.rint((w[..., :3]+noise)/UNIT)*UNIT


def forks(z,x,prev,time,plans,sub=4,dense=False):
    n,k,h = plans.shape
    tile = lambda a: np.repeat(a,k,axis=0)
    state,y,d = propagate(tile(z),plans.reshape(n*k,h),tile(x),tile(prev),time,sub,dense)
    return y.reshape(n,k,h,10),d.reshape(n,k,h,6) if dense else None


def check_reference():
    z,u,p,*_ = teacher.draw('pilot')
    z,u,p = z[:16],u[:16],p[:16]
    orig,truth = teacher.simulate(z,u,p)
    end,y,_ = propagate(z,u)
    np.testing.assert_array_equal(y,orig)
    wave,d = forks(z,end,u[:,-1],len(u[0]),p[:,2],dense=True)
    np.testing.assert_array_equal(wave,truth[:,2])
    assert (d[...,0]>=abs(wave[...,5])).all()
    assert (d[...,2]>=abs(wave[...,4])).all()
    mid,first,_ = propagate(z,u[:,:113])
    x,second,_ = propagate(z,u[:,113:],mid,u[:,112],113)
    np.testing.assert_array_equal(y,np.concatenate([first,second],1))
    np.testing.assert_array_equal(x,end)
    _,fine,_ = propagate(z,u,sub=8)
    return dict(histories=len(z),elements=int(y.size+wave.size),max_trajectory_gap=0.,
                substep8_max_abs_by_channel=np.max(abs(fine-y),axis=(0,1)).tolist())


if __name__=='__main__':
    print(check_reference())
