"""D57 CPU inference: each AVX-512 lane is an inertia hypothesis. Scalar fallback is p1r_online."""
import numpy as np,torch as t
from pathlib import Path
import subprocess as sp,ctypes as ct,hashlib,time,re,fcntl
import p1r_online as live
from p1r_online import reference as n,D,co,q,tr,d,A
TAIL=r"""
FN R gather(const double *x,int stride) {
 return R{x[0],x[stride],x[2*stride],x[3*stride],x[4*stride],x[5*stride],x[6*stride],x[7*stride]};
}
extern "C" void next(int n,int k,int l,int commit,double* z,double* state,double* old,double* u,double* out){
 if(n!=8)__builtin_trap();
 for(int w=0;w<7;w++){
    double *d=z+w*10;
    if(!d[9])continue;
    Model p={gather(d,70),V(d[1]),V(d[2]),V(d[3]),V(d[4]),V(d[5]),int(d[6]+.5),int(d[7]+.5),V(d[8])};
    double *q=state+w*8;
    X initial={gather(q,56),gather(q+1,56),gather(q+2,56),gather(q+3,56),gather(q+4,56),gather(q+5,56),gather(q+6,56),gather(q+7,56)};
    for(int a=0;a<k;a++){
      R prev=gather(old,1);X x=initial;
      for(int j=0;j<l;j++){
          R cmd=gather(u+a*l+j,k*l);X src=x;
          for(int m=0;m<20;m++){
             for(int r=0;r<4;r++)x=advance(p,x,m<p.lag?prev:cmd,V(.00025));
             if(m+1==20-p.rx)src=x;
          }
          R val[6]={src.a,src.v,src.i,x.q,mesh(p,x),x.i};
          for(int i=0;i<8;i++)for(int c=0;c<6;c++)out[((i*k+a)*l+j)*6+c]+=val[c][i]*d[9];
          prev=cmd;
      }
      if(commit){
         R result[8]={x.a,x.v,x.q,x.w,x.i,x.r,x.z,x.h};
         for(int i=0;i<8;i++)for(int c=0;c<8;c++)q[56*i+c]=result[c][i];
      }
    }
 }
}
"""
def library(kind):
    if 'avx512f' not in Path('/proc/cpuinfo').read_text():return n.library(kind)
    n.select(kind)
    code=n.p.CPP.split('FN X record')[0]
    code=code.replace('using R=double;', 'using R=double __attribute__((vector_size(64))); inline R V(double x){return R{x,x,x,x,x,x,x,x};}')
    code=code.replace('R(', 'V(').replace('if(r>1)r=1;', 'r=(r>V(1.))?V(1.):r;')
    code=code.replace('1.e4f,4.f)', '1.e4f,V(4.f))').replace('ab(f),2.f)', 'ab(f),V(2.f))')+TAIL
    so=D/'tmp'/('lanes'+hashlib.sha256(code.encode()).hexdigest()[:14]+'.so')
    if not so.exists():
        f=so.with_suffix('.cpp');f.write_text(code)
        tmp=f.with_suffix('.part')
        sp.run(['g++','-O3','-ffp-contract=off','-std=c++17','-mavx512f','-mprefer-vector-width=512',
                '-shared','-fPIC',str(f),'-o',str(tmp)],check=True)
        tmp.replace(so)
    fn=ct.CDLL(str(so)).next
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5;fn.restype=None
    def checked(nrows,*args):
        if nrows!=8:raise ValueError('The eight-lane kernel accepts one calibrated device only.')
        fn(nrows,*args)
    return checked
def libraries():return {k:library(k)for k in ('base','bend')}
@t.inference_mode()
def run():
    tr.setup(4811)
    model=tr.load(q.spec('joint'),device='cpu')
    vector=libraries();plain={k:n.library(k)for k in ('base','bend')}
    out={};ledger={}
    for tag in ('normal','up','rest60'):
        u,y,plans=[a[1]for a in d.load(tag,['commands','rx','plans']).values()]
        family,p,w,j,c=A.world.bank(tag)
        cal=(family[1],p[1:2],w[1:2],j[1:2],c[1:2])
        agents=[live.Online(model,u[:48],y[:48],cal,libs)for libs in (plain,vector)]
        timing=[[],[]]
        for i in range(48,160):
            result={}
            for k in ((0,1)if i%2==0 else(1,0)):
                engine=agents[k]
                start=live.clock()
                prior=engine.predict_step(u[i]);engine.consume(y[i])
                answer=engine.compare(plans[-1])
                timing[k].append(live.clock()-start)
                result[k]=[prior,engine.weight,answer['y'],answer['guard'],answer['open'],*map(lambda a:a.numpy(),engine.state)]
            for a,b in zip(result[0],result[1]):np.testing.assert_array_equal(a,b)
        for k,key in enumerate(('serial','vector')):
            name=tag+'_'+key
            ledger[name]=np.array(timing[k]);out[name]=live.timing(timing[k])
            print(name,out[name],flush=True)
    f=D/'tmp'/'lanes.npz';co.save(f,**ledger)
    co.write(D/'reports'/'lanes.json',dict(code=[co.sha(__file__),*live.sign()],times=out,sha=co.sha(f),
                simd='avx512f'in Path('/proc/cpuinfo').read_text(),seed=4811,frames=336,exact=True,
                scope='synthetic CPU step and four candidates, no hardware or probe scheduling'))
if __name__=='__main__':
    co.verify()
    with (D/'state'/'simd.lock').open('a')as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
