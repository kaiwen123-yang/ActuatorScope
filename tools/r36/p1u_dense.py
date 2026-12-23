"""Optional dense RK4 burden reference for clock-equivalent trajectories.
Only summary fields leave the simulator. Dense signals never enter the predictor.
"""
import os,sys,time,fcntl,json,subprocess as sp,hashlib,ctypes as ct
import numpy as np
import p1u_clock as clock
from p1u_clock import D,d,co,s,C
(D/'dense').mkdir(exist_ok=True)
EXT=clock.SRC.split('extern "C" void certify')[0]+r"""
extern "C" void measure(int n,int sub,const double* z,const double *u,const double *future,
        double *summaries,double *at_samples){
#pragma omp parallel for schedule(static)
 for(int i=0;i<n*7;i++){
   int row=i/7,source=i%7;
   const double* a=z+row*23;
   int delta=source-int(a[7]),event=int(a[16])*20-delta;
   Model m0=before(a),m1=after(m0,a);
   m0.tx-=delta;m1.tx-=delta;
   if(m0.tx<1||m0.tx>18||m1.tx<1||m1.tx>18)continue;
   S state={};double prev=0.,temp[6];
   for(int k=0;k<160;k++){
     double cmd=u[row*160+k];
     state=shifted(state,m0,m1,k,event,source,prev,cmd,sub,temp);prev=cmd;
   }
   for(int b=0;b<8;b++){
     S x=state;double old=prev;double *out=summaries+(i*8+b)*7;
     double dt=.001/sub;
     // Closed interval [0,200 ms]. Trapezoidal RMS. At a constitutive discontinuity, include
     // both one-sided magnitudes in the maximum and integrate each side in its own subinterval.
     int point=0;
     for(int j=0;j<10;j++){
       double cmd=future[(row*8+b)*10+j];
       for(int m=0;m<20;m++){
         bool altered=3200+20*j+m>=event;
         const Model &model=altered?m1:m0;
         double J=altered?model.j2:model.j;
         double v=m<model.tx?old:cmd;
         for(int k=0;k<sub;k++){
           double t0=model.mesh(x);
           S k1=model.rhs(x,v,J),k2=model.rhs(x.plus(k1,.5*dt),v,J);
           S k3=model.rhs(x.plus(k2,.5*dt),v,J),k4=model.rhs(x.plus(k3,dt),v,J);
           S y=x.plus(k1,dt/6).plus(k2,dt/3).plus(k3,dt/3).plus(k4,dt/6);
           double t1=model.mesh(y);
           out[0]+=.5*(x.q*x.q+y.q*y.q);
           if(abs(x.i)>out[1]){out[1]=abs(x.i);out[5]=double(point)/sub;}
           if(abs(y.i)>out[1]){out[1]=abs(y.i);out[5]=double(point+1)/sub;}
           out[2]+=.5*(x.i*x.i+y.i*y.i);
           if(abs(t0)>out[3]){out[3]=abs(t0);out[6]=double(point)/sub;}
           if(abs(t1)>out[3]){out[3]=abs(t1);out[6]=double(point+1)/sub;}
           out[4]+=.5*(t0*t0+t1*t1);
           x=y;point++;
         }
       }
       double *sampling=at_samples+((i*8+b)*10+j)*3;
       sampling[0]=x.q;sampling[1]=((161+j)*20>event?m1:m0).mesh(x);sampling[2]=x.i;
       old=cmd;
     }
     out[0]=1000.*sqrt(out[0]/point);out[2]=sqrt(out[2]/point);out[4]=sqrt(out[4]/point);
   }
 }
}
"""
def sign():return [co.sha(__file__),*clock.sign()]
def lib():
    name=D/'tmp'/('dense_'+hashlib.sha256(EXT.encode()).hexdigest()[:12]+'.so')
    with (D/'state'/'dense_lib.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not name.exists():
            src=name.with_suffix('.cpp');src.write_text(EXT)
            tmp=name.with_suffix('.part')
            sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fopenmp','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
            tmp.replace(name)
    fn=ct.CDLL(str(name)).measure
    fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*5;fn.restype=None
    return fn
def simulate(z,u,f,steps=4):
    n=len(z)
    assert z.shape==(n,23)and u.shape==(n,160)and f.shape==(n,3,8,10)
    dense=np.zeros((n,7,8,7));labels=np.zeros((n,7,8,10,3))
    args=[np.ascontiguousarray(a,dtype='d')for a in (z,u,f[:,2],dense,labels)]
    lib()(n,steps,*[v.ctypes.data for v in args])
    assert np.isfinite(dense).all()and np.isfinite(labels).all()
    address=clock.feasible(z)[0]
    return dense[np.arange(n)[:,None],address],labels[np.arange(n)[:,None],address]
def difference(dense):
    z=dense[...,:5]-dense[...,:1,:5]
    z[...,0]*=-1.
    return z
def summarize(w,dense,real):
    z=clock.effect(w);v=difference(dense)
    bad=(z[...,1:]>1e-7).any(-1)
    blow=(v[...,1:]>1e-7).any(-1)
    good=~bad&(z[...,0]>.01)
    safe=~blow&(v[...,0]>.01)
    ready=good&safe
    index=np.arange(len(real))
    count=lambda a:int(a.any(1).sum())
    return dict(n=len(real),observed_only=count(good[index,real]),observed_dense=count(safe[index,real]),
        sampled_robust=count(good.all(1)),dense_robust=count(safe.all(1)),both_robust=count(ready.all(1)),
        sampled_good_but_dense_violation=count((good&blow)[index,real]),
        dense_good_but_sampled_violation=count((safe&bad)[index,real]),
        dense_sign_flip=count(blow.any(1)&~blow.all(1)),sampled_sign_flip=count(bad.any(1)&~bad.all(1)))
def example():
    z,u,f,e,*_=s.sample('joint',410302,4096)
    k=slice(2586,2588);z=d.extend(z[k]);u=u[k];f=f[k]
    examples={}
    for sub in (4,8,16):
        tile,fields=simulate(z,u,f,sub)
        gold=clock.alternatives(z,u,f,e[k],sub)[0]
        np.testing.assert_array_equal(fields,gold)
        examples[str(sub)]=dict(perturbations=difference(tile)[0,:,4].tolist(),
           curves=tile[0][:,[0,4]].tolist(),factual=tile[0,4].tolist())
    co.write(D/'reports'/'dense_case.json',dict(code=sign(),parent=1293,steps=examples))
    print('DENSE',np.round(difference(tile)[0,:,4],6),flush=True)
def path(k):return D/'dense'/(k+'.npz')
def load(k):
    m=json.loads(path(k).with_suffix('.json').read_text())
    assert m['code']==sign()and m['sha']==co.sha(path(k))and m['input']==co.sha(clock.path(k))
    with np.load(path(k),allow_pickle=False)as a:return a['dense']
def one(k,z,u,f):
    if path(k).with_suffix('.json').exists():load(k);return
    predicted=clock.load(k)
    summary,samples=simulate(z,u,f)
    np.testing.assert_array_equal(samples.astype('f'),predicted['w'])
    r=summarize(predicted['w'],summary,predicted['origin'])
    co.save(path(k),dense=summary)
    co.write(path(k).with_suffix('.json'),dict(code=sign(),sha=co.sha(path(k)),input=co.sha(clock.path(k)),results=r))
    print('DENSE',k,r['n'],r['sampled_robust'],r['both_robust'],time.strftime('%T'),flush=True)
def main():
    co.verify()
    with (D/'state'/'dense.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        example()
        if 'demo'in sys.argv:return
        keys=('pilot','valid',*d.TRAIN,'cal','check',*d.TEST)
        for k in keys:
            while not clock.path(k).with_suffix('.json').exists():
                if 'follow'not in sys.argv or (sp.run(['tmux','has-session','-t','=as-p1ulabels'],capture_output=True).returncode and not clock.path(k).with_suffix('.json').exists()):raise RuntimeError(k)
                time.sleep(8)
            if k in s.TRAIN:
                z,u,f,*_=s.sample(k);z=d.extend(z)
            else:z,u,f,*_=d.draw(k)
            one(k,z,u,f)
        co.write(D/'state'/'dense.json',dict(code=sign(),digests={k:co.sha(path(k))for k in keys}))
if __name__=='__main__':main()
