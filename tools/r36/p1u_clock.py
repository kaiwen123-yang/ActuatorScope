"""Exact clock interventions. All sensors stay at their original 50 Hz observation sequence.
This file is a simulator-side labeler and a separate counterexample audit. Never an inference dependency.
"""
import os,sys,hashlib,time,json,fcntl,ctypes as ct,subprocess as sp
from pathlib import Path
import numpy as np
import p1t_data as d
import p1s_risk as C
from p1t_data import co,s,TRAIN,TEST,p
D=co.RUN/'p1u'
for name in ('replay','state','logs','tmp','reports','features','models','resume','pred','score','visible'):
    (D/name).mkdir(parents=True,exist_ok=True)
REG=co.TOP/'experiments/r36/p1u_clock.md'
SRC=d.CXX.split('extern "C" void run(')[0]+r"""
static S shifted(S x,const Model &m0,const Model &m1,int tick,int event,int source,double old,double cmd,int sub,double* out){
  S seen=x;
  double dt=.001/sub;x.shaft=0;
  for(int m=0;m<20;m++){
    bool altered=tick*20+m>=event;
    const Model &a=altered?m1:m0;
    double u=m<a.tx?old:cmd;
    double inertia=altered?a.j2:a.j;
    for(int t=0;t<sub;t++){
      S k1=a.rhs(x,u,inertia),k2=a.rhs(x.plus(k1,.5*dt),u,inertia);
      S k3=a.rhs(x.plus(k2,.5*dt),u,inertia),k4=a.rhs(x.plus(k3,dt),u,inertia);
      x=x.plus(k1,dt/6).plus(k2,dt/3).plus(k3,dt/3).plus(k4,dt/6);
    }
    if(m+1==20-source)seen=x;
  }
  out[0]=seen.a;out[1]=seen.v;out[2]=seen.i;
  out[3]=x.q;out[4]=((tick+1)*20>event?m1:m0).mesh(x);out[5]=x.i;
  return x;
}
extern "C" void certify(int n,int steps,const double* z,const double* u,const double* future,
 const double* nominal_h,const double* nominal_y,double* fields,double* maxerror){
#pragma omp parallel for schedule(static)
 for(int i=0;i<n*7;i++){
   int row=i/7,source=i%7;
   const double* a=z+row*23;
   int delta=source-int(a[7]),event=int(a[16])*20-delta;
   Model m=before(a),afterwards=after(m,a);
   m.tx-=delta;afterwards.tx-=delta;
   if(m.tx<1||m.tx>18||afterwards.tx<1||afterwards.tx>18)continue;
   S x={};double prev=0.;double out[6];double *e=maxerror+i*6;
   for(int t=0;t<160;t++){
     double cmd=u[row*160+t];
     x=shifted(x,m,afterwards,t,event,source,prev,cmd,steps,out);
     for(int k=0;k<3;k++)e[k]=max(e[k],abs(out[k]-nominal_h[(row*160+t)*3+k]));
     prev=cmd;
   }
   for(int b=0;b<8;b++){
     S copy=x;double last=prev;
     for(int j=0;j<10;j++){
       int idx=(row*8+b)*10+j;
       double cmd=future[idx];
       copy=shifted(copy,m,afterwards,160+j,event,source,last,cmd,steps,out);
       for(int k=0;k<3;k++){
         e[k+3]=max(e[k+3],abs(out[k]-nominal_y[idx*3+k]));
         fields[((i*8+b)*10+j)*3+k]=out[3+k];
       }
       last=cmd;
     }
   }
 }
}
"""
def sign():return [co.sha(__file__),co.sha(REG),co.sha(C.__file__),*d.sign()]
def lib():
    so=D/'tmp'/('clocks_'+hashlib.sha256(SRC.encode()).hexdigest()[:16]+'.so')
    with (D/'state'/'compile.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not so.exists():
            src=so.with_suffix('.cpp');src.write_text(SRC)
            tmp=so.with_suffix('.part')
            sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared','-fopenmp',str(src),'-o',str(tmp)],check=True)
            tmp.replace(so)
    fn=ct.CDLL(str(so)).certify
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7;fn.restype=None
    return fn
def feasible(z):
    total=np.column_stack((z[:,6]+z[:,7],z[:,22]+z[:,7])).astype(int)
    lo=np.maximum(0,total.max(1)-18)
    hi=np.minimum(6,total.min(1)-1)
    real=z[:,7].astype(int)
    assert (real>=lo).all()and(real<=hi).all()
    request=np.arange(7)[None]
    return np.clip(request,lo[:,None],hi[:,None]),(request>=lo[:,None])&(request<=hi[:,None])
def alternatives(z,u,plans,noise,steps=4):
    h,y=d.simulate(z,u,plans,sub=steps)
    n=len(z);nominal=y[:,2]
    target=np.zeros((n,7,8,10,3));gap=np.zeros((n,7,6))
    args=[np.ascontiguousarray(v,dtype='d')for v in (z,u,plans[:,2],h[:,:,:3],nominal[...,:3],target,gap)]
    lib()(n,steps,*[v.ctypes.data for v in args])
    clipped,valid=feasible(z)
    assert np.isfinite(target).all()and np.isfinite(gap).all()
    # Bit identity before quantization also proves identity after adding the same noise and rounding.
    assert not gap[valid].any(),np.max(gap,axis=(0,1))
    orig=z[:,7].astype(int)
    np.testing.assert_array_equal(nominal[...,3:6],target[np.arange(n),orig])
    observed=np.rint((h[:,:,:3]+noise)/p.UNIT)*p.UNIT
    waves=target[np.arange(n)[:,None],clipped]
    return waves,valid,observed,nominal[...,:6],gap.max((0,1))
def effect(w):
    rms=lambda v:np.sqrt(np.mean(v.astype(float)**2,-1))
    i=w[...,2];s=w[...,1]
    z=np.stack([-1000*rms(w[...,0]),abs(i).max(-1),rms(i),abs(s).max(-1),rms(s)],-1)
    return z-z[...,:1,:]
def stats(w,valid,real):
    z=effect(w)
    g=z[...,0]
    bad=(z[...,1:]>1.e-7).any(-1)
    ok=(g>.01)&~bad
    all_ok=ok.all(1);some=ok.any(1)
    amb=bad.any(1)&~bad.all(1)
    actual=ok[np.arange(len(real)),real]
    power=np.where(all_ok,g.min(1),0.).max(1)
    a=valid.sum(1)
    return dict(histories=len(w),parents=len(w)//2,placements=int(valid.sum()),more_than_one=int((a>1).sum()),
        any_good=int(some.any(1).sum()),observed_good=int(actual.any(1).sum()),all_good=int(all_ok.any(1).sum()),
        only_ambiguous=int((some.any(1)&~all_ok.any(1)).sum()),burden_sign_flip=int(amb.any(1).sum()),
        useful_sign_flip=int((some&~all_ok).any(1).sum()),worst_best_mrad=float(power.mean()))
def path(k):return D/'replay'/(k+'.npz')
def load(k):
    f=path(k);meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['sha']==co.sha(f)and meta['version']==sign()and meta['name']==k
    with np.load(f,allow_pickle=False)as box:return {name:box[name]for name in box.files}
def write(k,raw,version,expected=None):
    f=path(k)
    if f.with_suffix('.json').exists():load(k);return
    z,u,v,e=raw[:4]
    w,b,rx,nominal,gap=alternatives(z,u,v,e)
    if expected is not None:
        np.testing.assert_array_equal(u.astype('f'),expected['commands'])
        np.testing.assert_array_equal(v.astype('f'),expected['plans'])
        np.testing.assert_array_equal(rx.astype('f'),expected['rx'])
        np.testing.assert_array_equal(nominal.astype('f'),expected['truth'][:,2])
    w=w.astype('f')
    real=z[:,7].astype('i1')
    np.testing.assert_allclose(effect(w)[np.arange(len(w)),real],C.signal(nominal.astype('f')),atol=2.e-11)
    summary=stats(w,b,real)
    co.save(f,w=w,valid=b,origin=real)
    co.write(f.with_suffix('.json'),dict(name=k,version=sign(),input=version,sha=co.sha(f),gap=gap.tolist(),result=summary))
    print('SAME SENSORS',k,summary['parents'],summary['placements'],summary['burden_sign_flip'],time.strftime('%T'),flush=True)
def one(k):
    if k in s.TRAIN:
        par,u,v,e,*_=s.sample(k)
        raw=(d.extend(par),u,v,e)
    else:raw=d.draw(k)
    write(k,raw,d.rawsha(k),d.read(k,['commands','rx','plans','truth']))
def example():
    par,u,v,e,*_=s.sample('joint',410302,4096)
    r=slice(2586,2588)
    z=d.extend(par[r]);u=u[r];v=v[r];e=e[r]
    result={}
    for sub in (4,8,16):
        w,b,rx,nominal,gap=alternatives(z,u,v,e,sub)
        signal=effect(w)
        result[str(sub)]=dict(gap=gap.tolist(),first_action_four=signal[0,:,4].tolist(),
           all_valid=b.tolist(),acceptable=((signal[...,0]>.01)&(signal[...,1:]<=1e-7).all(-1)).tolist(),
           waveform=w[0,:,[0,4]].transpose(1,0,2,3).tolist())
        # Independent replay for the fixed arm with the original unshifted-event simulator.
        params=np.repeat(z[:1],7,0);params[:,6]=17-np.arange(7);params[:,22]=params[:,6];params[:,7]=np.arange(7)
        check=d.simulate(params,np.repeat(u[:1],7,0),np.repeat(v[:1],7,0),sub)[1]
        np.testing.assert_array_equal(check[:,2,:,:,3:6],w[0])
    co.write(D/'reports'/'example.json',dict(version=sign(),group=410302,parent=1293,original=[13,4],
           history_steps=160,alternatives=8,future_steps=10,refinement=result))
    print('EXAMPLE',np.round(signal[0,:,4,3],6),flush=True)
def main():
    co.verify()
    with (D/'state'/'labels.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        example()
        keys=('pilot','valid',*TRAIN,'cal','check',*TEST)
        for k in keys:one(k)
        co.write(D/'state'/'labels.json',dict(version=sign(),digests={k:co.sha(path(k))for k in keys}))
if __name__=='__main__':main()
