"""Secondary P1P physics challenge. Fit one inertial transition on source-time history.
No unseen labels or plans used in fitting. CPU only; forecasts are conditional clock means.
"""
import numpy as np,os,ctypes as ct,subprocess as sp,hashlib,json,fcntl
from pathlib import Path
import p1p_score as s
import p1n as n
from p1p_score import D,co,d,fit
CXX=r"""
// Move in the source-time coordinates. lag is total latency, rx=0 here.
FN X tick(Model p, X x, const float* cmd, const float* plan, int time){
 int actual=time-p.lag;
 double u=actual<0?0:(actual<960?cmd[actual/20]:plan[actual/20-48]);
 for(int k=0;k<4;k++)x=advance(p,x,u,.00025);
 return x;
}
FN double loss(X x,const float* obs,int k){
 double a=(x.a-obs[k*3])/.0012,b=(x.v-obs[k*3+1])/.045,c=(x.i-obs[k*3+2])/.03;
 return log1p(.25*a*a)+log1p(.25*b*b)+log1p(.25*c*c);
}
FN Model plant(const double* t){
 return {t[0],t[1],t[2],t[3],t[4],t[5],int(t[6]+.5),0,t[8]};
}
extern "C" void identify(int num,const double* par,const float* cmds,const float* rx,double* best){
#pragma omp parallel for schedule(dynamic,8)
 for(int i=0;i<num;i++){
  Model p=plant(par+9*i);X x={};double sum=0.;
  const float *u=cmds+48*i,*o=rx+i*144;
  double *out=best+3*i;out[0]=1.e9;
  for(int k=0;k<48;k++){
   if(k>=22 && k<=44 && (k%2)==0){
    for(double j:{.0038,.005,.0065,.008,.010,.012,.014,.016,.018,.0195}){
     Model tmp=p;tmp.j=j;X b=x;double cost=sum;
     for(int t=k;t<48;t++){
      for(int q=0;q<20;q++)b=tick(tmp,b,u,nullptr,t*20+q);
      cost+=loss(b,o,t);
      if(cost/144.>out[0])break;
     }
     if(cost/144.<out[0]){out[0]=cost/144.;out[1]=k;out[2]=j;}
    }
   }
   for(int q=0;q<20;q++)x=tick(p,x,u,nullptr,k*20+q);
   sum+=loss(x,o,k);
  }
 }
}
extern "C" void future(int num,const double* par,const float* cmds,const double* best,const float* plans,double* out){
#pragma omp parallel for schedule(static)
 for(int i=0;i<num;i++){
  Model p=plant(par+i*9);X x={};const float* u=cmds+i*48;
  for(int ms=0;ms<960;ms++){
   if(ms==int(best[i*3+1])*20)p.j=best[i*3+2];
   x=tick(p,x,u,nullptr,ms);
  }
  double weight[7]={},total=0.;
  for(int r=0;r<7;r++){
   int tx=p.lag-r;
   if(tx>=1&&tx<=14&&r<=5)weight[r]=((tx==1||tx==14)?.5:1.)*((r==0||r==5)?.5:1.);
   total+=weight[r];
  }
  if(total==0)for(int r=0;r<7;r++)if(p.lag-r>=1&&p.lag-r<=18){weight[r]=1.;total++;}
  for(int a=0;a<4;a++){
   X b=x;const float* v=plans+(i*4+a)*10;
   for(int t=0;t<10;t++){
    double* y=out+((i*4+a)*10+t)*6;
    for(int mm=0;mm<20;mm++)b=tick(p,b,u,v,960+t*20+mm);
    y[0]=b.a;y[1]=b.v;y[2]=b.i;
    X c=b;
    for(int r=0;r<7;r++){
     if(r>0 && p.lag>r)c=tick(p,c,u,v,980+t*20+r-1);
     y[3]+=weight[r]*c.q/total;y[4]+=weight[r]*mesh(p,c)/total;y[5]+=weight[r]*c.i/total;
    }
   }
  }
 }
}
"""
def lib(kind):
    n.select(kind)
    src='#include <initializer_list>\n'+n.p.CPP.split('FN X record')[0]+CXX
    f=D/'tmp'/('shift'+hashlib.sha256(src.encode()).hexdigest()[:15]+'.so')
    if not f.exists():
        fp=f.with_suffix('.cpp');fp.write_text(src)
        tmp=f.with_suffix('.part')
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fopenmp','-fPIC','-shared',str(fp),'-o',str(tmp)],check=True)
        tmp.replace(f)
    obj=ct.CDLL(str(f))
    for fun,k in [(obj.identify,4),(obj.future,5)]:
        fun.argtypes=[ct.c_int]+[ct.c_void_p]*k;fun.restype=None
    return obj
def one(tag,libs):
    raw=d.read(tag,['commands','rx','plans','valid'])
    u,rx,v=[np.ascontiguousarray(raw[k],dtype='f')for k in ('commands','rx','plans')]
    assert np.all(raw['valid']==1)and u.shape[1:]==(48,)and v.shape[1:]==(4,10)
    w,_=s.physics(tag)
    best=w['best'].astype(float)
    base=np.minimum(*[fit.load(k,tag)['cost'].min(1)for k in libs])
    candidates=[]
    for k,F in libs.items():
        par=np.ascontiguousarray(fit.load(k,tag)['first_par'],dtype='d')
        assert par.shape==(len(u),9) and rx.shape==(len(u),48,3)
        result=np.zeros((len(u),3))
        F.identify(len(u),*[x.ctypes.data for x in (par,u,rx,result)])
        candidates.append((result,par,F))
    cost=np.stack([r[0][:,0] for r in candidates])
    selected=cost.argmin(0)
    changed=cost.min(0)+.02<base
    response=best.copy()
    for i,(res,par,F) in enumerate(candidates):
        loc=(selected==i)&changed
        if not loc.any():continue
        rows=[np.ascontiguousarray(z[loc])for z in (par,u,res,v)]
        pred=np.zeros((len(rows[0]),4,10,6))
        F.future(len(pred),*[x.ctypes.data for x in (*rows,pred)])
        response[loc]=pred
    assert np.isfinite(response).all()
    np.testing.assert_array_equal(response[:,1,:2],response[:,3,:2])
    # Only now read hidden channels.
    y=d.read(tag,['truth'])['truth'].astype(float)
    scores,parents=s.score(y,[response],tag in s.PAIRS)
    f=D/'pred'/('shift_'+tag+'.npz')
    co.save(f,prediction=response,changed=changed,**parents)
    print(tag,int(changed.sum()),scores['primary'],flush=True)
    return dict(n=len(u),changed_rows=int(changed.sum()),metrics=scores,sha=co.sha(f))
if __name__=='__main__':
    co.verify()
    with (D/'state'/'switch.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        libs={k:lib(k)for k in ('base','bend')}
        rows={tag:one(tag,libs)for tag in d.TEST}
        co.write(D/'reports'/'switch.json',dict(source=[co.sha(__file__),co.sha(n.__file__),*s.signature()],
              scope='secondary, source-time piecewise inertia fit, no updates to learned models or main tests',rows=rows))
