"""P1M. CPU RK4 independent teachers, sampled once per 20 ms. No device access."""
import os,ctypes as c,subprocess as sp,fcntl,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import common as co
import p1g_plant as p
D=co.RUN/'p1jo'
for name in ('state','logs','data','tmp','models','scores','pred','reports','resumes'):
    (D/name).mkdir(exist_ok=True,parents=True)
BLOCK=8192
# Training uses independently seeded blocks. The first blocks form nested subsets.
TAGS={**{f't{i:02}':(395000+i,BLOCK,0) for i in range(64)},
     'pilot':(395090,256,0),'valid':(395091,2048,0),'stream':(395092,128,7),
     **{f'm{i}':(395100+i,1024,i) for i in range(1,9)},'joint2':(395109,1024,7)}
TEST=tuple('m'+str(i)for i in range(1,9))+('joint2',)
CXX=r"""
#include <cmath>
#include <algorithm>
using namespace std;
struct S{
 double a,v,q,w,i,r,z,h,g,shaft;
 S plus(S b,double d)const{
 return {a+d*b.a,v+d*b.v,q+d*b.q,w+d*b.w,i+d*b.i,r+d*b.r,
 z+d*b.z,h+d*b.h,g+d*b.g,shaft+d*b.shaft};}
};
struct Model{
 double j,k,b,c,f,l,tx,rx,eta,asym,hard,third,coupling,pole,limit,j2,change,drag;
 double mesh(S x)const{
 double e=x.a-x.q;
 double d=e-clamp(e,-b*(1-asym),b*(1+asym));
 double scale=1+hard*min(4.,d*d*1.e4);
 return k*d*scale+c*min(1.,abs(d)/.0006)*(x.v-x.w);
 }
 S rhs(S x,double u,double inertia)const{
 double torque=mesh(x);
 double r=(22.*(x.r-x.a)-.17*x.v)/.60;
 double slip=abs(x.w),rel=l/(1.+100*x.w*x.w);
 double dry=f*((1-eta)*x.z+eta*((1-third)*x.h+third*x.g));
 dry*=1+coupling*min(2.,abs(torque))*(.6+.4*inertia/.012);
 return {x.v,(.6*x.i-torque-.025*x.v)/.00145,
 x.w,(torque-.055*x.w-dry-drag*x.w*slip)/inertia,
 800.*(clamp(r,-limit,limit)-x.i)-12*x.v,pole*(u-x.r),
 (x.w-slip*x.z)/.014-rel*x.z,(x.w-slip*x.h)/.045-.13*rel*x.h,
 (x.w-slip*x.g)/.006-.45*rel*x.g*abs(x.g),torque};
 }
 S frame(S x,double old,double cmd,int k,int sub,double *y)const{
 double inertia=k<change?j:j2;
 S source=x; double dt=.001/sub;
 x.shaft=0;
 for(int m=0;m<20;m++){
 double u=m<tx?old:cmd;
 for(int t=0;t<sub;t++){
 S a=rhs(x,u,inertia),b1=rhs(x.plus(a,.5*dt),u,inertia);
 S c1=rhs(x.plus(b1,.5*dt),u,inertia),d=rhs(x.plus(c1,dt),u,inertia);
 x=x.plus(a,dt/6).plus(b1,dt/3).plus(c1,dt/3).plus(d,dt/6);
 }
 if(m+1==20-int(rx))source=x;
 }
 y[0]=source.a;y[1]=source.v;y[2]=source.i;y[3]=x.q;y[4]=mesh(x);y[5]=x.i;
 y[6]=x.a;y[7]=x.v;y[8]=x.w;y[9]=x.shaft/.02;
 return x;
 }
};
extern "C" void run(int n,int len,int sub,double* par,double* u,double* future,double* history,double* target){
#pragma omp parallel for schedule(static)
 for(int row=0;row<n;row++){
 double *p=par+row*18;
 Model a={p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],p[14],p[15],p[16],p[17]};
 S x={}; double old=0;
 for(int t=0;t<len;t++){
 double cmd=u[row*len+t];
 x=a.frame(x,old,cmd,t,sub,history+(row*len+t)*10);
 old=cmd;
 }
 for(int j=0;j<4;j++){
 double *plan=future+(row*4+j)*10;
 S branch=x;
 for(int t=0;t<10;t++)branch=a.frame(branch,t?plan[t-1]:old,plan[t],len+t,sub,target+((row*4+j)*10+t)*10);
 }
 }
}
"""
def simulate(z,u,v,sub=4):
    lib=D/'tmp'/('m'+hashlib.sha256(CXX.encode()).hexdigest()[:16]+'.so')
    with (D/'state'/'compile').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not lib.exists():
            a=lib.with_suffix('.cpp');a.write_text(CXX)
            temp=lib.with_suffix('.part')
            sp.run(['g++','-ffp-contract=off','-std=c++17','-O3','-shared','-fPIC','-fopenmp',str(a),'-o',str(temp)],check=True)
            temp.replace(lib)
    n,l=u.shape
    assert z.shape==(n,18) and v.shape==(n,4,10) and sub>0
    h=np.empty((n,l,10));y=np.empty((n,4,10,10))
    fn=c.CDLL(str(lib)).run
    fn.restype=None;fn.argtypes=[c.c_int]*3+[c.c_void_p]*5
    args=[np.ascontiguousarray(a,dtype=np.float64)for a in (z,u,v,h,y)]
    fn(n,l,sub,*[a.ctypes.data for a in args])
    assert np.isfinite(y).all() and np.isfinite(h).all() and abs(y).max()<200
    return h,y

def sample(tag):
    seed,n,m=TAGS[tag]
    gen=np.random.default_rng(seed)
    U=lambda a,b:gen.uniform(a,b,n)
    # Baseline in-support. Stress axes change independently. No group identifier sent to predictors.
    z=np.column_stack([U(.004,.014),U(42,156),U(.0009,.008),U(.08,.34),U(.025,.19),
        U(.15,4.2),np.rint(U(1,14)),np.rint(U(0,5)),U(.02,.65),
        np.zeros((n,4)),np.full(n,120.),np.full(n,2.6),np.zeros(n),np.full(n,500.),np.zeros(n)])
    if m==0:
        on=lambda :(U(0,1)<.62)
        x=on();z[:,9]=x*U(-.23,.23);z[:,10]=x*U(.05,.45)
        z[:,11]=on()*U(.15,.70)
        x=on();z[:,12]=x*U(.15,.8);z[:,17]=x*U(.001,.012)
        x=on();z[:,13]+=x*U(-26,28);z[:,14]+=x*U(-.56,.28)
        z[:,0]=U(.0038,.016);z[:,2]=U(.0006,.009)
        z[:,6]=np.rint(U(1,16));z[:,7]=np.rint(U(0,6))
        z[:,16]=np.where(U(0,1)<.32,gen.integers(17,42,n),500)
    if m in (1,7):z[:,0]=U(.016,.019)
    if m in (2,7):
        z[:,9]=gen.choice([-1.,1.],n)*U(.24,.36);z[:,10]=U(.48,.82);z[:,2]=U(.006,.010)
    if m in (3,7):z[:,11]=U(.72,.95);z[:,8]=U(.68,.87);z[:,5]=U(4.3,6.3)
    if m in (4,7):z[:,12]=U(.82,1.22);z[:,17]=U(.013,.022);z[:,10]=np.maximum(z[:,10],.4)
    if m in (5,7):
        z[:,13]=U(72,92);z[:,14]=U(1.64,1.99);z[:,6]=np.rint(U(12,18));z[:,7]=np.rint(U(3,6))
    z[:,15]=z[:,0]
    if m in (0,6) or tag=='stream':
        z[:,15]=U(.004,.016)if m==0 else U(.016,.0195)
        if m==6:z[:,16]=gen.integers(25,44,n)
        if tag=='stream':z[:,16]=gen.integers(58,146,n);z[:,15]=U(.004,.010)
    if m==8:z[:,8]=gen.choice([0.,.2,.4,.6,.8],n)
    blocks=[]
    for _ in range(6 if tag=='stream' else 1):
        t=np.arange(48);col=lambda a:a[:,None]
        drive=col(U(.028,.083))*np.sin(col(U(.37,1.33))*t+col(U(-1,1)))+col(U(.026,.108))*np.sin(t*.22+.5)
        stop=gen.integers(23,36,n);resume=gen.integers(38,47,n)
        sign=gen.choice([-1.,1.],n)
        peak=U(.012,.099)
        pos=np.where((t>=col(gen.integers(1,4,n)))&(t<col(stop)),drive,0.)
        pos+=col(peak*sign)*np.maximum(0,(t+1-col(resume))/col(48-resume))
        blocks.append(pos)
    u=np.concatenate(blocks,1)
    s=np.arange(10);a=col(U(.018,.081)*sign)
    reverse=-a*np.exp(-s/col(U(2.5,4.)))
    v=np.stack([reverse*0,reverse,reverse*col(U(1.35,1.94)),reverse+.82*a*((s>=2)&(s<5))],1)
    eps=gen.normal(size=(*u.shape,3))*p.SIGMA
    return z,u,v,eps,stop,resume
def path(tag):return D/'data'/(tag+'.npz')
def stamp(tag):return [co.sha(__file__),*p.src(),*TAGS[tag]]
def read(tag,fields=None):
    f=path(tag)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['sig']==stamp(tag) and meta['sha']==co.sha(f) and meta['tag']==tag
    with np.load(f,allow_pickle=False)as q:return {k:q[k]for k in (fields or q.files)}
def make(tag):
    if path(tag).with_suffix('.json').exists():read(tag,['commands']);return
    start=time.monotonic()
    z,u,v,eps,stop,resume=sample(tag)
    h,y=simulate(z,u,v)
    np.testing.assert_array_equal(y[:,1,:2],y[:,3,:2])
    rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
    data=dict(commands=u,rx=rx,valid=np.ones_like(rx),plans=v,truth=y,cut=h[:,-1],params=z,
              rest=resume-stop)
    if tag=='stream':data['history_label']=h
    f=path(tag)
    co.save(f,**{k:a.astype('f')for k,a in data.items()})
    meta=dict(sig=stamp(tag),sha=co.sha(f),tag=tag,n=len(z))
    co.write(f.with_suffix('.json'),meta)
    print(tag,len(z),round(time.monotonic()-start,2),meta['sha'][:12],flush=True)
def pilot():
    z,u,v,e,*_=sample('pilot')
    h,y=simulate(z,u,v)
    h2,y2=simulate(z,u,v,8)
    check=v.copy();check[:,:,6:]*=-2
    np.testing.assert_array_equal(simulate(z,u,check)[1][:,:,:6],y[:,:,:6])
    z,u,v,*_=sample('m8')
    k,w=simulate(z,u,v)
    base=z[:,:9].copy();base[:,8]/=.32
    a,b=p.simulate(base[:,None].copy(),u,v)
    exact=float(abs(b[:,0,:,:,:6]-w[...,:6]).max())
    # legacy reference uses float literals in the double-precision path
    stats=dict(n=len(h),m8_n=len(z),reference_max=exact,
       convergence_q_max_mrad=float(abs(y[...,3]-y2[...,3]).max()*1000),
       convergence_q_rms_mrad=float(np.sqrt(np.mean((y[...,3]-y2[...,3])**2))*1000),
       max_tau_discretization_Nm=float(abs(y[...,4]-y2[...,4]).max()))
    print(stats,flush=True)
    assert exact<1.e-5 and stats['convergence_q_rms_mrad']<.02
    co.write(D/'reports'/'pilot.json',dict(code=co.sha(__file__),**stats))
def main():
    co.verify()
    with (D/'state'/'teacher.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot()
        names=['pilot','valid',*TEST,'stream',*[f't{i:02}'for i in range(64)]]
        for tag in names:make(tag)
        seen=set()
        for tag in names:
            a=read(tag,['commands'])['commands']
            before=len(seen)
            seen.update(hashlib.sha256(r.tobytes()).digest()for r in a)
            assert len(seen)==before+len(a)
        co.write(D/'state'/'teachers.json',dict(rows=len(seen),train=BLOCK*64,
           files={k:json.loads(path(k).with_suffix('.json').read_text()) for k in names},
           generator=co.sha(__file__)))
if __name__=='__main__':main()
