"""Offline double-precision candidate evaluation. Time is recurrent, only subjects and branches are parallel."""
from base39 import *
import ctypes as ct
import fcntl
from functools import lru_cache
import subprocess as sp
import torch as t
import phase_data39 as phase
from phase_data39 import bank,d,u
from phase_screen39 import sim,laws37,independent
from base37 import UNIT

ROOT=OUT/"feedback"
for sub in ("kernel","analysis","report","data","fit","sim","model","score","choices","audit"):
    (ROOT/sub).mkdir(parents=True,exist_ok=True)
R=ROOT/"report"
STATIC=[Path(q.__file__)for q in (d,u,phase,bank,sim,independent,laws37,u.basic.ref)]
ACTIONS=np.array([0.,.003,-.003,.0075,-.0075,.015,-.015])
C=np.sqrt(.5)
FRONT=np.array([0.,1.,C,-1.,-C,0.,0.,0.])
WAVES=dict(original=d.WAVE,front=FRONT,back=FRONT[::-1].copy())
GAINS=np.array([[.12,0.,0.],[-.12,0.,0.],[0.,.008,0.],[.06,.004,.018]])
SLOTS=(2,7,12,13)
MENUS={"original":list(range(17)),"feedback":[0,*range(17,33)],"both":list(range(33))}
ZEROS=np.zeros((17,3))


def pulse(name):
    y=np.outer(ACTIONS,WAVES[name])
    assert (y[:,[0,7]]==0.).all()and abs(np.diff(y)).max()<=.047
    np.testing.assert_allclose(y.sum(1),0.,atol=1.e-15)
    np.testing.assert_allclose((y**2).sum(1),3.*ACTIONS**2,atol=1.e-16)
    np.testing.assert_array_equal(abs(y).max(1),abs(ACTIONS))
    return y


def menu(goal,which="both"):
    base=phase.candidate(goal,"lead")
    extra=np.repeat(base[:,:,SLOTS],4,2)
    ix=MENUS[which]
    plans=np.concatenate([base,extra],2)[:,:,ix]
    assert plans.shape==(len(goal),2,len(ix),20)
    coeff=np.vstack([ZEROS,np.tile(GAINS,(4,1))])[ix]
    return plans.astype("d"),coeff


def body(kind):
    text=u.code(kind).split("static_assert(sizeof(S)")[0]
    assert "struct S" in text and "static Model after" in text
    replace=u.basic.replace_once
    for symbol in ("S plus(","double mesh(","S rhs(","S frame(","static Model before(","static Model after("):
        text=replace(text,symbol,"__device__ __forceinline__ "+symbol)
    text=text.replace("clamp(","bound39(")
    return r"""
#include <cuda_runtime.h>
template <typename V> __device__ __forceinline__ V bound39(V x,V l,V h){ return x<l?l:(x>h?h:x); }
""" +text


def code(kind):
    return body(kind)+r"""
static_assert(sizeof(S)==10*sizeof(double));
__global__ void feedback(
 int n,int pre,int candidates,int sub,
 const double* param,const S* initial,const double* rx,const double* baseline,
 const double* goal,const double* actions,const double* response,
 const double* noise,const double* units,double* cost,double* trace){
 const int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k>=n*pre*4*candidates)return;
 const int j=k%candidates;
 int ix=k/candidates;
 const int arm=ix%2;ix/=2;
 const int sign=ix%2;ix/=2;
 const int option=ix%pre;ix/=pre;
 const int i=ix,who=i*2+arm, start=(i*pre+option)*2+arm;
 const double *p=param+31*who;
 const Model m0=before(p),m1=after(m0,p);
 S x=initial[start];
 const double *saved=baseline+13*start;
 double q=saved[0],ip=saved[1],ii=saved[2],sp=saved[3],ss=saved[4];
 double gip=saved[9],gii=saved[10],gsp=saved[11],gss=saved[12];
 double a=rx[3*start],v=rx[3*start+1],iq=rx[3*start+2],last=0.;
 const double *gain=response+3*j;
 for(int h=0;h<20;h++){
    int tick=168+h;
    double ref=goal[(2*i+sign)*20+h];
    double off=actions[((2*i+sign)*candidates+j)*20+h];
    double extra=h?bound39(off+gain[0]*(ref-a)-gain[1]*v-gain[2]*iq,-.012,.012):0.;
    // Preserve AB14's stored float32 nominal offsets at their original precision.
    if(h&&gain[0]==0.&&gain[1]==0.&&gain[2]==0.)extra=off;
    double u=ref+.15*(ref-a)-.004*v+extra;
    u=bound39(u,max(-.15,last-.047),min(.15,last+.047));
    Model obj=tick<p[16]?m0:m1;
    if(tick>=p[30]){
       obj.kp=p[24];obj.kd=p[25];obj.speed=p[26];obj.back=p[27];obj.gain=p[28];obj.band=p[29];
    }
    double y[10],grid[6];
    x=obj.frame(x,last,u,tick,sub,y,grid);
    last=u;
    const double *eps=noise+(20*i+h)*3;
    a=nearbyint((y[0]+eps[0])/units[0])*units[0];
    v=nearbyint((y[1]+eps[1])/units[1])*units[1];
    iq=nearbyint((y[2]+eps[2])/units[2])*units[2];
    if(trace){
       double *out=trace+(20*k+h)*7;
       out[0]=u;out[1]=a;out[2]=v;out[3]=iq;out[4]=y[3];out[5]=y[4];out[6]=y[5];
    }
    double e=y[3]-ref;
    q+=e*e;ip=max(ip,abs(y[5]));ii+=y[5]*y[5];sp=max(sp,abs(y[4]));ss+=y[4]*y[4];
    gip=max(gip,grid[0]);gii+=grid[1];gsp=max(gsp,grid[2]);gss+=grid[3];
 }
 double *out=cost+13*k;
 out[0]=1000.*sqrt(q/28.);
 out[1]=ip;out[2]=sqrt(ii/28.);out[3]=sp;out[4]=sqrt(ss/28.);
 out[5]=max(ip,saved[5]);out[6]=sqrt((ii+saved[6])/188.);
 out[7]=max(sp,saved[7]);out[8]=sqrt((ss+saved[8])/188.);
 out[9]=gip;out[10]=sqrt(gii/28.);out[11]=gsp;out[12]=sqrt(gss/28.);
}
extern "C" int feedback39(int n,int pre,int candidates,int sub,
 const double* param,const S* initial,const double* rx,const double* baseline,
 const double* goal,const double* actions,const double* response,
 const double* noise,const double* units,double* cost,double* trace,cudaStream_t stream){
 const int m=n*pre*4*candidates;
 feedback<<<(m+127)/128,128,0,stream>>>(n,pre,candidates,sub,param,initial,rx,baseline,goal,actions,response,noise,units,cost,trace);
 return (int)cudaGetLastError();
}
"""


def source():
    return {**phase.source(),**signed(__file__,*STATIC),
        "gpu_feedback":{kind:hashlib.sha256(code(kind).encode()).hexdigest() for kind in u.KINDS}}


@lru_cache(None)
def kernel(kind):
    assert kind in u.KINDS
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    text=code(kind)
    lib=ROOT/"kernel"/("follow_"+hashlib.sha256((text+arch).encode()).hexdigest()[:24]+".so")
    with (lib.parent/"compile.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(text)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).feedback39
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*12
    return f


def prepare(k,v,h,wave,sub=4):
    cmd=pulse(wave)if isinstance(wave,str)else wave
    assert cmd.shape==(7,8)and not cmd[:,[0,-1]].any()
    return bank.prepare(d.KINDS[k],h["z"],h["x"],cmd,v["cmd"][:,-1],h["noise"],sub)


def values(buffer,history):
    assert buffer.shape[2:]==(2,8,13)and history.shape==(len(buffer),160,6)
    power=lambda x:np.square(x).sum(-1)
    peak=lambda x:np.max(np.abs(x),axis=-1)
    a=[power(buffer[...,4])]
    for h in (6,5):
        a.extend([peak(buffer[...,h]),power(buffer[...,h])])
    for h in (5,4):
        a.extend([peak(history[...,h])[:,None,None],power(history[...,h])[:,None,None]])
    for h in (7,9):
        a.extend([peak(buffer[...,h]),buffer[...,h+1].sum(-1)])
    return np.stack(np.broadcast_arrays(*a),-1)


def run(kind,h,first,goal,movement,gains,sub=4,detail=False):
    n=len(goal)
    P=first["end"].shape[1]
    m=len(gains)
    shape=(n,P,2,2,m)
    assert 0<n*P*4*m<2**27 and sub in (4,8)
    assert first["end"].shape==(n,P,2,10)and goal.shape==(n,2,20)and movement.shape==(n,2,m,20)
    assert gains.shape==(m,3)and h["z"].shape==(n,2,31)and h["noise"].shape==(n,28,3)
    assert not first["body"][...,-1,0].any()and first["sensor"].shape==(n,P,2,8,3)
    assert abs(movement).max()<=.01200001 and not movement[...,0].any()
    start=values(first["body"],h["past"])
    raw=[h["z"],first["end"],first["sensor"][...,-1,:],start,goal,movement,gains,h["noise"][:,8:],UNIT]
    inputs=[t.from_numpy(np.ascontiguousarray(x,"d")).cuda()for x in raw]
    out=t.empty((*shape,13),device="cuda",dtype=t.float64)
    tape=t.empty((*shape,20,7),device="cuda",dtype=t.float64) if detail else None
    ptr=[a.data_ptr()if a is not None else None for a in (*inputs,out,tape)]
    rc=kernel(kind)(n,P,m,sub,*ptr,t.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(rc)
    result=out.cpu().numpy()
    assert np.isfinite(result).all()
    return result,tape.cpu().numpy()if detail else None


def replay(kind,h,first,goal,movement,gains,sub=4):
    n,P,m=len(goal),first["end"].shape[1],len(gains)
    i,p,s,b,j=np.indices((n,P,2,2,m)).reshape(5,-1)
    z=h["z"][i,b]
    x=first["end"][i,p,b]
    packet=first["sensor"][i,p,b,-1]
    earlier=first["body"][i,p,b]
    last=earlier[:,-1,0]
    ref=goal[i,s]
    plan=movement[i,s,j]
    coef=gains[j]
    tape=[]
    commands=[]
    for w in range(20):
        delta=plan[:,w]+coef[:,0]*(ref[:,w]-packet[:,0])-coef[:,1]*packet[:,1]-coef[:,2]*packet[:,2]
        extra=np.clip(delta,-.012,.012) if w else 0.
        if w:
            extra=np.where((coef==0.).all(1),plan[:,w],extra)
        issued,_=laws37.reference_action(laws37.CONTINUE,packet,ref[:,w],0.,last,extra)
        assert abs(issued).max()<=.1500001 and abs(last-issued).max()<=.0470001
        x,y,g,_=u.simulate(kind,z,issued[:,None],x,last,168+w,sub,True)
        packet=u.basic.ref.receive(y[:,0],h["noise"][i,8+w])
        commands.append(np.column_stack((issued,packet,y[:,0,3:6])))
        tape.append(np.column_stack([issued,y[:,0,:6],g[:,0]]))
        last=issued
    full=np.concatenate((earlier,np.stack(tape,1)),1)
    target=np.column_stack((np.zeros((len(i),8)),ref))
    costs=independent.recompute(full,h["past"][i],target)
    np.testing.assert_allclose(sim.costs(full[:,None],target,h["past"][i])[:,0],costs,atol=1.e-9,rtol=0.)
    return costs.reshape(n,P,2,2,m,13),np.stack(commands,1).reshape(n,P,2,2,m,20,7)
