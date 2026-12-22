"""Batch CUDA integrator for the B2 model. PyTorch owns memory and stream; no device commands."""
from common import *
import b2_plant as b
import re,subprocess,ctypes as ct,sys,fcntl
import torch as t
from functools import lru_cache

def source():
    stub=b.SRC.split('struct Plant {')[1].split('extern "C"')[0]
    code="struct Plant {"+stub
    for token in ("double shaft(","void deriv(","void ms(","World(","Plant at(","void reset(","void add(","void set(","void fill("):
        code=code.replace(" "+token," __device__ "+token)
    code=code.replace("clamp(req,-imax,imax)","fmin(imax,fmax(-imax,req))")
    code+=r"""
__device__ void pack(const State& h,double* o){
 for(int k=0;k<7;k++)o[k]=h.x[k];
 o[7]=h.all.ip;o[8]=h.all.sp;o[9]=h.all.i2;o[10]=h.all.s2;o[11]=h.all.sat;
 o[12]=h.job.ip;o[13]=h.job.sp;o[14]=h.job.i2;o[15]=h.job.s2;o[16]=h.job.sat;
 o[17]=h.mse;o[18]=h.peak;
}
__device__ void loadState(State& h,const double* o){
 for(int k=0;k<7;k++)h.x[k]=o[k];
 h.all.ip=o[7];h.all.sp=o[8];h.all.i2=o[9];h.all.s2=o[10];h.all.sat=o[11];
 h.job.ip=o[12];h.job.sp=o[13];h.job.i2=o[14];h.job.s2=o[15];h.job.sat=o[16];
 h.mse=o[17];h.peak=o[18];
}
__global__ void advance(int n,int w,int sub,int start,int end,const double* d,const double* u,const double* c,
 const double* reference,const double* initial,double* out,double* obs){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n*w)return;
 int row=j/w;
 const double* cmd=c+row*60; const double* nom=d+row*13;
 World model(nom,u+j*16,nom[12]>0);
 State h;
 if(start>0)loadState(h,initial+j*19);
 for(int tick=start;tick<end;tick++){
    if(tick==240)model.reset(h.x);
    Plant a=model.at(tick);
    int lag=tick-a.lag;
    h.ms(a,lag<0?0:cmd[lag/10],reference[row*60+tick/10],tick,sub);
    if(tick%10==9){
       int idx=(j*((end-start)/10)+(tick-start)/10)*2;
       obs[idx]=h.x[0];obs[idx+1]=h.x[4];
    }
 }
 pack(h,out+j*19);
}
__global__ void forecast(int n,int w,int cnt,int sub,int tick0,const double* d,const double* u,
 const double* c,const double* reference,const double* initial,const double* offsets,double* out){
 long j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n*w*cnt)return;
 int world=j/cnt,row=world/w,k=j%cnt;
 const double* cmd=c+row*60; const double* nom=d+row*13;
 World model(nom,u+world*16,nom[12]>0);
 State h;loadState(h,initial+world*19);
 for(int tick=tick0;tick<600;tick++){
    Plant a=model.at(tick);
    int idx=(tick-a.lag)/10;
    double val=cmd[idx];
    if(idx>=tick0/10)val+=offsets[(row*cnt+k)*24+idx-36];
    h.ms(a,val,reference[row*60+tick/10],tick,sub);
 }
 h.fill(out+j*14);
}
extern "C" int move_batch(int n,int w,int sub,int a,int z,const double* d,const double* u,
 const double* c,const double* r,const double* x,double* o,double* y,cudaStream_t st){
 advance<<<(n*w+127)/128,128,0,st>>>(n,w,sub,a,z,d,u,c,r,x,o,y);return (int)cudaGetLastError();
}
extern "C" int forks(int n,int w,int k,int sub,int a,const double* d,const double* u,
 const double* c,const double* r,const double* x,const double* offsets,double* out,cudaStream_t st){
 forecast<<<(n*w*k+127)/128,128,0,st>>>(n,w,k,sub,a,d,u,c,r,x,offsets,out);return (int)cudaGetLastError();
}
"""
    code=code.replace("double","float")
    code=re.sub(r"(?<![\w.])(\d+\.\d*|\.\d+)(?![\w.])",r"\1f",code)
    return "#include <cuda_runtime.h>\n#include <math.h>\n"+code

@lru_cache(maxsize=1)
def kernels():
    cap="".join(str(k) for k in t.cuda.get_device_capability())
    src=source()
    so=b.HOME/("cuda_"+cap+"_"+hashlib.sha256(src.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            inp=so.with_suffix(".cu");inp.write_text(src)
            temp=so.with_suffix(f".{os.getpid()}.part")
            subprocess.run([os.environ.get("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+cap,"--shared","-Xcompiler","-fPIC",str(inp),"-o",str(temp)],check=True)
            temp.replace(so)
    lib=ct.CDLL(str(so))
    for f in (lib.move_batch,lib.forks):
        f.argtypes=[ct.c_int]*5+[ct.c_void_p]*8;f.restype=ct.c_int
    return lib

def invoke(fn,args,arrays):
    ptr=[]
    for a in arrays:
        if a is not None:
            check(a.is_cuda and a.is_contiguous() and a.dtype==t.float32,"CUDA ABI")
            ptr.append(a.data_ptr())
        else:ptr.append(None)
    err=fn(*args,*ptr,t.cuda.current_stream().cuda_stream)
    check(err==0,"CUDA status "+str(err))

def advance(d,u,c,start=0,end=360,initial=None,reference=None,sub=2):
    n,w,h=u.shape
    check(h==16 and d.shape==(n,13) and c.shape==(n,60) and 0<=start<end<=600 and not(start%10 or end%10),"move")
    if start:check(initial.shape==(n,w,19),"state")
    reference=c if reference is None else reference
    check(reference.shape==c.shape and sub>=2,"reference")
    o=u.new_empty(n,w,19);y=u.new_empty(n,w,(end-start)//10,2)
    invoke(kernels().move_batch,[n,w,sub,start,end],[d,u,c,reference,initial,o,y])
    return o,y
def predict(d,u,c,x,menu,start=360,reference=None,sub=2):
    n,w,h=u.shape;k=menu.size(1)
    reference=c if reference is None else reference
    check(h==16 and d.shape==(n,13) and c.shape==reference.shape==(n,60) and x.shape==(n,w,19),"fork")
    check(360<=start<600 and start%10==0 and menu.shape==(n,k,24) and sub>=2,"menu")
    out=u.new_empty(n,w,k,14)
    invoke(kernels().forks,[n,w,k,sub,start],[d,u,c,reference,x,menu,out])
    return out
def tensor(x):return t.as_tensor(x,dtype=t.float32,device="cuda").contiguous()

def checks():
    verify();b.function()
    t.set_num_threads(1)
    raw=b.draws(380001,0,32);f=np.arange(32)%6
    dn,zn,cn=b.apply_case(raw,f,np.arange(32)%4)
    grid=b.actions(raw["step"])
    d,z,c,m=map(tensor,(dn,zn[:,None],cn,grid))
    # Test the CPU model on the same rounded device inputs, and pull selected feedback histories.
    h,_,y,obs=b.run(d.cpu().numpy(),z[:,0].cpu().numpy(),c.cpu().numpy(),m.cpu().numpy(),feedback=True)
    x,meas=advance(d,z,c)
    a,first=advance(d,z,c,end=240)
    a,last=advance(d,z,c,240,360,a)
    t.testing.assert_close(x,a,rtol=0,atol=0)
    t.testing.assert_close(t.cat([first,last],2),meas,rtol=0,atol=0)
    y0=predict(d,z,c,x,m)
    t.testing.assert_close(y0.flip(2),predict(d,z,c,x,m.flip(1)),rtol=0,atol=0)
    err=abs(y0[:,0].cpu().numpy()-y).max((0,1))
    he=abs(meas[:,0].cpu().numpy()-h).max((0,1))
    print("cpu-cuda",err,he,flush=True)
    check(he[0]<1e-5 and he[1]<.0002 and err[0]<.002 and err[1]<.0002 and err[3]<.0002,"CPU agreement")
    edited=c.clone();edited[:,36:]=t.randn_like(edited[:,36:])
    t.testing.assert_close(advance(d,z,edited)[0],x,rtol=0,atol=0)
    # Emulate committed commands, compare with a single prediction and independently computed observations.
    edit=c.clone();edit[:,36:]+=m[:,18]
    y1,post=advance(d,z,edit,360,400,x,c)
    final=predict(d,z,edit,y1,t.zeros_like(m[:,:1]),400,c)
    t.testing.assert_close(final[:,:,0],y0[:,:,18],rtol=0,atol=0)
    np.testing.assert_allclose(post[:,0].cpu().numpy(),obs[:,18,:4],atol=.0002)
    print("prefix, reset, future isolation, ordering and feedback consistency OK",flush=True)

if __name__=="__main__":checks()
