"""Differentiate the active projection actually used by C. The original solver is an immutable input.
The derivative is local to a fixed active set. Status failures have a zero direction and a zero derivative."""
import ctypes as ct,hashlib,os,fcntl,subprocess as sp
from functools import lru_cache
from mx_flow import SRC,DIR
import numpy as np
import torch
RESERVE=.16
@lru_cache(None)
def module():
    src=(SRC/"dx_activeqp.cpp").read_text()
    old="double* out,double* status){"
    assert src.count(old)==1 and src.count("return 0;")==1
    src=src.replace(old,"double* out,double* status,double* lam,double* U){")
    tail="""
    // Unscaled primal x. C is the lower-triangular factor of H from the last accepted active set.
    double V[K][W];
    for(int k=0;k<W;++k)out[k]=x[k];
    for(int j=0;j<size;++j){
        lam[ids[j]]=dual[j];
        std::copy(row(j),row(j)+W,V[j]);
        for(int l=0;l<j;++l){
            #pragma omp simd
            for(int k=0;k<W;++k)V[j][k]-=C[j][l]*V[l][k];
        }
        for(int k=0;k<W;++k)V[j][k]/=C[j][j];
    }
    for(int j=size-1;j>=0;--j){
        for(int l=j+1;l<size;++l){
            #pragma omp simd
            for(int k=0;k<W;++k)V[j][k]-=C[l][j]*V[l][k];
        }
        for(int k=0;k<W;++k){
            V[j][k]/=C[j][j];
            U[ids[j]*W+k]=V[j][k];
        }
    }
    return 0;"""
    src=src.replace("return 0;",tail)
    src+="""
extern "C" void batch_solve(int n,int m,const double* A,const double* d,double reserve,
                              double* out,double* lam,double* U,double* evidence){
    std::vector<double> b(m);
    for(int t=0;t<n;++t){
        const double *Q=A+t*m*W,*f=d+t*W;
        double *x=out+t*W,*l=lam+t*m,*r=U+t*m*W,*s=evidence+9*t;
        for(int j=0;j<m;++j)b[j]=(dot(Q+j*W,Q+j*W)>1.e-20)?0.:reserve;
        int code=active_direction(m,Q,b.data(),f,reserve,1.,1024,x,s,l,r);
        double station=0.,feas=0.,comp=0.,neg=0.;
        if(!code){
            for(int k=0;k<W;++k){
                double v=x[k]+f[k];
                for(int j=0;j<m;++j)v+=l[j]*Q[j*W+k];
                station=std::max(station,std::abs(v));
            }
            for(int j=0;j<m;++j){
                double v=dot(Q+j*W,x)+reserve-b[j];
                feas=std::max(feas,v);neg=std::max(neg,-l[j]);
                comp=std::max(comp,std::abs(l[j]*(v-1.e-10*l[j])));
            }
            if(!std::isfinite(station+feas+comp+neg)||station>1.e-6||feas>1.e-5||comp>1.e-5||neg>1.e-10)code=5;
        }
        if(code){
            std::fill(x,x+W,0.);std::fill(l,l+m,0.);std::fill(r,r+m*W,0.);
        }
        s[4]=code;s[5]=station;s[6]=feas;s[7]=comp;s[8]=neg;
    }
}"""
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512","-fPIC","-shared"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True)
    dst=root/("wjgrad"+hashlib.sha256((src+str(flags)).encode()).hexdigest()[:20]+".so")
    with (root/"wjgrad.lock").open("a")as fh:
        fcntl.flock(fh,fcntl.LOCK_EX)
        if not dst.exists():
            tmp=dst.with_suffix(f".stage{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(dst)
    fn=ct.CDLL(str(dst)).batch_solve
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,*([ct.c_void_p]*4)]
    fn.restype=None
    return fn
def solve(A,d):
    a=np.ascontiguousarray(A,dtype="d");c=np.ascontiguousarray(-d,dtype="d")
    n,m,l=a.shape
    assert n>=1 and 0<m<500 and l==48 and c.shape==(n,48)
    assert np.isfinite(c).all()and np.isfinite(a).all()
    x=np.zeros_like(c);lam=np.zeros((n,m));r=np.zeros_like(a);e=np.zeros((n,9))
    module()(n,m,a.ctypes.data,c.ctypes.data,RESERVE,*(v.ctypes.data for v in (x,lam,r,e)))
    assert all(np.isfinite(z).all()for z in (x,lam,r,e))
    return x,lam,r,e
class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx,A,d):
        c=A.device
        assert d.device==c and d.dtype==A.dtype
        x,l,u,e=solve(A.detach().cpu().numpy(),d.detach().cpu().numpy())
        copy=lambda t:torch.as_tensor(t,dtype=A.dtype,device=c)
        a,b,v,z=[copy(q)for q in (x,l,u,e)]
        ctx.save_for_backward(A,a,b,v,z[:,4]==0)
        ctx.mark_non_differentiable(z)
        return a,z
    @staticmethod
    def backward(ctx,grad,ignored):
        A,x,lam,U,valid=ctx.saved_tensors
        g=grad*valid[:,None]
        adj=(U@g[...,None]).squeeze(-1)
        v=g-(A.transpose(1,2)@adj[...,None]).squeeze(-1)
        dA=-lam[...,None]*v[:,None]-adj[...,None]*x[:,None]
        return dA,v
def project(A,d):return Project.apply(A,d)
