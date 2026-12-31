"""Single-actuator programs with 3 commanded intervals of braking, another 4, then 4 of stopping.
Reuse the original integrator and sign conventions. The action grid is in natural lexicographic order."""
from we_bank import (DIR,SRC,PRE,K,GRID,cuda,bank,ct,call,lru_cache,hashlib,os,sp,fcntl,FLAGS,torch,np)
from mx_wwissue import INDEX
from mx_wiguard import mesh
from mx_wfsearch import NOMINAL
from mx_wiread import generated
from wf_sim import DENSE,REPEAT,NOISE
from wl_feedback import continuation
from mx_flow import verify
from mx_ws7prep import ROOTS,STEP,COUNT,which,S
ROOTS0=(4310031,4310032)
F=S+("ws7_grid.py","we_axis.cu","mx_wwissue.py","mx_wiread.py","wf_sim.py","wl_feedback.py",
      "mx_wfsearch.py","mx_wiguard.py",DIR/"wwbase/summary/done.json")
@lru_cache(None)
def build():
    text=(SRC/"we_axis.cu").read_text()
    p=text[:text.index("__global__ void head(")]
    assert p.count("if(t<=4){readings")==1
    p=p.replace("if(t<=4){readings","if(t<=11){readings")
    p+="""
__global__ void pair7(int n,int m,int L,const double* a,const double* p,const double* w,
                             R* B,double* history){
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=n*m*49)return;
    int i=h/49, d=i/m;
    const double* r=a+5*d;const double* u=p+5*d;const double* z=w+5*i;
    double stage[8];double* signal=history+h*22;
    R v={0.,r[4],r[3]*z[1]+.04*r[4],0.,0.,0.,0.,(r[2]*r[4]+r[3]+.04*r[4])/r[1]};
    v=sub(v,r,z,L,u,u[4],1,5,signal,stage);
    v=sub(v,r,z,L,nullptr,-1.5+.5*((h/7)%7),6,8,signal,stage);
    B[h]=sub(v,r,z,L,nullptr,-1.5+.5*(h%7),9,12,signal,stage);
}
__global__ void charge7(int n,int m,int L,const double* a,const double* w,const R* B,double* cost){
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=n*m*343)return;
    int i=h/343;
    R v=sub(B[h/7],a+5*(i/m),w+5*i,L,nullptr,-1.5+.5*(h%7),13,16,nullptr,nullptr);
    cost[4*h]=1000.*sqrt(v.err/16.);cost[4*h+1]=sqrt(v.E/16.);cost[4*h+2]=v.peak;cost[4*h+3]=v.slew;
}
}
extern "C" int triple7(int n,int m,int L,const double* a,const double* p,const double* w,
                      void* B,double* history,double* cost) {
    pair7<<<(n*m*49+127)/128,128>>>(n,m,L,a,p,w,static_cast<R*>(B),history);
    charge7<<<(n*m*343+127)/128,128>>>(n,m,L,a,w,static_cast<R*>(B),cost);
    return (int)cudaDeviceSynchronize();
}
"""
    key=hashlib.sha256((p+str(FLAGS)).encode()).hexdigest()[:20]
    main=DIR.parent/"kernel";dest=main/("ws7"+key+".so")
    with (main/"ws7.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            tmp=dest.with_suffix(".build"+str(os.getpid()))
            source=tmp.with_suffix(".program"+str(os.getpid())+".cu")
            try:
                source.write_text(p)
                sp.run(["/usr/local/cuda/bin/nvcc",*FLAGS,str(source),"-o",str(tmp)],check=True)
                tmp.replace(dest)
            finally:source.unlink(missing_ok=True)
    p=ct.CDLL(str(dest));p.triple7.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
    return p
def triple(x,pre,w,steps):
    n=len(x)
    if w.ndim==2:w=np.broadcast_to(w,(n,*w.shape)).copy()
    m=w.shape[1]
    assert w.shape==(n,m,5)and pre.shape==(n,5)and 0<n*m*343<2**27
    out=lambda *size:torch.empty((n,m,7,7,*size),dtype=torch.float64,device="cuda")
    A=out(8);H=out(22);V=out(7,4)
    call(build().triple7,n,m,steps,cuda(x),cuda(pre),cuda(w),A,H,V)
    assert torch.isfinite(H).all()and torch.isfinite(V).all()
    return H,V
def same(V):
    idx=torch.arange(7,device="cuda")
    return V[:,:,idx,idx].flatten(2,3).index_select(2,torch.as_tensor(np.argsort(INDEX.ravel()),device="cuda"))
def origin(r,j,h):
    g="wwbase"if r in ROOTS0 else "ws7prep"
    assert r in ROOTS+ROOTS0
    p=verify(DIR/g/which(r,j))
    return dict(np.load(p/(which(r,h)+".npz")))
def priority(x,old):
    m=bank(x,PRE[:28],GRID,40)[2]
    g=torch.arange(28,device="cuda")
    p=m.index_select(2,torch.as_tensor(NOMINAL,device="cuda"))
    ref=p.mean(2)[:,g,g%7,0].argmin(1)
    assert np.array_equal(ref.cpu().numpy(),old)
    return p[:,g,0,g%7,3].amax(-1)
def boundary(d,w,steps,cap,check=False):
    x=d["params"];n=len(x);idx=torch.arange(n,device="cuda")
    H,V=triple(x,PRE[d["pre"]],w,steps)
    ref=bank(x,PRE[d["old"]][:,None],w,steps)[2]
    base=ref[idx,0,:,torch.as_tensor(d["old"]%7,device="cuda"),:3]
    ok=(V[:,0,...,3]<=cap[:,None,None,None]+1.e-12)
    for k in range(3):ok&=(V[...,k]<=base[:,:,k,None,None,None]+1.e-7).all(1)
    err=0.
    if check:
        f,_,v=bank(x,PRE[d["pre"]][:,None],w,steps)
        err=float(max((f[:,0]-H[:,:,0,0,:8]).abs().max(),(v[:,0]-same(V)).abs().max(),
              (H[:,:,:,:,:14]-H[:,:,:,:1,:14]).abs().max(),(H[:,:,:,:,:10]-H[:,:,:1,:1,:10]).abs().max()))
        assert err<1.e-9,err
    return ok,err
def admissible(d,full=True):
    cap=priority(d["params"],d["old"])
    a,gap=boundary(d,GRID,40,cap,True)
    b,err=boundary(d,GRID,80,cap,True)
    ok=a&b;keep=[int(ok.sum())];tot=2*len(GRID);gap=max(gap,err)
    if full:
        for v in mesh():
            for i in range(0,len(v),128):
                q=v[i:i+128]
                ok&=boundary(d,q,80,cap)[0];tot+=len(q)
            keep.append(int(ok.sum()))
        idx=torch.arange(7,device="cuda")
        raw=ok[:,idx,idx].flatten(1)[:,np.argsort(INDEX.ravel())]
        np.testing.assert_array_equal(raw.cpu().numpy(),d["valid"])
    assert ok.flatten(1).any(1).all()
    return ok.cpu().numpy(),keep,gap,tot*343*len(cap)
def noise(r,h,n):
    w,v=generated(r,h,n)
    t=np.random.default_rng([r,h,63371]).normal(size=(*v.shape[:-1],14))*np.tile(NOISE,7)
    return w,cuda(np.concatenate((v,t),-1))
def packets(r,h,d):
    w,e=noise(r,h,len(d["params"]))
    H=triple(d["params"],PRE[d["pre"]],w,DENSE)[0]
    return H,e
def stamp(H,e,first=None,second=None):
    # Return only the packets under the control that has been committed so far.
    if first is None:return H[:,:,0,0,None,:8]+e[...,:8]
    n,q=first.shape[:2];P=torch.arange(n,device="cuda")[:,None,None,None]
    I=torch.arange(32,device="cuda")[None,None,:,None]
    if second is None:return H[P,I,first,0,8:14]+e[:,None,...,8:14]
    return H[P,I,first,second,14:]+e[:,None,...,14:]
