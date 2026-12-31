"""Compute observations only through the eleventh packet for an already committed braking coefficient.
The first four observations select the braking coefficient. A stop change cannot alter the first twelve commands."""
from we_bank import DIR,SRC,NOISE,ct,cuda,call,fcntl,lru_cache,np,sp,torch,os,hashlib,FLAGS
from mx_wiread import generated
from wf_sim import DENSE
@lru_cache(None)
def library():
    u=(SRC/"we_axis.cu").read_text()
    begin=u.index("__global__ void head(")
    u=u[:begin]
    assert u.count("if(t<=4){readings")==1
    u=u.replace("if(t<=4){readings","if(t<=11){readings")
    u+="""
__global__ void follow(int n,int b,int m,int L,int r,const double* param,const double* world,
                  const double* pre,const double* actions,double* y) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n*b*m*r)return;
    int arm=k/(m*r), device=arm/b, mech=(k/r)%m;
    const double *a=param+5*device,*w=world+5*(device*m+mech),*p=pre+5*arm;
    R z={0.,a[4],a[3]*w[1]+.04*a[4],0.,0.,0.,0.,(a[2]*a[4]+a[3]+.04*a[4])/a[1]};
    double states[8];double* readings=y+22*k;
    z=sub(z,a,w,L,p,p[4],1,5,readings,states);
    sub(z,a,w,L,nullptr,actions[k],6,11,readings,states);
}
}
extern "C" int readnext(int n,int b,int m,int L,int r,const double* data,const double* world,
        const double* pre,const double* actions,double* history){
    follow<<<(n*b*m*r+127)/128,128>>>(n,b,m,L,r,data,world,pre,actions,history);
    return (int)cudaDeviceSynchronize();
}
"""
    tag=hashlib.sha256((u+str(FLAGS)).encode()).hexdigest()[:20]
    root=DIR.parent/"kernel";target=root/("wlseq"+tag+".so")
    with (root/"wl.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not target.exists():
            tmp=target.with_suffix(".build"+str(os.getpid()))
            cu=tmp.with_suffix(".src"+str(os.getpid())+".cu")
            try:
                cu.write_text(u)
                sp.run(["/usr/local/cuda/bin/nvcc",*FLAGS,str(cu),"-o",str(tmp)],check=True)
                tmp.replace(target)
            finally:cu.unlink(missing_ok=True)
    z=ct.CDLL(str(target));z.readnext.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
    return z
def sensor(data,world,pre,brake,steps):
    n,b,m,r=brake.shape
    assert data.shape==(n,5)and world.shape==(n,m,5)and pre.shape==(n,b,5)
    y=torch.empty((n,b,m,r,22),device="cuda",dtype=torch.float64)
    call(library().readnext,n,b,m,steps,r,cuda(data),cuda(world),cuda(pre),cuda(brake),y)
    assert torch.isfinite(y).all()
    return y
def continuation(data,pre,brake,r,j):
    n=len(data)
    w,z=generated(r,j,n)
    extra=np.random.default_rng([r,j,63371]).normal(size=(*z.shape[:-1],14))*np.tile(NOISE,7)
    y=sensor(data,w,pre,brake,DENSE)
    return y+cuda(np.concatenate([z,extra],-1))[:,None]
