"""Independent simulation-side service. Predictions get only packets, announced schedules and nominal calibration."""
from we_bank import (torch,np,GRID,NOISE,DIR,SRC,ct,call,cuda,sp,fcntl,os,hashlib,lru_cache,FLAGS,bank)
REPEAT=8
COUNT=39
DENSE=160
PANELS={"unseen":np.arange(8),"endpoints":np.arange(4),"interior":np.arange(4,8),
         "outside":np.arange(8,12),"support":np.arange(12,39),"all":np.arange(39)}
def plant(r,j,n):
    rng=np.random.default_rng([r,j,62956])
    J,D=rng.uniform(.95,1.05,size=(2,n,12))
    m=rng.uniform(0.,1.,size=(n,12));m[:,:4]=(0.,1.,0.,1.)
    width=np.full_like(m,.12);time=np.full_like(m,.006)
    width[:,8:]=(.09,.09,.15,.15);time[:,8:]=(.0055,.0065,.0055,.0065)
    lut=np.stack((J,D,m,width,time),-1)
    worlds=np.concatenate([lut,np.broadcast_to(GRID,(n,27,5))],axis=1)
    noise=rng.normal(size=(n,COUNT,REPEAT,8))*np.tile(NOISE,4)
    return worlds,noise
@lru_cache(None)
def body():
    nvcc="/usr/local/cuda/bin/nvcc"
    src=SRC/"wf_sensor.cu"
    key=hashlib.sha256(src.read_bytes()+(SRC/"we_axis.cu").read_bytes()+str(FLAGS).encode()).hexdigest()[:20]
    root=DIR.parent/"kernel"
    path=root/("wf"+key+".so")
    with (root/"wf.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".build"+str(os.getpid()))
            sp.run([nvcc,*FLAGS,str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    h=ct.CDLL(str(path))
    h.prefix_only.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
    return h
def acquire(r,j,data,pre):
    n,p=pre.shape[:2]
    world,e=plant(r,j,n)
    assert data.shape==(n,5)and pre.shape==(n,p,5)and world.shape==(n,COUNT,5)
    new=lambda:torch.empty((n,p,COUNT,8),device="cuda",dtype=torch.float64)
    scratch,readings,state=new(),new(),new()
    call(body().prefix_only,n,p,COUNT,DENSE,cuda(data),cuda(pre),cuda(world),scratch,readings,state)
    return readings[:,:,:,None,:]+cuda(e)[:,None]
def truth(r,j,data,pre):
    w,e=plant(r,j,len(data))
    h,t,v=bank(data,pre,w,DENSE)
    return h[:,:, :,None,:]+cuda(e)[:,None],t,v
