"""Causal mode-conditioned inference, replay, and common future feedback."""
from common import *
import b4_model as m,b3_stream as sample,b3_roll as flow,b2_fork as f,b2_cuda as gpu,b2_plant as b,b2_data as data
from functools import lru_cache
import sys,math,torch as t
ROOT=b.HOME/"mode_live"
ROOT.mkdir(exist_ok=True)
REGIMES=("physical",*m.MODES)
def src():return [*m.src(),*sample.src(),sha(Path(__file__))]
import ctypes as ct,fcntl,subprocess
@lru_cache(1)
def kernel():
    arch="".join(map(str,t.cuda.get_device_capability()))
    code=sample.source().replace("id%w==60","id%w==0")
    check(code.count("id%w==0")==1,"central readout")
    lib=b.HOME/("onboard_"+arch+"_"+hashlib.sha256(code.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a")as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(f".{os.getpid()}.part");cu=lib.with_suffix(".cu");cu.write_text(code)
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+arch,"--shared","-Xcompiler","-fPIC",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    fn=ct.CDLL(str(lib)).history
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*7;fn.restype=ct.c_int
    return fn

def live(d,z,c,y,sd,k):
    n=len(z);end=36+2*k
    check(y.shape==(n,end,2),"received prefix")
    d,z,c,y,sd=[q.double().contiguous()for q in (d,z,c,y,sd)]
    # Integrate only the central world and the 32 symmetric perturbations using the double sensor kernel.
    cloud=z[:,None]+d.new_tensor(m.geom.Layout.grid)[None]
    raw=d.new_zeros(n,33,60,2);state=d.new_empty(n,33,3);mirror=d.new_empty(n,10)
    block=[d,cloud,c,raw,state,mirror]
    check(all(q.is_contiguous()and q.is_cuda and q.dtype==t.float64 for q in block),"layout")
    code=kernel()(n,33,360+k*20,*[q.data_ptr()for q in block],t.cuda.current_stream().cuda_stream)
    check(code==0,"integration")
    scale=(sd.square()+z.new_tensor(b.QUANT).square()/12).sqrt()
    e=z.new_zeros(n,60,2)
    e[:,:end]=(y-raw[:,0,:end])/scale[:,None]
    J=((raw[:,1:17]-raw[:,17:])/(2*m.geom.Layout.epsilon)/scale[:,None,None]).flatten(2)
    r=e.flatten(1)
    weight=5./(4.+r.square())
    jw=J*weight[:,None]
    prec=d.new_tensor(m.geom.PREC)
    H=jw@J.transpose(1,2)+prec.diag()
    rhs=(jw@(r[:,None]+z[:,None]@J).transpose(1,2)).squeeze(2)
    mask=d.new_tensor(m.MASK)
    P=H[:,None]*mask[:,:,None]*mask[:,None,:]+t.diag_embed(1.-mask)
    g=rhs[:,None]*mask
    L=t.linalg.cholesky_ex(P).L
    I=t.eye(16,device=z.device,dtype=z.dtype)
    Linv=t.linalg.solve_triangular(L,I,upper=False)
    cov=Linv.transpose(-1,-2)@Linv
    mu=(cov@g[...,None]).squeeze(-1)
    sig=cov.diagonal(dim1=-2,dim2=-1).sqrt()
    det=L.diagonal(dim1=-2,dim2=-1).log().sum(-1)*2.
    value=.5*((mu*g).sum(-1)-det+(prec.log()*mask).sum(-1))
    evidence=value-value.amax(1,keepdim=True)
    C=t.linalg.inv_ex(H).inverse
    width=C.diagonal(dim1=-2,dim2=-1).sqrt()
    response=C/width[:,:,None]
    corr=response/width[:,None]
    impact=response@J
    signed=impact*(weight*r)[:,None]
    tau=t.arange(60,device=z.device)
    bins=t.stack([tau<12,(tau>=12)&(tau<24),(tau>=24)&(tau<36),
                (tau>=36)&(tau<end-2),(tau>=36)&(tau>=end-2)&(tau<end)],-1).double()
    group=lambda val:(val.reshape(n,16,60,2).transpose(2,3).reshape(n*32,60)@bins).reshape(n,16,10)
    local=t.stack([group(signed).asinh(),group(impact.square()).log1p()],3)
    extra=e[:,end-1].asinh().half().float()
    event=t.cat([d/d.new_tensor([.0012,.006,125.,.28,.65,22.,.18,1100.,240.,2.5,.08,3.,1.]),
             sd/d.new_tensor([.001,.03]),z,mirror/d.new_tensor([.06,1.,.06,1.,1.,.06,1.,360.,360.,40.]),extra],1)
    return (event.float(),local.half().float(),width.float(),corr.half().float(),
           mu.float(),sig.float(),evidence.float()),cov
class Memory:
    def __init__(self):self.step=0
    def receive(self,ctx,z,k):
        check(self.step==k and set(ctx)=={"d","y","sd","step","reference","c"},"prefix")
        obs=sample.trace(ctx["c"],ctx["y"])
        features,cov=live(ctx["d"],z,ctx["c"],ctx["y"],ctx["sd"],k)
        if not k:
            self.rows=[x.new_zeros(len(z),12,*x.shape[1:]) for x in features]
            self.rows[2].fill_(1.);self.rows[5].fill_(1.)
        for slot,value in zip(self.rows,features):slot[:,k]=value
        self.step+=1
        return [obs,self.rows[0],ctx["d"][:,12],*self.rows[1:]],cov
@lru_cache(16)
def design(size,salt):
    # The same open stratified points are used for all methods and all conditions.
    generator=np.random.default_rng([44284,salt])
    cols=[np.arange(size)]+[generator.permutation(size)for _ in range(16)]
    u=(np.stack(cols,-1)+.5)/size
    return t.as_tensor(u,dtype=t.float32,device="cuda")
def cloud(laws,cov,size,salt=0,independent=False):
    # Select mode and seed jointly with their actual mixture weights.
    n=len(cov)
    m0=t.stack([q[0]for q in laws],2).exp()/len(laws)
    node=design(size,salt)
    idx=(node[None,:,0:1]>=m0.flatten(1).cumsum(1)[:,None]).sum(-1).clamp(max=6*len(laws)-1)
    mode=idx//len(laws)
    row=t.arange(n,device=cov.device)[:,None]
    mu,sd=[t.stack([a[j] for a in laws],2).flatten(1,2)[row,idx]for j in (1,2)]
    if independent:u=node[None,:,1:].expand(n,-1,-1)
    else:
        # Gaussian copula over truncated marginals. Inactive coordinates will be set to exactly zero.
        scale=cov.diagonal(dim1=-2,dim2=-1).sqrt()
        corr=cov/(scale.unsqueeze(-1)*scale.unsqueeze(-2))
        L=t.linalg.cholesky_ex(corr+1.e-8*t.eye(16,device=cov.device)).L.float()
        normals=t.special.ndtri(node[:,1:])
        u=t.special.ndtr((L[row,mode]@normals[None,:,:,None]).squeeze(-1))
    location,width,F0,mass,mean=m.trunc(mu,sd)
    x=F0[...,0]+mass*u
    x=t.where(x>F0[...,1],x+F0[...,2]-F0[...,1],x)
    actual=(location+width*t.special.ndtri(x.clamp(1.e-7,1.-1.e-7))).clamp(-1.,1.)
    active,gap=m.constants(cov.device)
    samples=t.where(actual>=0,t.maximum(actual,gap),t.minimum(actual,-gap))*active[mode]
    return samples.contiguous(),mode
def current(method,nets,x,k):
    rows=[model(*x)for model in nets] if method!="physical" else [m.physical(x)]
    return [tuple(v[:,k].contiguous()for v in q)for q in rows]
def posterior(variants):
    return t.stack([m.predict(law)for law in variants]).mean(0)
def load(method,seed=0):
    check(method in REGIMES and seed in (0,*data.SEEDS),"settings")
    return [] if method=="physical" else [m.ready(method,s)for s in data.SEEDS if seed in (0,s)]
class Policy:
    def __init__(self,method,rule,nets,size,salt):
        self.method,self.rule=method,rule
        self.nets,self.size,self.salt=nets,size,salt
        self.history=Memory();self.records=[]
    def __call__(self,ctx,z,k,orig,mode):
        x,cov=self.history.receive(ctx,z,k)
        laws=current(self.method,self.nets,x,k)
        mean=posterior(laws)
        p=t.stack([r[0].exp()for r in laws]).mean(0)
        if self.rule=="point":
            worlds=mean[:,None]
        elif self.rule=="interval":
            worlds,_,_,_=flow.quadrature(ctx,mean,k,self.size)
        else:
            worlds,classes=cloud(laws,cov,self.size,self.salt,self.rule=="independent")
        world=f.r.deterministic(ctx,worlds,360+20*k)
        state=world["x"]
        scores,_=flow.run_virtual(ctx,z,k,worlds,state)
        changes=flow.relative(scores,orig)
        price=changes.amax(1)if self.rule=="robust"else changes.mean(1)
        self.records.append(t.cat([mean,p,worlds.std(1,correction=0)],1))
        return flow.elect(price,orig),price,p.amax(1),abs(p.sum(1)-1.)
def path(tag,i,method,rule,size=8,salt=0,seed=0):
    return ROOT/f"{tag}_{method}_{rule}_{size}_{salt}_{seed}_{i:05d}.npz"
def stamp(tag,i,method,rule,size,salt,seed):
    files=[] if method=="physical" else [sha(m.path(method,s))for s in data.SEEDS if seed in (0,s)]
    return np.array([*src(),*f.stamp(tag,i),method,rule,str(size),str(salt),str(seed),*files])
@t.inference_mode()
def batch(tag,method,rule,size,salt,seed,start,end,stride,combine):
    verify();m.base.old.setup(4101,.155)
    check(tag in ("dev","cal","pilot") and 0<=start<end<=b.SPLITS[tag][1],"seen only")
    check(size in (8,16,32) and rule in ("point","interval","avg","robust","independent"),"rule")
    check(stride%32==0 and start%32==0 and 0<combine<=12 and (rule=="point" or combine*size<=24),"batch")
    tic=time.monotonic()
    args=(method,rule,size,salt,seed)
    nets=load(method,seed)
    jobs=[]
    for i in range(start,end,stride):
        target=path(tag,i,*args)
        if target.exists():
            with np.load(target)as q:np.testing.assert_array_equal(q["sig"],stamp(tag,i,*args))
        else:jobs.append(i)
    for j in range(0,len(jobs),combine):
        indices=jobs[j:j+combine]
        inputs=tuple(np.concatenate(x)for x in zip(*[f.inputs(tag,i)for i in indices]))
        policy=Policy(method,rule,nets,size,salt)
        results=flow.live(inputs,method,policy=policy)
        results["prob_error"]=results.pop("err")
        results["max_p"]=results.pop("active")
        results["belief"]=t.stack(policy.records,1).cpu().numpy()
        check(np.isfinite(results["belief"]).all(),"finite estimates")
        for h,i in enumerate(indices):
            save(path(tag,i,*args),sig=stamp(tag,i,*args),**{key:a[h*192:(h+1)*192]for key,a in results.items()})
        print(tag,*args,indices,round(time.monotonic()-tic,1),t.cuda.max_memory_allocated()//2**20,flush=True)
@t.inference_mode()
def test():
    verify();m.base.old.setup(4101,.12)
    inputs=f.inputs("dev",0)
    pub,priv,z=f.state(inputs)
    d,_,ref,sd,_,step,_=inputs
    obs=m.base.take(m.dataset("dev",smoke=True),slice(None))
    sensor=Memory()
    results=[];cmd=ref.copy()
    for k in range(12):
        z,a,_,_=f.control(pub,z,k)
        rows,C=live(f.double(d),z,f.double(cmd),pub["y"],f.double(sd),k)
        for key,r in zip((1,3,4,5,6,7,8),rows):
            t.testing.assert_close(r,obs[key][:,k],atol=.00025,rtol=.002)
        x,cov=sensor.receive(pub,z,k)
        u=current("physical",[],x,k)
        states,classes=cloud(u,cov,16)
        mask,gap=m.constants(z.device)
        check(bool((abs(states)>=mask[classes]*gap).all()) and bool((abs(states)<=1).all()),"support")
        check(bool(((classes==5)==(pub["d"][:,12:13]>.5)).all()),"mode")
        q=current("physical",[],obs[:m.FEATURES],k)
        effect=(posterior(q)-posterior(u)).abs()
        results.append(float(effect.max()))
        print(k,results[-1],float(effect.mean()),flush=True)
        changed=pub["c"].clone();changed[:,36+2*k:]=.25
        alt,co=live(pub["d"],z,changed,pub["y"],pub["sd"],k)
        for r,ix in zip(alt,(1,3,4,5,6,7,8)):
            t.testing.assert_close(r,x[ix][:,k],atol=0,rtol=0)
        t.testing.assert_close(cov,co,atol=0,rtol=0)
        delta=pub["step"]*z.new_tensor([0.,-1.,1.,-2.,2.])[a]
        cmd[:,36+2*k:38+2*k]+=delta.cpu().numpy()[:,None]
        f.apply(pub,priv,k,delta)
    check(max(results)<.005,"stream precision")
    print("online tests passed",flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":test()
    else:batch(*sys.argv[1:4],*map(int,sys.argv[4:]))
