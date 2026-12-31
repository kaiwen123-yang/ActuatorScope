"""Finite model-set check before any information decision. Never read any test realization here."""
from mx_wlbase import ROOTS,COUNT,STEP,which,blocks,FILES,mesh,PRE,bank,DIR,dep,verify,result,Task,export,np,torch,time,Path,os,sys,json
from we_bank import K,ct,cuda,call,sp,lru_cache,hashlib,SRC,fcntl,FLAGS
G=FILES+("wl_sparse.cu","mx_wlvalid.py",DIR/"wlbase/summary/done.json")
@lru_cache(None)
def lib():
    path=SRC/"wl_sparse.cu"
    tag=hashlib.sha256(path.read_bytes()+(SRC/"we_axis.cu").read_bytes()+str(FLAGS).encode()).hexdigest()[:20]
    root=DIR.parent/"kernel";so=root/("wl"+tag+".so")
    with (root/"wl.lock").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(".build"+str(os.getpid()))
            sp.run(["/usr/local/cuda/bin/nvcc",*FLAGS,str(path),"-o",str(tmp)],check=True)
            tmp.replace(so)
    v=ct.CDLL(str(so));v.eliminate.argtypes=[ct.c_int]*2+[ct.c_void_p]*7+[ct.c_int]
    return v
def base(r,j):
    return dict(np.load(verify(DIR/"wlbase"/which(r,j))/"options.npz"))
def evaluate(batch,extra,density=80,check=False):
    x=batch["settings"];N=len(x);old=batch["old"];M=len(extra)
    prepare=PRE[old][:,None];tail=old%7
    q=bank(x,prepare,extra,density)[2]
    idx=torch.arange(N,device="cuda")
    limit=q[idx,0,:,torch.as_tensor(tail.copy(),device="cuda"),:3].contiguous()
    assert limit.shape==(N,M,3)
    b=np.repeat(np.arange(N),batch["counts"])
    p=PRE[batch["pre"]];h=K[batch["tail"]]
    assert len(b)==len(p)==len(h)and len(b)*M<2**30
    out=torch.empty((len(p),M),dtype=torch.uint8,device="cuda")
    call(lib().eliminate,len(b),M,cuda(b),cuda(x),cuda(p),cuda(h),limit,cuda(extra),out,density)
    res=out.amax(1).cpu().numpy()
    same=(batch["pre"]==old[b])&(batch["tail"]==tail[b])
    assert np.count_nonzero(same)==N and not res[same].any()
    if check:
        ii=np.arange(min(20,len(p)))
        Y=bank(x[b[ii]],p[ii,None],extra,density)[2]
        s=Y[torch.arange(len(ii),device='cuda'),0,:,torch.as_tensor(batch["tail"][ii],device="cuda"),:3]
        v=(s>limit[b[ii]]+1.e-7)
        assert torch.equal(out[:len(ii)],v[:,:,0].byte()+2*v[:,:,1].byte()+4*v[:,:,2].byte())
    return res>0,len(p)*M+N*M*49
def run(r,j,out):
    start=time.perf_counter();orig=base(r,j)
    keys=("pre","tail","cost")
    ids=np.arange(len(orig["pre"]));idx=ids
    parent=np.repeat(np.arange(STEP),orig["counts"])
    masks=[np.ones(len(ids),bool)];N=0
    for stage,worlds in enumerate(mesh()):
        q=dict(orig,counts=np.bincount(parent[idx],minlength=STEP))
        q.update({k:q[k][idx]for k in keys})
        failed,count=evaluate(q,worlds,check=(not j and stage==0));N+=count
        idx=idx[~failed]
        masks.append(np.isin(ids,idx))
    allowed=np.stack(masks,1)
    assert not (allowed[:,1:]&~allowed[:,:-1]).any()
    np.savez(out/"allowed.npz",allowed=allowed)
    result(dict(root=r,first=j,n=STEP,counts=allowed.sum(0).tolist(),calls=N,
        seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    rows=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in blocks()]
    counts=np.sum([q["counts"]for q in rows],axis=0)
    result(dict(n=sum(q["n"]for q in rows),stages=(0,225,825,1149),
          retained=counts.tolist(),simulated=sum(q["calls"]for q in rows),
          peak_mb=max(q["peak_mb"]for q in rows)))
def plan():
    jobs={which(r,j):Task("mx_wlvalid.py",(r,j),files=G+(DIR/"wlbase"/which(r,j)/"done.json",),gpu=5200)for r,j in blocks()}
    jobs["summary"]=Task("mx_wlvalid.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
