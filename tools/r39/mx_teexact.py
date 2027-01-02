"""Closed-form two-law value of a controllable observation channel. No sampled true future is priced."""
from mx_uaprice import (ROOTS,COUNT,STEP,DIR,TOP,Task,verify,dep,assets,result,export,torch,material,grid,
                        GRID,DENSE,AF,which,pieces,setup,Path,os,sys,json,np)
from ye_price import NOISE,cuda
from mx_exact import expected,unit
from scipy.stats import binomtest
SCALES=(.5,1.,2.,4.,8.)
TIMES=(4,5,6,7)
F=AF+("mx_teexact.py","mx_exact.py","mx_axis.py","mx_uaval.py","zk_pool.py","qx_queue.py",
      TOP/"experiments/r39/te_plan.md",DIR/"uaval/summary/done.json")
def envelope(C,allowed):
    a,b=C.unbind(1)
    da=a[...,None]-a[...,None,:];db=b[...,None]-b[...,None,:]
    valid=allowed[...,None,:]
    k=torch.arange(a.shape[-1],device=a.device)
    tie=(da==0)&(db==0)&(k[:,None]>k[None,:])
    dominated=valid&(((da>=0)&(db>=0)&((da>0)|(db>0)))|tie)
    cut=da.abs().clamp_min(1.e-280).log()-db.abs().clamp_min(1.e-280).log()
    lo=cut.masked_fill(~(valid&(da>0)&(db<0)),-torch.inf).amax(-1)
    hi=cut.masked_fill(~(valid&(da<0)&(db>0)),torch.inf).amin(-1)
    keep=allowed&~dominated.any(-1)&(lo<hi)
    blind,tail=(.5*(a+b)).masked_fill(~allowed,torch.inf).min(-1)
    clair=C.masked_fill(~allowed[:,None],torch.inf).amin(-1).mean(1)
    return lo,hi,keep,blind,tail,clair,allowed.any(-1)
def integrate(env,d,value,location=None):
    lo,hi,keep,blind,t,perfect,valid=env
    z=d<=1.e-12
    if location is None:location=torch.stack((-.5*d*d,.5*d*d),1)
    h=d[:,None,:,None].clamp_min(1.e-12);loc=location[...,None]
    cdf=torch.special.ndtr
    p=cdf((hi[:,None]-loc)/h)-cdf((lo[:,None]-loc)/h)
    p*=keep[:,None]
    same=torch.nn.functional.one_hot(t,num_classes=49).double()
    p=torch.where(z[:,None,:,None],same[:,None]*valid[:,None,:,None],p)
    gap=float((p.sum(-1)-valid[:,None].double()).abs().max())
    assert gap<2.e-10
    return (value*p).sum(-1).mean(1).masked_fill(~valid,torch.inf),gap,p
def gather(y,u):return y.gather(1,u[:,None]).squeeze(1)
def best(v,default):
    q,p=v.min(1)
    return torch.where(gather(v,default)-q>1.e-9,p,default)
def compute(d,mask,check=False):
    allowed=torch.as_tensor(mask,device="cuda")
    H,c=grid(d,GRID[[12,14]],40);L,r=grid(d,GRID[[12,14]],DENSE)
    C=c[...,0].flatten(3);V=r[...,0].flatten(3)
    B=envelope(C,allowed);lo,hi,keep,blind,tail,clair,valid=B
    D=blind.argmin(1)
    fixed=V.gather(3,tail[:,None,:,None].expand(-1,2,-1,-1)).squeeze(-1).mean(1)
    p0=abs(H[:,1,:,0,:6]-H[:,0,:,0,:6]).amax((1,2))
    F=valid.sum(1)
    has_conflict=valid&(blind>clair+1.e-9)
    group=[];gap=0.;ref=0.;closing=0.
    for t in TIMES:
        sig=cuda(np.tile(NOISE,t-3))
        exp=H[:,:,:,0,6:t*2]/sig;real=L[:,:,:,0,6:t*2]/sig
        diff=exp[:,1]-exp[:,0]
        spread=torch.linalg.vector_norm(diff,dim=-1)
        location=((real-exp.mean(1,keepdim=True))*diff[:,None]).sum(-1)
        for s in SCALES:
            ds=spread/s;dn=gather(ds,D)[:,None].expand_as(ds)
            prices,g,_=integrate(B,ds,C)
            priceN,h,_=integrate(B,dn,C)
            dense,k,prob=integrate(B,ds,V,location/s**2)
            gap=max(gap,g,h,k)
            if check and s==1.:
                base,e=expected(ds[:3].cpu().numpy(),C[:3].cpu().numpy(),mask[:3])
                diff0=abs(prices[:3].cpu().numpy()[mask[:3].any(-1)]-base[mask[:3].any(-1)]).max()
                ref=max(ref,float(diff0))
                assert ref<1.e-8
            assert (prices[valid]<=blind[valid]+1.e-8).all()and (prices[valid]>=clair[valid]-1.e-8).all()
            N=best(priceN,D);A=best(prices,D)
            if t==4:assert (N==A).all()
            gain=gather(dense,N)-gather(dense,A)
            pred=gather(prices,N)-gather(prices,A)
            assert float(pred.min())>=-1.1e-9
            charge=gather(fixed,A)-gather(fixed,N)
            value=gather(fixed-dense,A)-gather(fixed-dense,N)
            closing=max(closing,float((gain-(value-charge)).abs().max()))
            span=ds.masked_fill(~valid,-torch.inf).amax(1)-ds.masked_fill(~valid,torch.inf).amin(1)
            row=torch.stack([p0,F,has_conflict.any(1),D,N,A,gather(ds,D),gather(ds,N),gather(ds,A),span,
                  gather(blind-clair,D),gather(blind-clair,N),gather(blind-clair,A),
                  gather(dense,D),gather(dense,N),gather(dense,A),pred,gain,charge,value,
                  gather(fixed,A),gather(fixed,N),gather(keep.sum(-1),N),gather(keep.sum(-1),A)],-1)
            assert torch.isfinite(row).all()
            group.append(row)
    assert closing<1.e-10
    return torch.stack(group,1).cpu().numpy(),dict(norm=gap,reference=ref,identity=closing)
def run(r,j,out):
    setup(82811)
    xs=[];meta=[]
    for h in range(j,j+4*STEP,STEP):
        x,b=compute(*material(r,j,h),check=(h==j))
        xs.append(x);meta.append(b)
    np.savez(out/"cost.npz",values=np.concatenate(xs))
    result(dict(root=r,n=len(xs)*STEP,peak_MB=torch.cuda.max_memory_allocated()/1.e6,
                **{k:max(z[k]for z in meta)for k in meta[0]}))
def summary(out):
    a=[];meta=[]
    for r,j in pieces():
        p=dep(which(r,j))
        with np.load(p/"cost.npz")as f:a.append(f["values"])
        meta.append(json.loads((p/"result.json").read_text()))
    z=np.concatenate(a)
    assert z.shape==(2048,20,24)
    rows=[];cases=[]
    for h,(t,s)in enumerate((t,s)for t in TIMES for s in SCALES):
        for panel,inp in (("all",z[:,h]),(str(ROOTS[0]),z[:COUNT,h]),(str(ROOTS[1]),z[COUNT:,h])):
            p0,F,conf,D,N,A,d0,dn,da,span,v0,vn,va,b,n,a,p,g,c,q,fa,fn,nn,na=inp.T
            gain=n-a;alter=N!=A
            assert np.array_equal(gain,g)
            mean=lambda x:float(x.mean())
            count=lambda x:int(np.sum(x))
            pos=count(g>1.e-9);neg=count(g< -1.e-9)
            lo,hi="",""
            if panel=="all":
                rng=np.random.default_rng(82922)
                sample=np.zeros(5000)
                for ii in (0,COUNT):
                    for o in range(0,5000,100):
                        sample[o:o+100]+=g[ii:ii+COUNT][rng.integers(COUNT,size=(100,COUNT))].mean(1)/2.
                lo,hi=np.quantile(sample,[.025,.975])
                for j in np.flatnonzero(alter):
                    cases.append(dict(packet=t,noise=s,root=ROOTS[j//COUNT],parent=j%COUNT,N=int(N[j]),A=int(A[j]),
                       distance_N=dn[j],distance_A=da[j],blind_penalty=c[j],information_gain=q[j],net_mrad=g[j]))
            rows.append(dict(panel=panel,packet=t,noise=s,n=len(g),first3_differ=count(p0>1.e-12),
                multistart=count(F>=2),conflict=count(conf),N_conflict=count(vn>1.e-9),A_conflict=count(va>1.e-9),
                chosen_D_distance=np.median(d0),varied=count(span>1.e-9),N_changed=count(N!=D),A_changed=count(alter),
                mean_N_vs_D=mean(b-n),mean_A_vs_N=mean(g),expected=mean(p),lo=lo,hi=hi,
                positive=pos,negative=neg,max_mrad=float(g.max()),min_mrad=float(g.min()),
                movement_charge=mean(c),incremental_information=mean(q),total_read_value=mean(fa-a),
                actual_N_mrad=mean(n),actual_A_mrad=mean(a)))
    export(out/"scores.csv",rows)
    if cases:export(out/"cases.csv",cases)
    result(dict(n=len(z),conditions=20,changes=len(cases),**{k:max(x[k] for x in meta)for k in ("norm","reference","identity","peak_MB")}))
def plan():
    p={which(r,j):Task("mx_teexact.py",(r,j),files=F+assets(r,j),gpu=5600) for r,j in pieces()}
    p["summary"]=Task("mx_teexact.py",("summary",),tuple(p));return p
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:run(*map(int,sys.argv[1:]),out)
