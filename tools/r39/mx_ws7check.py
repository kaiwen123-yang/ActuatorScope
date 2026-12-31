"""Check the bound against the exact two-state Gaussian Bayes cost. Synthetic unit tests only."""
from mx_ws7limit import bounds,setup,F0,DIR,Task,result,np,torch,export,os,Path
from scipy.special import ndtr
def experiment(mode):
    rng=np.random.default_rng(65251);n=48;t=128
    p=rng.uniform(.0001,.9999,size=(n,t));q=np.stack([p,1.-p],-1)
    loss=rng.uniform(.002,3.,size=(n,7,2))
    base=rng.uniform(.01,.8,size=(n,7,2))
    C=base[...,None]+loss[...,None]*(1.-np.eye(2))
    delta=rng.normal(size=(n,7,6))*rng.uniform(.03,4.,(n,7,1))
    if mode=="translation":delta[:]=delta[:,:1]
    if mode=="indistinguishable":delta*=0.
    offset=rng.normal(size=(n,7,1,6))*8.
    mu=np.stack((np.zeros_like(delta),delta),2)+offset
    distance=np.linalg.norm(delta,axis=-1)
    a=q[:,:,:1]*loss[:,None,:,0];b=q[:,:,1:]*loss[:,None,:,1]
    lower=np.sum(q[:,:,None]*base[:,None],-1)
    blind=lower+np.minimum(a,b);D=blind.argmin(-1)
    def price(d):
        safe=np.maximum(d,1.e-12)
        boundary=.5*safe+np.log(a/b)/safe
        return lower+np.where(d>0.,a*ndtr(-boundary)+b*ndtr(boundary-safe),np.minimum(a,b))
    A=price(distance[:,None]);N=price(distance[np.arange(n)[:,None],D][...,None])
    first=np.stack((D,N.argmin(-1),A.argmin(-1)),2)
    x=np.take_along_axis(A,first,-1)
    improvement=x[...,1]-x[...,2]
    assert improvement.min()>=-1.e-12
    if mode!="varied":assert abs(improvement).max()<1.e-10
    fp=lambda a:torch.tensor(a,dtype=torch.float64,device="cuda")
    legal=torch.ones((n,7,2),dtype=torch.bool,device="cuda")
    out,err=bounds(fp(q),fp(mu),fp(C),legal,torch.as_tensor(first,device="cuda"))
    gap=improvement-out[...,3]
    assert max(gap.max(),err)<1.e-8
    if mode=="translation":assert out[...,3].max()<1.e-8
    return dict(mode=mode,decisions=n*t,changed=int(np.sum(first[...,1]!=first[...,2])),
        mean=float(improvement.mean()),upper=float(out[...,3].mean()),excess=float(max(0.,gap.max())),decomposition=err)
def plan():return {"check":Task("mx_ws7check.py",files=F0+("mx_ws7limit.py",),gpu=1600)}
def main(out):
    setup(65251)
    z=[experiment(k)for k in ("varied","translation","indistinguishable")]
    export(out/"tests.csv",z)
    result(dict(n=sum(q["decisions"]for q in z),max_excess=max(q["excess"]for q in z)))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
