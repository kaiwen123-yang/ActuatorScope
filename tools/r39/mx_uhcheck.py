"""Compute the total change, its open-loop contribution and the difference in re-decision values."""
from mx_uhvalue import *
from scipy.stats import binomtest
from mx_uaval import ALL
from qx_stats import export
def assess(r,j):
    d=verify(DIR/"uhvalue"/which(r,j));q=np.load(d/"gate.npz")["delta"]
    choices=verify(DIR/"uaprice"/which(r,j));ret=[]
    for off,h in enumerate(range(j,j+4*STEP,STEP)):
        z,mask=material(r,j,h);n=len(mask);w,e=noise(r,h,n)
        H,V=grid(z,w,DENSE);cost=V.flatten(2,4).cpu().numpy()
        x=np.load(choices/(which(r,h)+".npz"))["cmd"].astype(int)
        rows=[]
        for k in range(2):
            delta=q[k,off*STEP:(off+1)*STEP]
            m=x[k];N=m[:,:,1];A=m[:,:,2]
            g1=delta[:,:,0]>1.e-9;g2=(delta>1.e-9).all(-1)
            first=N//49!=A//49
            assert not (g1&~first).any() and not (g2&~g1).any()
            apply=np.stack((np.ones_like(first),g1,g2),-1)
            def loss(y):return cost[np.arange(n)[:,None],np.repeat(np.arange(32),8)[None],y,0]
            total=loss(N)-loss(A)
            direct=loss(m[:,:,7])-loss(m[:,:,8])
            values=np.stack([total,direct,total-direct,first.astype(float)],-1)
            ret0=apply[...,None]*values[:,:,None,:]
            rows.append(ret0.reshape(n,32,8,3,4))
        ret.append(np.stack(rows,1))
    return np.concatenate(ret)
def plan():
    f=F+("mx_uhcheck.py",DIR/"uhvalue/summary/done.json")
    q={which(r,j):Task("mx_uhcheck.py",(r,j),files=f+links(r,j)+(DIR/"uhvalue"/which(r,j)/"done.json",),gpu=8500)for r,j in pieces()}
    q["summary"]=Task("mx_uhcheck.py",("summary",),tuple(q));return q
def score(out):
    x=np.concatenate([np.load(dep(which(r,j))/"score.npz")["x"]for r,j in pieces()])
    assert x.shape==(2048,2,32,8,3,4)
    rows=[];rng=np.random.default_rng(73325)
    for g in ("primary","shift","interior","endpoints","extra"):
        for k,s in enumerate(SCALES):
            for j,method in enumerate(("all","one","two")):
                a=np.take(x[:,k,:,:,j],GROUP[g],1)
                for panel,I in (("all",slice(None)),(str(ROOTS[0]),slice(0,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
                    q=a[I];m=q.mean((1,2));v=m[:,0];u=int((v>1.e-10).sum());l=int((v< -1.e-10).sum())
                    lo=hi=""
                    if g=="primary"and panel=="all":
                        z=np.zeros(8192)
                        for row in v.reshape(2,COUNT):
                            for i in range(0,len(z),256):z[i:i+256]+=.5*row[rng.integers(0,COUNT,(256,COUNT))].mean(1)
                        lo,hi=np.quantile(z,[.0125,.9875])
                    assert abs(v.mean()-m[:,1].mean()-m[:,2].mean())<1.e-10
                    rows.append(dict(group=g,panel=panel,noise=s,gate=method,n=len(q),changed=int(q[...,3].sum()),affected=int((m[:,3]>0).sum()),
                        mean_mrad=v.mean(),initial_mrad=m[:,1].mean(),recourse_mrad=m[:,2].mean(),low=lo,high=hi,
                        better=u,worse=l,p=binomtest(u,u+l).pvalue if u+l else 1.))
    export(out/"check.csv",rows)
    result(dict(n=len(x),rows=len(rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":score(out)
    else:
        r,j=map(int,sys.argv[1:]);a=assess(r,j);np.savez(out/"score.npz",x=a);result(dict(n=len(a)))
