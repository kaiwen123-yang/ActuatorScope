"""Repeat previous draws, then test new continuous parameters on the same development parents."""
from mx_wiread import *
from wf_sim import DENSE
from mx_flow import DIR
from mx_wfgrade import parent_metrics
from qx_stats import export
from mx_wfread import KEYS
def evaluate(r,j,out):
    p=verify(DIR/"wiread"/code(r,j))
    d=dict(np.load(p/"selected.npz"))
    sz=len(d["params"]);pre=PRE[d["plans"]]
    w,eps=generated(r,j,sz)
    s,t,y=bank(d["params"],pre,w,DENSE)
    h=s[:,:,:,None,:]+cuda(eps)[:,None]
    assert checksum(h)==json.loads((p/"result.json").read_text())["digest"]
    branches=y.cpu().numpy()
    q=d["actions"];ids=d["ids"]
    axis=np.arange(32)[None,None,:,None];row=np.arange(sz)[:,None,None,None]
    value=branches[row,ids[:,:,None,None],axis,q,:3]
    assert value.shape==(sz,len(METHODS),32,REPEAT,3)
    previous=np.load(verify(DIR/"wfgrade"/code(r,j))/"actual.npz")["score"]
    ref=("old","direct","active","active_physics","active_blind")
    gap=abs(value[:,:5,:8]-previous[:,[KEYS.index(k)for k in ref],:8])
    assert gap.max()<1.e-7
    np.savez(out/"out.npz",y=value,fallback=ids==0)
    result(dict(root=r,first=j,n=len(q),branches=sz*len(pre[0])*len(w[0])*49,decisions=q.size,checks=gap.size//3,maxerr=gap.max().item()))
def report(out):
    a=[];m=[];mask=[]
    for r,j in nodes():
        p=dep(code(r,j));v=np.load(p/"out.npz");a.append(v["y"]);mask.append(v["fallback"])
        m.append(json.loads((p/"result.json").read_text()))
    data=np.concatenate(a);fall=np.concatenate(mask);del a
    n=len(data);assert n==4096
    tab=[];stats=[];effects=[];columns=[]
    for pname,I in PANELS.items():
        values=parent_metrics(data,I)
        d=data[:,:,I]-data[:,:1,I]
        critical=(d>1.e-7).any((2,3))
        worst=d[...,2].max((2,3))
        for group,sl in (("all",slice(None)),("r31",slice(0,n//2)),("r32",slice(n//2,None))):
            for i,key in enumerate(METHODS):
                q=dict(part=pname,group=group,policy=key,n=len(data[sl]),settings=len(I),draws=REPEAT)
                res={k:v[sl,i]for k,v in values.items()}
                tab.append(dict(**q,**{k:v.sum()if v.dtype==bool else v.mean()for k,v in res.items()},
                   fallback=fall[sl,i].sum(),rms_failure=critical[sl,i,1].sum(),peak_failure=critical[sl,i,2].sum(),
                   worst_peak_nm=worst[sl,i].max(),over1=int((res["min_mrad"]>1.).sum())))
        for label,ref in (("nine_A","original_A"),("dense_A","original_A"),("broad_A","original_A"),
             ("dense_A","nine_A"),("broad_A","dense_A"),("dense_A","dense_D"),
             ("dense_A","dense_physical"),("dense_A","dense_blind"),("broad_A","broad_D")):
            i,h=METHODS.index(label),METHODS.index(ref)
            for metric in ("joint","within","burden","gain_mrad"):
                change=values[metric][:,i].astype(float)-values[metric][:,h].astype(float)
                stats.append(dict(part=pname,method=label,ref=ref,metric=metric,n=n,value=change.mean(),
                         higher=(change>1.e-7).sum(),lower=(change< -1.e-7).sum()))
                columns.append(change)
    rng=np.random.default_rng(63353);q=np.stack(columns,1)/n
    estimates=[]
    for i in range(32):
        W=np.hstack([rng.multinomial(n//2,np.full(n//2,2./n),size=500)for _ in range(2)])
        estimates.append(W@q)
    for v,(lo,hi)in zip(stats,np.quantile(np.vstack(estimates),[.025,.975],axis=0).T):
        effects.append(dict(**v,low=lo,high=hi))
    export(out/"results.csv",tab);export(out/"pairs.csv",effects)
    result(dict(n=n,methods=len(METHODS),replicas=REPEAT,settings=32,decisions=sum(t["decisions"]for t in m),
            branches=sum(t["branches"]for t in m),checks=sum(t["checks"]for t in m),maxerr=max(t["maxerr"]for t in m)))
def plan():
    q={code(r,j):Task("mx_wigrade.py",(r,j),files=F+("mx_wfgrade.py","mx_wigrade.py",
       DIR/"wiread"/code(r,j)/"done.json",DIR/"wfgrade"/code(r,j)/"done.json"),gpu=4200)for r,j in nodes()}
    q["summary"]=Task("mx_wigrade.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    if sys.argv[1]=="summary":report(Path(os.environ["MX_OUT"]))
    else:evaluate(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
