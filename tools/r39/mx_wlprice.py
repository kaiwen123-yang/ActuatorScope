"""Re-optimize the prefix before it is sent. Original decisions are retained for the fallback control."""
from mx_wlvalid import base,G,COUNT,STEP,ROOTS,DIR,verify,result,dep,Task,export,torch,np,sys,os,json,Path,which,blocks
from mx_wfprice import load,setup,COST,evaluate,TOPK
import time
FILE=tuple(dict.fromkeys(G+COST+("mx_wlprice.py",DIR/"wlvalid/summary/done.json")))
STAGES=(0,2,3)
ROLES=("old","initial_D","initial_A","fallback_D","fallback_A","dense_D","dense_A","broad_D","broad_A","broad_P")
def set_from(d,allow):
    # Work directly on the compact surviving list; lower bounds are per preparation and prior.
    n=len(d["old"]);M=TOPK+1
    positions=np.zeros((n,M),int)
    blind=np.zeros((n,M),int);valid=np.zeros((n,M,49),bool)
    values=np.zeros((n,M));low=np.zeros((n,M))
    possible=[]
    mask=np.repeat(np.arange(n),d["counts"])
    ref=[]
    for i in range(n):
        ix=np.flatnonzero((mask==i)&allow)
        a=d["pre"][ix];b=d["tail"][ix];c=d["cost"][ix]
        assert np.any((a==d["old"][i])&(b==d["old"][i]%7))
        p,group=np.unique(a,return_inverse=True)
        v=np.full((len(p),49),np.inf)
        v[group,b]=c.mean(1)
        limits=np.full((len(p),27),np.inf)
        np.minimum.at(limits,group,c)
        LB=limits.mean(1);risk=v.min(1);best=risk.argmin()
        assert (LB<=risk+1.e-9).all()
        ids=np.flatnonzero((LB<risk[best]-1.e-9)&(np.arange(len(p))!=best))
        sel=np.r_[best,ids]
        q=len(sel);assert 1<=q<=M
        positions[i,:q]=p[sel];blind[i,:q]=v[sel].argmin(1);valid[i,:q]=np.isfinite(v[sel])
        values[i,:q]=risk[sel];low[i,:q]=LB[sel];possible.append(q-1)
        ref.append((p,v))
    # Provide the risk-integrator its registered mask and no measured-world values.
    return dict(parent=d["settings"],slot=positions[:,None],possible=np.asarray(possible)[:,None],
         valid=valid[:,None],blind=blind[:,None],blind_cost=values[:,None],lower=low[:,None]),ref
def priced(t,net):
    # The shared pricing routine treats column 0 as the two-law comparator. Here all three use 27.
    u={k:(np.repeat(v,2,1)if k!="parent"else v)for k,v in t.items()}
    return evaluate(u,1,net)
def join(d,allowed,net):
    n=len(d["old"]);m=len(ROLES)
    ids=np.arange(n)
    slots=np.full((n,m),-1);tails=np.full((n,m),-1);ok=np.zeros((n,m,49),bool)
    slots[:,0]=d["old"];tails[:,0]=d["old"]%7
    ok[ids,0,tails[:,0]]=True
    amounts=[];gaps=[];rates=[];coverage=[]
    for level,(i,j)in zip(STAGES,((1,2),(5,6),(7,8))):
        t,ref=set_from(d,allowed[:,level])
        q,g,h=priced(t,net);amounts.append(h);gaps.append(g);rates.append(q["joint"])
        coverage.append(t["possible"].ravel())
        opts=[(i,np.zeros(n,int)),(j,q["joint"][:,0].astype(int))]
        if level==3:opts.append((9,q["physics"][:,0].astype(int)))
        for col,k in opts:
            assert (k<=t["possible"][:,0]).all()
            slots[:,col]=t["slot"][ids,0,k];tails[:,col]=t["blind"][ids,0,k]
            ok[:,col]=t["valid"][ids,0,k]
        if level==3:
            for j0,(p,v)in enumerate(ref):
                for old in (1,2):
                    new=old+2;idx=np.flatnonzero(p==slots[j0,old])
                    if not len(idx):
                        slots[j0,new]=slots[j0,0];tails[j0,new]=tails[j0,0]
                        ok[j0,new]=ok[j0,0]
                    else:
                        r=idx[0];slots[j0,new]=p[r];tails[j0,new]=v[r].argmin()
                        ok[j0,new]=np.isfinite(v[r])
    assert slots.min()>=0 and tails.min()>=0
    assert np.take_along_axis(ok,tails[...,None],-1).all()
    assert np.allclose(np.stack(rates,1)[:,:,1],np.stack(rates,1)[:,:,3]-np.stack(rates,1)[:,:,2])
    return dict(plans=slots,valid=ok,blind=tails,params=d["settings"],rates=np.stack(rates,1),possible=np.stack(coverage,1)),sum(amounts),max(gaps)
def run(r,j,out):
    start=time.perf_counter();setup(63365)
    q=base(r,j);mask=np.load(verify(DIR/"wlvalid"/which(r,j))/"allowed.npz")["allowed"]
    d,m,err=join(q,mask,load("joint","cuda"))
    np.savez(out/"plans.npz",**d)
    result(dict(root=r,j=j,n=len(d["plans"]),investigated=m,forecast=m*27*49,gap=err,
             seconds=time.perf_counter()-start,memory=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    data=[];status=[]
    for r,j in blocks():
        p=dep(which(r,j));data.append(dict(np.load(p/"plans.npz")))
        v=json.loads((p/"result.json").read_text());assert (v["root"],v["j"])==(r,j)
        status.append(v)
    x={k:np.concatenate([v[k]for v in data])for k in data[0]}
    z=x["plans"];p=x["rates"];rows=[]
    for a,stage in enumerate(("initial","dense","broad")):
        candidate=x["possible"][:,a]
        rows.append(dict(stage=stage,n=len(z),possible=(candidate>0).sum(),opportunities=candidate.mean(),
              changed=(p[:,a,0]>0).sum(),predicted_net=p[:,a,1].mean(),preparation=p[:,a,2].mean(),extra=p[:,a,3].mean()))
    export(out/"pricing.csv",rows)
    changes=[]
    for j,k in enumerate(ROLES):
        old=(z[:,j]==z[:,0])&(x["valid"][:,j].sum(1)==1)
        changes.append(dict(stage=k,n=len(z),only_old=old.sum(),tails=x["valid"][:,j].sum(),changed_from_direct=(z[:,j]!=z[:,1]).sum()))
    export(out/"space.csv",changes)
    result(dict(n=len(z),checked=sum(v["investigated"]for v in status),forecasts=sum(v["forecast"]for v in status),
          gap=max(v["gap"]for v in status),memory=max(v["memory"]for v in status)))
def plan():
    jobs={which(r,j):Task("mx_wlprice.py",(r,j),files=FILE+tuple(DIR/k/which(r,j)/"done.json"for k in ("wlbase","wlvalid")),
          gpu=7500)for r,j in blocks()}
    jobs["summary"]=Task("mx_wlprice.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
