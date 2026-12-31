"""Pre-select a five-command preparation under modeled meter noise, never the tested future.
Policies are committed before the external simulation scores can be generated."""
from mx_wfsearch import (F,FILE,ROOTS,N,STEP,ARM,TOPK,code,nodes,GRID,PRE,NOMINAL,bank,torch,DIR,
         Task,verify,result,dep,export,np,json,Path,sys,os)
from wb_envelope import evalrisk,NOISE,cuda
from mx_wegrade import GF,load,forecast,setup
import time
WORLDS=len(GRID)
DRAWS=32
PICKS=(("pair","pair"),("robust","joint"),("robust","physics"),("buffer","joint"),("buffer","physics"))
COST=FILE+GF+("mx_wfprice.py",DIR/"wfsearch/summary/done.json")
def scenarios():
    # Common antithetic perturbations across all possible candidate histories and hypotheses.
    g=np.random.default_rng(62952).normal(size=(DRAWS//2,8))*np.tile(NOISE,4)
    return np.concatenate((g,-g))
def read(r,j):
    with np.load(verify(DIR/"wfsearch"/code(r,j))/"plans.npz")as f:return dict(f)
@torch.no_grad()
def assess(device,plans,signals,loss,valid,mode,nets,noises):
    # Each world has its own causal observation path. No world index is passed to forecast.
    n=len(device);g=noises.shape[0];q=noises.shape[-1]
    assert loss.shape==(n,WORLDS,49)and q==8
    packets=(signals[:,:,None]+noises[None,None]).reshape(n,-1,8)
    weights=forecast(mode,nets,device.float(),plans.float(),packets.float(),signals.float())
    score=weights.double()@loss
    choose=score.masked_fill(~valid[:,None],torch.inf).argmin(-1)
    assert valid.gather(1,choose).all()
    actual=loss.gather(-1,choose.reshape(n,WORLDS,g))
    return actual.mean(-1)
def evaluate(table,k,nets,chunk=64):
    indices=np.where(np.arange(TOPK+1)[None,:]<=table["possible"][:,k,None])
    i,a=indices
    params=table["parent"][i]
    pre=PRE[table["slot"][i,k,a]]
    tags=("pair",)if k==0 else("joint","physics")
    mask=table["valid"][i,k,a]
    y={t:[]for t in tags};err=[]
    noises=cuda(scenarios());batch=768 if k==0 else chunk
    for begin in range(0,len(i),batch):
        J=slice(begin,begin+batch)
        S,X,Y=bank(params[J],pre[J,None],GRID,40)
        ok=torch.as_tensor(mask[J],device="cuda",dtype=torch.bool)
        loss=Y[:,0,:,:,0]
        d=cuda(params[J]);p=cuda(pre[J])
        models=loss[:,list(NOMINAL)]if k==0 else loss
        blind=models.mean(1).masked_fill(~ok,torch.inf).amin(1)
        err.append(float((blind-cuda(table["blind_cost"][i[J],k,a[J]])).abs().max()))
        if k==0:
            z=Y[:,:,list(NOMINAL)].transpose(1,2).contiguous()
            t=S[:,:,list(NOMINAL)].transpose(1,2).reshape(len(ok),2,1,4,2)
            v,gap=evalrisk(z,t,ok[:,None])
            err.append(gap)
            y["pair"].append(v[:,0,2,None].cpu().numpy())
        else:
            for tag in tags:y[tag].append(assess(d,p,S[:,0],loss,ok,tag,nets,noises).cpu().numpy())
    assert max(err)<1.e-9
    output={}
    for t in tags:
        pred=np.concatenate(y[t]);rate=pred.mean(-1)
        assert np.isfinite(rate).all()
        gap=(rate-table["lower"][i,k,a]).min()
        assert gap>-1.e-9,gap
        shape=table["slot"][:,k].shape
        cost=np.full(shape,np.inf);cost[i,a]=rate
        idx=np.arange(len(cost));take=cost.argmin(1)
        baseline=cost[:,0];sel=cost[idx,take]
        # Do not trade two blind actions on quadrature noise without a gain over the blind minimum.
        take=np.where(sel<np.minimum(baseline,table["blind_cost"][:,k,0])-1.e-7,take,0)
        selected=cost[idx,take]
        ref=table["blind_cost"][:,k,0]
        head=table["blind_cost"][idx,k,take]
        output[t]=np.column_stack([take,baseline-selected,head-ref,(head-selected)-(ref-baseline)])
        np.testing.assert_allclose(output[t][:,1]+output[t][:,2],output[t][:,3],atol=1.e-10,rtol=0.)
    return output,float(max(err)),len(i)
def choose(r,j,out):
    start=time.perf_counter();setup(62953)
    net=load("joint","cuda")
    t=read(r,j)
    proposals=[];gap=[];counts=[]
    for k in range(len(ARM)):
        q,a,n=evaluate(t,k,net)
        proposals.extend(q.values());gap.append(a);counts.append(n)
    selections=np.stack(proposals,axis=1)
    assert selections.shape==(STEP,len(PICKS),4)
    np.savez(out/"choices.npz",picks=selections,settings=t["parent"])
    result(dict(root=r,first=j,n=STEP,maxerr=max(gap),checked=counts,calls=sum(counts)*WORLDS*49,
        memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start))
def close(out):
    values=[];meta=[]
    for r,j in nodes():
        folder=dep(code(r,j));values.append(np.load(folder/"choices.npz")["picks"])
        s=json.loads((folder/"result.json").read_text())
        assert s["root"]==r and s["first"]==j;meta.append(s)
    u=np.concatenate(values)
    rows=[]
    for h,(key,k)in enumerate(PICKS):
        v=u[:,h]
        rows.append(dict(guard=key,estimate=k,n=len(v),changed=int((v[:,0]>0).sum()),net=v[:,1].mean(),
                   active_cost=v[:,2].mean(),extra_info=v[:,3].mean(),maximum=v[:,1].max()))
    export(out/"forecast.csv",rows)
    result(dict(n=2*N,calls=sum(s["calls"]for s in meta),probes=np.sum([s["checked"]for s in meta],0).tolist(),
       maxerr=max(s["maxerr"]for s in meta),peak_memory=max(s["memory_mb"]for s in meta),
       samples=DRAWS,methods=len(PICKS)))
def plan():
    q={code(r,j):Task("mx_wfprice.py",(r,j),files=COST+(DIR/"wfsearch"/code(r,j)/"done.json",),gpu=12800)for r,j in nodes()}
    q["summary"]=Task("mx_wfprice.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:choose(int(sys.argv[1]),int(sys.argv[2]),out)
