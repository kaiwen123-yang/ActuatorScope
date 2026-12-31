"""Screen the compact WC menu using nominal apparatus bounds only. No scored plant or noise enters."""
from we_bank import (F,GRID,NOMINAL,params,bank,menus,PRE,export,torch,np,DIR,Task,verify,result,dep)
from pathlib import Path
import sys,time,json,os
ROOTS=(4240031,4240032)
N=2048
STEP=64
CHUNK=32
TOPK=877 # padded storage for every other possible preparation, no further cutoff
ARM=("pair","robust","buffer")
FILE=F+("mx_wfsearch.py",DIR/"wegrade/summary/done.json")
def nodes():return [(r,j)for r in ROOTS for j in range(0,N,STEP)]
def code(r,j):return "a"+str(r)+"_"+str(j)
def choose(loss,ok,kind):
    # Only candidate legality under the full pre-specified scenario set enters.
    sample=loss[:,:,list(NOMINAL)]if kind=="pair"else loss
    values=sample.mean(2).masked_fill(~ok,torch.inf)
    blind=values.amin(2)
    lower=sample.masked_fill(~ok[:,:,None],torch.inf).amin(-1).mean(-1)
    parent=torch.arange(len(blind),device=blind.device)
    d=blind.argmin(1);limit=blind[parent,d]
    assert torch.isfinite(limit).all()
    # Keep the global blind minimizer, then the smallest perfect-information lower bounds.
    usable=(lower<limit[:,None]-1.e-9)
    usable[parent,d]=False
    rank=lower.masked_fill(~usable,torch.inf).argsort(dim=1,stable=True)[:,:TOPK]
    valid=usable.gather(1,rank)
    a=torch.cat((d[:,None],torch.where(valid,rank,d[:,None])),1)
    allowed=ok[parent[:,None],a]
    bound=(limit[:,None]-lower).amax(1)
    lost=usable.sum(1).clamp_min(0)-valid.sum(1)
    return dict(slot=a,valid=allowed,blind=values.argmin(-1).gather(1,a),
            blind_cost=blind.gather(1,a),lower=lower.gather(1,a),unavailable=lost,
            possible=usable.sum(1),admitted=ok.sum((1,2)),prefixes=ok.any(2).sum(1),maxgain=bound)
def masks(y,idx,ref,old):
    row=torch.arange(len(y),device=y.device)
    limit=y[row,idx,:,ref,:3]
    cap=old[:,None,None]
    valid=y[:,:,0,:,3]<=cap+1.e-12
    pair=valid.clone();thick=valid.clone()
    safe=valid.clone()
    for j,val in enumerate((.002,.00002,.0001)):
        v=y[...,j]
        bound=limit[:,:,j][:,None,:,None]
        ok=(v<=bound+1.e-7)
        pair&=ok[:,:,list(NOMINAL)].all(2)
        safe&=ok.all(2)
        # Stricter planning preference; allow exact equality on a peak fixed in the immutable prefix.
        thick&=((v<=bound-val)|(abs(v-bound)<1.e-11)).all(2)
    assert safe[row,idx,ref].all()and thick[row,idx,ref].all()
    return pair,safe,thick
def screening(data):
    ids,_=menus()
    p=PRE[ids]
    y=bank(data,p,GRID,40)[2]
    a=torch.arange(28,device=y.device)
    old=y[:,:28].index_select(2,torch.tensor(NOMINAL,device=y.device))
    costs=old.mean(2)[:,a,a%7,0]
    idx=costs.argmin(-1);ref=idx%7
    cap=old[:,a,0,a%7,3].amax(-1)
    ok=masks(y,idx,ref,cap)
    guard=bank(data,p,GRID,80)[2]
    other=masks(guard,idx,ref,cap)
    allowed=[v&u for v,u in zip(ok,other)]
    assert not (allowed[1]&~allowed[0]).any()and not(allowed[2]&~allowed[1]).any()
    pack=[choose(y[...,0],m,k)for m,k in zip(allowed,ARM)]
    records={k:torch.stack([v[k]for v in pack],1).cpu().numpy()for k in pack[0]}
    records["slot"]=ids[records["slot"]]
    records.update(parent=data,old=idx.cpu().numpy(),costs=costs.cpu().numpy())
    return records
def run(r,j,out):
    start=time.perf_counter()
    data=params(r,N)[j:j+STEP]
    chunks=[screening(data[v:v+CHUNK])for v in range(0,len(data),CHUNK)]
    table={k:np.concatenate([w[k]for w in chunks])for k in chunks[0]}
    assert table["slot"].shape==(STEP,3,TOPK+1)and table["valid"].any(-1).all()
    assert np.isfinite(table["lower"]).all()and (table["maxgain"]>=-1.e-8).all()
    assert not table["unavailable"].any()
    np.savez_compressed(out/"plans.npz",**table)
    result(dict(root=r,first=j,n=STEP,calls=STEP*len(GRID)*len(menus()[0])*49*2,
        seconds=time.perf_counter()-start,memory_mb=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    X=[];report=[]
    for r,j in nodes():
        p=dep(code(r,j))
        a=json.loads((p/"result.json").read_text());assert (a["root"],a["first"])==(r,j)
        report.append(a);X.append(dict(np.load(p/"plans.npz")))
    z={k:np.concatenate([v[k]for v in X])for k in X[0]}
    rows=[]
    for i,label in enumerate(ARM):
        q=z["unavailable"][:,i]
        rows.append(dict(kind=label,n=len(q),programs=z["admitted"][:,i].mean(),prefixes=z["prefixes"][:,i].mean(),
               blind=z["blind_cost"][:,i,0].mean(),positive=int((z["maxgain"][:,i]>1.e-7).sum()),
               upper=z["maxgain"][:,i].mean(),omitted=int((q>0).sum()),max_omitted=int(q.max())))
    export(out/"screen.csv",rows)
    result(dict(n=N*2,prefixes=len(menus()[0]),tails=49,levels=len(GRID),calls=sum(q["calls"]for q in report),
               peak_memory_mb=max(q["memory_mb"]for q in report),seconds_sum=sum(q["seconds"]for q in report)))
def plan():
    q={code(r,j):Task("mx_wfsearch.py",(r,j),files=FILE,gpu=10500)for r,j in nodes()}
    q["summary"]=Task("mx_wfsearch.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
