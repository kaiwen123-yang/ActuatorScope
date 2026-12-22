"""E20C action selection, matched rates only where strictly feasible. Evaluation truth is held out."""
from common import *
import onset as o, onset_data as od, uncertain_data as ud, uncertain_fit as uf, uncertain_score as old
import plantdata as pd, duration as prev
from itertools import product
from concurrent.futures import ProcessPoolExecutor

BUDGET=(0.,.02,.05,.10)
def rank(x,old_idx,coarse_only=False):
    score=np.where(np.all(x[:,:,1:]<=0,2),-x[:,:,0],-np.inf)
    if coarse_only:
        score[:,1:8]=-np.inf
        score[:,9:16]=-np.inf
    idx=score.argmax(1)
    strength=score[np.arange(len(idx)),idx]
    feasible=strength>1.e-10
    return np.where(feasible,idx,old_idx),strength

def policy(x,old_idx,rate):
    selected,strength=rank(x,old_idx)
    if rate==0:return selected
    count=round(len(x)*rate)
    if np.sum(selected!=old_idx)<count:return None
    order=np.argsort(-strength,kind="stable")[:count]
    result=old_idx.copy();result[order]=selected[order]
    check(np.sum(result!=old_idx)==count,"match count")
    return result

def diagnostics(a,z,coarse):
    n=len(a["force"])
    old_idx=z["old"];active=a["force"]!=0
    if not np.any(active):raise ValueError("empty")
    true=a["force"][:,None]
    params_ok=(abs(z["center"][:,1:]-a["latent"])<=z["radius"][:,1:]).all(1)
    feasible=z["valid"]
    inside=(true>=z["low"])&(true<=z["high"])&feasible
    amplitude=(abs(z["center"][:,0]-a["force"])<=z["radius"][:,0])
    expanded=(abs(z["center"][:,0]-a["force"])<=(2 if coarse else 1)*z["radius"][:,0])
    time_correct=(z["start"]==a["onset"])|~active
    joint=(inside[np.arange(n),a["onset"]]|(~active&inside.any(1)))&params_ok
    return dict(nonzero=int(active.sum()),single_start=float(time_correct[active].mean()),
       original_amp=float(amplitude.mean()),adjusted_amp=float(expanded.mean()),
       original_joint=float((amplitude&params_ok&time_correct).mean()),
       adjusted_joint=float((expanded&params_ok&time_correct).mean()),set_joint=float(joint.mean()),
       any_amplitude=float(inside.any(1).mean()),no_hypothesis=int((~feasible.any(1)).sum()),
       average_starts=float(feasible.sum(1).mean()))

def replay():
    pd.SPLITS["load"]=(prev.SEED,prev.N)
    j,i=divmod(6518,pd.BLOCK)
    p,d,h,original,no=pd.inputs("load",j)
    plan=ud.setup(original)
    truth=[]
    for k in range(12):
        cost=[]
        for lo in range(0,17,3):
            idx=np.minimum(np.arange(lo,lo+3),16)
            ext=no[i:i+1].copy();ext[:,3:4+k]=-.19
            z=pd.reference(p[i:i+1],d[i:i+1],h[i:i+1],plan[i:i+1,idx],ext)[1][0]
            q=z[...,0]-original[i,:1].repeat(4,1)
            peak=np.abs(z[...,1:]).max(1)
            price=1000*np.sqrt((q*q).mean(1))+2*peak.sum(1)
            cost.extend(np.column_stack([price,peak]))
        truth.append(np.array(cost[:17]))
    y=np.stack(truth)
    out={}
    for s in SEEDS:
        with np.load(o.ROOT/f"case_{s}.npz") as z:
            check(np.array_equal(z["sig"],o.version()),"case")
            old_idx=int(z["old"][0]);check(old_idx==0,"baseline")
            rows={}
            for name in o.MODES:
                k=int(rank(z[name],z["old"])[0][0])
                rows[name]=dict(index=k,rad=float(ud.ACTIONS[k]),worst=(y[:,k]-y[:,old_idx]).max(0).tolist(),
                        predicted=z[name][0,k].tolist(),max_original_hold=z[name][0,8].tolist())
            out[str(s)]=dict(rows=rows,old_hold_worst=(y[:,8]-y[:,old_idx]).max(0).tolist(),starts=z["valid"][0].tolist())
    return out

def one(tag):
    a=od.load(tag);truth=a["truth"];ver=o.version()
    matrices={};decisions={};stats=[];old_ids=[]
    for s in SEEDS:
        with np.load(o.ROOT/f"{tag}_{s}.npz") as z:
            check(np.array_equal(z["sig"],ver),"version")
            stats.append(diagnostics(a,z,tag!="clean"))
            orig=z["old"];old_ids.append(orig)
            variants={"baseline":orig}
            for method in o.MODES:
                for rate in BUDGET:
                    out=policy(z[method],orig,rate)
                    if out is not None:variants[method+str(round(100*rate))]=out
                variants[method+"_coarse_menu"]=rank(z[method],orig,True)[0]
            for k,act in variants.items():
                matrices.setdefault(k,[]).append(old.metrics(truth,act,orig))
                decisions.setdefault(k,[]).append(act)
    old_ids=np.stack(old_ids)
    data={k:np.stack(v) for k,v in matrices.items() if len(v)==len(SEEDS)}
    table={}
    for k,arr in data.items():
        act=np.stack(decisions[k])
        item=old.summary(arr,act,old_ids)
        mask=act!=old_ids
        large=(abs(act-old_ids)>=2)
        v=arr[:,:,6]
        item.update(large_rate=float(large.mean()),cond_harm=float(v[mask].mean()) if mask.any() else None,
                  harm_and_large=int((large&(v>0)).any(0).sum()))
        table[k]=item
    pairs={}
    for rate in (0,2,5,10):
        key="strips"+str(rate)
        for ref in ("duration","joint","scaled","blind"):
            b=ref+str(rate)
            if key in data and b in data:pairs[key+"_minus_"+b]=old.interval(data[key]-data[b])
    return tag,dict(coverage=stats,table=table,pairs=pairs,
              unavailable=[k+str(i) for k,i in product(o.MODES,(0,2,5,10)) if k+str(i) not in table])

if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(3) as pool:result=dict(pool.map(one,od.SETS))
    report("e20c",results=result,case=replay(),seeds=SEEDS,roots=od.SETS,n=od.N,columns=old.LABELS,
           paired_columns=["gain","risk","risk_0p01"])
