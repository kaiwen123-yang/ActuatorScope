"""Compare pre-decision and branch-local revised actions against a common reference trajectory."""
from common import *
import b2_plant as b,b2_data as dat,b2_conditional as cond,b2_limit as lim,b2_read as net,b2_readout as dec
from concurrent.futures import ThreadPoolExecutor
import sys
DIR=b.HOME/"decisions"
DIR.mkdir(exist_ok=True)
FIELDS=["tracking","current_max","current_rms","shaft_max","shaft_rms","all_current_max","all_current_rms","all_shaft_max","all_shaft_rms"]
def batch(job):
    tag,i=job
    with np.load(cond.path(tag,i)) as v,np.load(lim.path(tag,i)) as z:
        check(v["sig"][0]==cond.sig()[0],"version")
        truth=dat.readpath(dat.data_path(tag,i))["y"][:,::dat.N].reshape(-1,25,14)
        x=v["values"][:,:,:,:9].astype(float)
        norm=np.array(net.SCALE)
        origin=z["action"][:,:,:9].astype(float)
        # No forecast in the first decision can read updated, even for the correct branch.
        mu=x.mean(1);pre=(mu-mu[:,:1])/norm
        post=(v["update"][:,:,:,:9].astype(float)-v["ref"][:,:,None,:9])/norm
        return truth[:,:,lim.CHANNELS[:9]],(origin-origin[:,:1])/norm,pre,post.reshape(-1,25,9),np.max(abs(x-x[:,:,:1]),1)
def arrays(tag):
    tags=[(tag,i) for i in range(0,b.SPLITS[tag][1],32)]
    with ThreadPoolExecutor(5) as pool:
        return [np.concatenate(v) for v in zip(*pool.map(batch,tags))]
def eligible(pre,fallback,margin=0.):
    ok=(pre[...,1:]<=1.e-7).all(-1)
    cost=pre[...,0]
    first=np.where(ok,cost,np.inf).argmin(-1)
    return np.where(ok.any(-1),first,fallback)
def policy(pre,post):
    pre=pre.copy();pre[:,0]=0
    a=eligible(pre,0)
    first=a//5
    if post is None:return a,a
    v=post.reshape(-1,5,5,9)[np.arange(len(a)),first].copy()
    v[first==0,0]=0
    b=first*5+eligible(v,a%5)
    return a,b
def costs(truth,a):
    return truth[np.arange(len(truth)),a]
def summary(truth,a,ref):
    y=costs(truth,a)
    inc=y-truth[:,0];d=y-costs(truth,ref)
    risk=(inc[:,1:]>1.e-10).any(1)
    return dict(y=y.mean(0).tolist(),delta=d.mean(0).tolist(),risk=float(risk.mean()),
      signed_success=int(((d[:,0]<-1e-7)&(d[:,1:]<=1e-10).all(1)).sum()),switch=int((a!=ref).sum()),
      first=int((a//5!=ref//5).sum()),conditions=d.reshape(-1,6,9).mean(0).tolist())
def predictions(tag,mode):
    rows=[]
    for s in dat.SEEDS:
        with np.load(dec.path(tag,mode,s)) as z:
            np.testing.assert_array_equal(z["sig"],dec.inputsig(tag,mode,s))
            rows.append([z[k] for k in ('pre','post','pre_sd','post_sd')])
    return [np.stack(v).astype(float) for v in zip(*rows)]
def correct(data,pred,alpha,preserve=True):
    _,point,pre,post,envelope=data
    r0,r1=pred[:2]
    a=pre+alpha*r0;b=post+alpha*r1
    if preserve:
        same=envelope<=1.e-7
        a=np.where(same,pre,a);b=np.where(same,post,b)
    a[:,0]=0
    return a,b
def compare(tag,modes):
    check(tag in ("pilot","dev","cal"),"development only")
    data=arrays(tag)
    truth,point,pre,post,span=data
    incumbent=policy(point,None)[0]
    plans={"fit":incumbent}
    plans["integral"],plans["update"]=policy(pre,post)
    tab={k:summary(truth,v,incumbent)for k,v in plans.items()}
    print("reference",[(k,v['y'][0],v['risk']) for k,v in tab.items()])
    for mode in modes:
        a=predictions(tag,mode)
        avg=[h.mean(0) for h in a]
        actions={}
        for alpha in (.125,.25,.5,1.):
            for label,keep in (("full",True),("raw",False)):
                v,w=correct(data,avg,alpha,keep)
                q,r=policy(v,w)
                actions[f"{label}_{alpha}_initial"]=q
                actions[f"{label}_{alpha}_post"]=r
        for j in range(3):
            q,r=policy(*correct(data,[u[j] for u in a],1.))
            actions[f"seed{j}_initial"]=q
            actions[f"seed{j}_post"]=r
        rows={k:summary(truth,v,incumbent)for k,v in actions.items()}
        tab[mode]=rows
        save(DIR/f"{tag}_{mode}.npz",**actions)
        print(tag,mode,[(k,round(v["y"][0],5),round(v['risk'],4)) for k,v in rows.items() if k.startswith('full')])
    report("b2_decisions_"+tag,source=sha(Path(__file__)),inputs=dec.source(),n=len(incumbent)//6,columns=FIELDS,table=tab)
if __name__=="__main__":
    verify();compare(sys.argv[1],sys.argv[2:] or net.MODES)
