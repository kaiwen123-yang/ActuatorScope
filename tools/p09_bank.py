"""AS-P09B. Open development, not confirmation. No saved checkpoints or device I/O.
Cross contribution of common trajectory and action increments, under three unknowns.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from p09_new import source, save
from p09_saturation import plant, OUT, digest, require

GRID = list(product((.60,.89,1.18),(125.,215.,305.),(2.25,2.55,2.85)))


def simulate(args):
    u,params=args
    rx=np.empty((600,len(u[0]),2))
    q=plant(u,*params,telemetry=rx)[0]
    return q.transpose(1,2,0),np.rint(rx[479:599]/[.0001,.01]).transpose(1,0,2)


def rms(x):
    return 1000*np.sqrt((x*x).mean(axis=-1))


def predict(u,received,ref,workers):
    # This function does not receive any of the three plant parameter vectors.
    # The initial rest state and the full preissued command schedule are known.
    jobs=[(u,np.asarray(g)[:,None,None]) for g in GRID]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        y,rx=zip(*pool.map(simulate,jobs))
    y=np.stack(y,axis=1).astype(float)     # [parent, model, plan, t]
    rx=np.stack(rx,axis=1)
    error=((rx-received[:,None])**2).mean((2,3))
    deviation=y-y[:,:,:1]
    for n in range(len(u[0])):
        for j in range(1,u.shape[2]):
            cut=np.flatnonzero(u[600:,n,j]!=u[600:,n,0])[0]
            require((deviation[n,:,j,:cut+1]==0).all(),"premature branch")
    members=rms(y-ref[:,None,None])
    for key in ('nominal','uniform','best','top4','soft'):
        if key=='nominal':
            w=np.eye(len(GRID))[np.full(len(y),13)]
        elif key=='uniform':
            w=np.ones_like(error)
        elif key=='best' or key=='top4':
            # Average across exact ties, including any ties on the fourth distance.
            k=0 if key=='best' else 3
            w=(error<=np.sort(error)[:,k:k+1]).astype(float)
        else:
            w=1/(1+error)
        w=w/w.sum(1,keepdims=True)
        mean=np.einsum('nm,nmjt->njt',w,y)
        cost=(w[:,:,None]*members).sum(1)
        value=cost.min(1)-(w*members.min(2)).sum(1)
        spread=np.sqrt((w[:,:,None]*(rms(deviation-(mean-mean[:,:1])[:,None])**2)).sum(1))
        require((value>=-1e-10).all(),"negative perfect-information value")
        yield key,mean,cost,value,spread[:,1:].mean(1),1/(w*w).sum(1)


def check(name,rows,write):
    path=OUT/('p09_bank_'+name+'.csv')
    if write:
        with path.open('w',encoding='utf-8',newline='') as f:
            fcsv=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            fcsv.writeheader()
            fcsv.writerows(rows)
    with path.open(encoding='utf-8') as f:
        stored=list(csv.DictReader(f))
    require(len(stored)==len(rows),name)
    for a,b in zip(stored,rows):
        require(a.keys()==b.keys(),name)
        for k,v in b.items():
            if isinstance(v,str):
                require(a[k]==v,k)
            else:
                np.testing.assert_allclose(float(a[k]),v,rtol=1.e-6,atol=1.e-8)


def quarter(score,loss):
    # Choose 32 parents by score. Fractional tie inclusion at the boundary.
    score=np.round(score,10)
    threshold=np.sort(score)[-32]
    n=(score>threshold).sum()
    return (loss[score>threshold].sum()+(32-n)*loss[score==threshold].mean())/32


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    (u,*params),r,meta=source()
    save('inputs',meta,False)
    ref=r.T
    truth,rx=simulate((u,params))
    with (OUT/'p09_new_parents.csv').open(encoding='utf-8') as f:
        audit=[x for x in csv.DictReader(f) if x['age_ms']=='1']
    require([digest(a.T) for a in truth]==[a['q_sha256'] for a in audit],"q hashes")
    truth=truth.astype(float)
    costs=rms(truth-ref[:,None])
    oracle=costs.min(axis=1)
    def regret(j):
        return costs[np.arange(len(j)),j]-oracle
    groups=[]
    detail=[]
    metrics={}
    for key,y,cost,value,spread,neff in predict(u,rx,ref,args.workers):
        error=y-truth
        action=rms(error[:,1:]-error[:,:1]).mean(1)
        centre=rms(error[:,0])
        use_mean=rms(y-ref[:,None]).argmin(1)
        use_cost=cost.argmin(1)
        # Oracle substitutions are diagnostic only. They do not enter predict().
        true_base=regret(rms(y-error[:,:1]-ref[:,None]).argmin(1))
        true_diff=regret(rms(truth+error[:,:1]-ref[:,None]).argmin(1))
        c=regret(use_cost)
        d=regret(use_mean)
        for i,item in enumerate(meta):
            detail.append(dict(model=key,parent=item['parent'],effective=neff[i],
                       base=centre[i],action=action[i],spread=spread[i],info=value[i],
                       true_opt=costs[i].argmin(),mean_pick=use_mean[i],cost_pick=use_cost[i],
                       mean_loss=d[i],cost_loss=c[i],true_base=true_base[i],true_diff=true_diff[i]))
        metrics[key]=dict(base=centre,action=action,mean_loss=d,cost_loss=c)
        groups.append(dict(model=key,parents=len(y),effective=neff.mean(),base=centre.mean(),
                     action=action.mean(),p95=np.quantile(action,.95),
                     mean_loss=d.mean(),cost_loss=c.mean(),orig_loss=regret(np.zeros(len(y),int)).mean(),
                     mean_misses=(d>1.e-9).sum(),cost_misses=(c>1.e-9).sum(),
                     changed=(use_mean!=use_cost).sum(),true_base=true_base.mean(),
                     true_diff=true_diff.mean(),avg_info=value.mean(),top32_loss=quarter(value,c),
                     top32_by_spread_loss=quarter(spread,c)))
    ix=np.random.default_rng(9121612).integers(128,size=(10000,128))
    pairs=[]
    for a,b in [('best','nominal'),('top4','best'),('soft','best')]:
        for name,x in metrics[a].items():
            delta=x-metrics[b][name]
            lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
            pairs.append(dict(model=a,against=b,metric=name,change=delta.mean(),
                       lower=lo,upper=hi,better=(delta < -1.e-9).sum(),worse=(delta > 1.e-9).sum()))
    check('pairs',pairs,args.write)
    check('parents',detail,args.write)
    check('summary',groups,args.write)
    print('PASS: 128 verified references, 27*128*7 plans, 5 readouts, 640 rows.')


if __name__=='__main__':
    main()
