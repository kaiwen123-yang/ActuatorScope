"""AS-P09N. Frozen single-state diagnostic. See p09_new_protocol.md.
Only synthetic data. No device I/O or original v1 labels.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from p09_saturation import plant, digest, OUT, require
from p09_attention import task, predict


def source():
    seeds=np.random.default_rng(9121610).choice(10000000,128,replace=False)+10000000
    u=np.zeros((800,128,7))
    r=np.zeros((200,128))
    rows=[]
    for n,seed in enumerate(seeds):
        g=np.random.default_rng(seed)
        ratio,hz,limit=g.uniform([.55,110,2.2],[1.23,320,2.9])
        sign=g.choice([-1,1])
        q0=g.uniform(-.03,.03)
        length=g.integers(12,45)
        flat=g.integers(3,11)
        depth=g.uniform(.08,.46)
        s=np.clip(np.arange(1,length+1)/(length-flat),0,1)
        u[:600,n,:]=q0
        u[600-length:600,n,:]-=sign*depth*(.5-.5*np.cos(np.pi*s[:,None]))
        duration=g.integers(75,181)
        dest=g.uniform(.02,.075)
        t=np.arange(200)
        r[:,n]=q0+sign*dest*(.5-.5*np.cos(np.pi*np.minimum(t/duration,1)))
        u[600:,n]=r[(t//17)*17,n,None]
        offset=g.integers(3)
        amp=g.uniform(.02,.04)
        for j in range(3):
            start=600+51*((j+offset)%3)
            u[start:start+51,n,2*j+1:2*j+3]+=amp*(2*j+1)*np.repeat([.5,1.,.5],17)[:,None]*[1,-1]
        rows.append(dict(parent=f'P09_{n+1:03}',seed=seed,ratio=ratio,hz=hz,limit=limit,
                         depth_rad=depth,pre_ms=length,hold_ms=flat,goal_ms=duration,rotation=offset,
                         command_hash=digest(u[:,n]),reference_hash=digest(r[:,n])))
    params=tuple(np.array([a[k] for a in rows])[:,None] for k in ('ratio','hz','limit'))
    return (u.astype('f').astype(float),*params),r.astype('f').astype(float),rows


def save(name,rows,write):
    path=OUT/('p09_new_'+name+'.csv')
    if write:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with path.open(encoding='utf-8') as f:
        inp=list(csv.DictReader(f))
    require(len(inp)==len(rows),name)
    for a,b in zip(inp,rows):
        require(a.keys()==b.keys(),name)
        for k,v in b.items():
            if isinstance(v,(float,np.floating)):
                np.testing.assert_allclose(float(a[k]),v,atol=1e-7,rtol=1.e-5)
            else:
                require(a[k]==str(v),f'{name} {k} {v}')


def evaluate(job):
    age,method,seed,est,params,r,truth,cut=job
    y,_,_,new=plant(*params,override_inner=est)
    np.testing.assert_array_equal(new[:9],cut[:9])
    diff=y.astype(float)-truth
    def rms(a):
        return 1000*np.sqrt((a**2).mean(0))
    action=rms(diff[:,:,1:]-diff[:,:,:1]).mean(1)
    target=rms(truth-r[:,:,None])
    selected=rms(y.astype(float)-r[:,:,None]).argmin(1)
    wrong=selected!=target.argmin(1)
    cost=target[np.arange(len(selected)),selected]-target.min(1)
    return dict(age_ms=age,model=method,seed=seed,parents=128,
                voltage_rmse_V=np.sqrt(np.mean((est-cut[9])**2)),
                action_mrad=action.mean(),p95_mrad=np.percentile(action,95),
                flips=wrong.sum(),regret_mrad=cost.mean(),max_regret_mrad=cost.max()),action,cost


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--freeze',action='store_true',help='stop before simulation scoring')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    params,ref,meta=source()
    u,ratio,hz,limit=params
    # Existing design and prediction digests are read-only, even with --write.
    def initialize(key):
        return args.write and args.freeze and not (OUT/('p09_new_'+key+'.csv')).exists()
    save('inputs',meta,initialize('inputs'))
    # Only the prefix is used for making the observations available to estimators.
    pre=u[:,:,:1].copy()
    pre[600:]=pre[599]
    rx=np.empty((600,len(meta),2))
    plant(pre,ratio,hz,limit,telemetry=rx)
    train=task('hidden',881216)
    frozen=[]
    for age in (1,5):
        # p09_attention indexes source 598; delay both observed streams and
        # corresponding issued commands by the extra lag. Only the tail is read.
        def shift(v):
            return np.pad(v[:600-age],((age-1,0),(0,0),(0,0)),mode='edge')
        test=((shift(pre),),shift(rx))
        require(len(test[1])==599 and (test[1][-1]==rx[599-age]).all(),"source cutoff")
        for key,seed,_,_,value in predict(train,test):
            frozen.append((age,key,seed,value))
    lock=[dict(age_ms=age,model=m,seed=s,estimate_sha256=digest(v)) for age,m,s,v in frozen]
    # digest is a little-endian float32 check. The solver uses float64 estimates.
    save('lock',lock,initialize('lock'))
    print('verified',len(frozen),'frozen estimates on',len(meta),'parents',flush=True)
    if args.freeze:
        return
    q,raw,_,cut=plant(*params)
    q=q.astype(float)
    touched=(np.abs(raw[:600,:,0])>limit[:,0]).any(0)
    print('clipped',touched.sum(),'at last slot',(np.abs(raw[599,:,0])>limit[:,0]).sum(),flush=True)
    for n,row in enumerate(meta):
        for j in range(3):
            end=1+51*((j+row['rotation'])%3)
            require((q[:end,n,2*j+1:2*j+3]==q[:end,n,:1]).all(),'branch prefix')
    jobs=[(*f,params,ref,q,cut) for f in frozen]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores=list(pool.map(evaluate,jobs))
    save('scores',[x[0] for x in scores],args.write)
    ix=np.random.default_rng(9121611).integers(128,size=(10000,128))
    pairs=[]
    parents=[]
    for age in (1,5):
        def method(name):
            a=[x for x in scores if x[0]['age_ms']==age and x[0]['model']==name]
            act,cost=np.mean([x[1:] for x in a],axis=0)
            tail=np.mean([x[0]['p95_mrad'] for x in a])
            return act,cost,tail
        act,cost,tail=method('attn')
        for n in range(128):
            row=dict(age_ms=age,parent=meta[n]['parent'],clipped=int(touched[n]),
                     still_599=int(abs(raw[599,n,0])>limit[n,0]),q_sha256=digest(q[:,n]))
            for name in ('physics','ridge1','ridge16','mlp','mix','attn'):
                a,c,_=method(name)
                row[name+'_action']=a[n]
                row[name+'_regret']=c[n]
            parents.append(row)
        for name in ('ridge16','mix','mlp','physics','ridge1'):
            a,c,t=method(name)
            delta=act-a
            lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
            gain=1-act.mean()/a.mean()
            ok=gain>=.1 and hi<0 and tail<=t and cost.mean()<=c.mean()
            pairs.append(dict(age_ms=age,reference=name,parents=len(act),
                              attention=act.mean(),baseline=a.mean(),delta=delta.mean(),
                              lower=lo,upper=hi,relative_gain=gain,p95_change=tail-t,
                              regret_change=(cost-c).mean(),passed=int(ok)))
    save('parents',parents,args.write)
    save('pairs',pairs,args.write)
    print('primary joint criterion:',all(r['passed'] for r in pairs[:2]))
    print('PASS: verified per-seed scores, grouped means and paired intervals.')


if __name__=="__main__":
    main()
