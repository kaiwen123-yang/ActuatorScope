"""One-state, simulation-only attention probe. No access to post-cut packets.
Fit H, diagnose N. All states except the inner integral are privileged at rollout.
OPENBLAS_NUM_THREADS=1 python -B tools/p09_attention.py [--write]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from p09_saturation import prepare, plant, digest, require, OUT


def task(tag, seed):
    rows, _, strong, u, ref, ratio, hz, limit = prepare(tag, seed)
    rx = np.empty((600, len(rows), 2))
    q, _, _, cut = plant(u, ratio, hz, limit, telemetry=rx)
    require(all(digest(q[:, i]) == row["q_sha256"] for i,row in enumerate(rows)), "q")
    return (u,ratio,hz,limit), rx, cut, q.astype(float), strong, ref


def features(rx, issued, last):
    # Sixteen source tokens plus four samples used by causal differences.
    # The last observed source stamp is last. No drive mode, limit, or plant ID.
    t = np.arange(last-19,last+1)
    a = np.rint(rx[t,:,0]/1e-4)*1e-4
    i = np.rint(rx[t,:,1]/.01)*.01
    v = (a[4:]-a[3:-1])/.001
    v4 = (a[4:]-a[:-4])/.004
    di = i[4:]-i[3:-1]
    e = issued[t[4:]-1]-a[4:]
    du = issued[t[4:]-1]-issued[t[4:]-2]
    age = np.broadcast_to((t[4:,None]-last)/15, v.shape)
    x = np.stack([e,v,v4,i[4:],di,du,age], axis=2).transpose(1,0,2)
    return x, .5994*v[-1]+.2975*i[-1]


def fit(x, y, z, seed, kind):
    # Two heads of width four. The static mixer reads the same 16 tokens via
    # learned time-only weights. The smaller-input MLP reads only the last token.
    attention = kind in ("mix","attn")
    rng=np.random.default_rng(seed)
    d=x.shape[-1]
    shapes=([(2,d,4)]*3+[(d+8,12),(12,)] if attention else [(d,40),(40,)])
    if kind=="mix":
        shapes=[(2,x.shape[1]),(2,d,4),(d+8,18),(18,)]
    def pack(ws):
        return np.concatenate([a.ravel() for a in ws])
    init=pack([rng.normal(size=s)*(.35/np.sqrt(s[-2] if len(s)>1 else s[0])) for s in shapes])
    def model(w,x,target=None):
        ws=[a.reshape(s) for a,s in zip(np.split(w,np.cumsum([np.prod(s) for s in shapes])[:-1]),shapes)]
        r=x[:,-1]
        if attention:
            if kind=="mix":
                logits=np.broadcast_to(ws[0],(len(x),2,x.shape[1]))
                v=np.einsum("ntd,hdk->nhtk",x,ws[1])
            else:
                Q,K,V=ws[:3]
                q=np.einsum("nd,hdk->nhk",r,Q)
                k,v=[np.einsum("ntd,hdk->nhtk",x,W) for W in [K,V]]
                logits=(k*q[:,:,None,:]).sum(-1)/2
            a=np.exp(logits-logits.max(-1,keepdims=True))
            a/=a.sum(-1,keepdims=True)
            pooled=(a[:,:,:,None]*v).sum(2)
            f=np.column_stack([r,pooled.reshape(len(x),-1)])
        else:
            f=r
        W,b=ws[-2:]
        u=np.tanh(f@W)
        output=u@b
        if target is None:
            return output
        error=output-target
        go=error/len(x)
        gh=go[:,None]*b*(1-u**2)
        grads=[f.T@gh,u.T@go]
        if attention:
            gp=(gh@W.T)[:,d:].reshape(len(x),2,4)
            gv=a[:,:,:,None]*gp[:,:,None,:]
            gl=(gv*(v-pooled[:,:,None,:])).sum(-1)
            if kind=="mix":
                grads=[gl.sum(0),np.einsum("ntd,nhtk->hdk",x,gv)]+grads
            else:
                gl=gl/2
                gq=(gl[:,:,:,None]*k).sum(2)
                gk=gl[:,:,:,None]*q[:,:,None,:]
                grads=[np.einsum("nd,nhk->hdk",r,gq)]+[
                    np.einsum("ntd,nhtk->hdk",x,g) for g in (gk,gv)]+grads
        return .5*np.mean(error**2)+.00005*w@w,pack(grads)+.0001*w
    # Directional gradient at the initial and a larger random point.
    for w in (init, rng.normal(size=len(init))*.25):
        a=rng.normal(size=len(w))
        a/=np.linalg.norm(a)
        def val(p):
            return model(p,x,y)[0]
        numeric=(val(w+a*1e-5)-val(w-a*1e-5))/2e-5
        np.testing.assert_allclose(numeric,model(w,x,y)[1]@a,rtol=1e-4,atol=1e-8)
    opt=minimize(model,init,args=(x,y),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=80,ftol=1e-13,gtol=1e-10))
    require(opt.status in (0,1) and np.isfinite(opt.fun),opt.message)
    return model(opt.x,z),len(init),opt.nit


def predict(train, test):
    x,base=features(train[1],train[0][0][:,:,0],598)
    z,physical=features(test[1],test[0][0][:,:,0],598)
    # Every later source and every future command can be deleted.
    short=features(test[1][:599],test[0][0][:599,:,0],598)
    for a,b in zip((z,physical),short):
        np.testing.assert_array_equal(a,b)
    y=train[2][9]-base
    mu=x.mean((0,1))
    sd=x.std((0,1)).clip(1e-8)
    x,z=[np.concatenate([(w-mu)/sd,np.ones((*w.shape[:2],1))],axis=2) for w in (x,z)]
    out=[('physics',0,0,0,physical)]
    for n in (1,16):
        p,t=[v[:,-n:].reshape(len(v),-1) for v in (x,z)]
        coef=np.linalg.solve(p.T@p+len(p)*.001*np.eye(p.shape[1]),p.T@y)
        out.append(('ridge'+str(n),0,len(coef),1,physical+t@coef))
    for kind in ('mlp','mix','attn'):
        for seed in (5101,5102,5103):
            result,pars,it=fit(x,y,z,seed,kind)
            out.append((kind,seed,pars,it,physical+result))
    return out


def run(args):
    fields,params,est,correct,q,strong,ref=args
    alt,_,_,cut=plant(*params,override_inner=est)
    np.testing.assert_array_equal(cut[:9],correct[:9])
    np.testing.assert_array_equal(cut[9],est)
    def rms(a):
        return 1000*np.sqrt((a**2).mean(0))
    cost=rms(q-ref[:,:,None])
    pred=alt.astype(float)
    choice=rms(pred-ref[:,:,None]).argmin(1)
    regret=cost[np.arange(len(cost)),choice]-cost.min(1)
    diff=pred-q
    action=rms(diff[:,:,1:]-diff[:,:,:1]).mean(1)
    result=[]
    for s in (0,1):
        m=strong==s
        result.append(dict(**fields,strong=s,parents=32,histories=int(m.sum()),
                           inner_rmse_V=np.sqrt(((est-correct[9])[m]**2).mean()),
                           action_mrad=action[m].mean(),p95_mrad=np.quantile(action[m],.95),
                           flips=int((choice[m]!=cost[m].argmin(1)).sum()),
                           regret_mrad=regret[m].mean(),worst_regret_mrad=regret[m].max()))
    paired = np.column_stack([action,regret]).reshape(2,64,2,2).mean((0,2))
    return result,paired


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    opt=parser.parse_args()
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        train,test=pool.map(task,['hidden','repeat'],[881216,881221])
        predictions=predict(train,test)
        jobs=[(dict(method=name,seed=seed,parameters=pars,steps=it),test[0],value,*test[2:])
              for name,seed,pars,it,value in predictions]
        stats=list(pool.map(run,jobs))
        rows=[row for pair,_ in stats for row in pair]
    strong=test[4][:128:2]
    vals=np.stack([a for _,a in stats])
    by_model={m:vals[[p[0]==m for p in predictions]].mean(0)
              for m in ("physics","ridge1","ridge16","mlp","mix","attn")}
    ix=np.random.default_rng(9121609).integers(32,size=(10000,32))
    for s in (0,1):
        for key in ("ridge16","mix","mlp"):
            d=(by_model["attn"]-by_model[key])[strong==s]
            print("strong",s,"attention minus",key,"action / regret (mrad)",d.mean(0),
                  np.quantile(d[ix].mean(1), [.025,.975],axis=0))
    path=OUT/'p09_attention.csv'
    if opt.write:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with path.open(encoding='utf-8') as f:
        for row,ref in zip(rows,csv.DictReader(f),strict=True):
            require(row["method"]==ref["method"],"model mismatch")
            for k in row.keys()-{"method"}:
                np.testing.assert_allclose(row[k],float(ref[k]),atol=1e-7,rtol=1e-5)
    print("PASS",len(rows),"diagnostic rows, 3 paired seeds. Simulation-only state substitution.")


if __name__=='__main__':
    main()
