"""Closed-loop factorial evaluation with one observer and one replay ledger per actual policy."""
import itertools,sys,time,fcntl
import numpy as np
import torch as t
from scipy.stats import t as student
from core38 import SEEDS,read,write,save,load,sha,signed
import factor38 as f
from factor38 import ROOT,TAGS,RULES,CONDITIONS,p,sim,S,get,assign,batch
from control_audit38 import recompute
from after38 import wait_stage
import episode38 as ep

K=len(RULES)
KEYS=("gain_mrad","eligible_mrad","violate","harm","trigger")
BINARY=np.array([[int(c=="W")for c in role]for role in RULES])
AXES=("generate","rank","screen")


def sign():
    return dict(code=sha(__file__),core=f.versions(),pilot=sha(S/"pilot.json"),data=sha(ROOT/"input/locked.json"))


class Solver:
    def __init__(self,judges,n):
        self.judges=judges
        self.n=n
        self.first=None

    @t.inference_mode()
    def __call__(self,name,net,u,rx,fit,target,incumbent,lag,rule,check=False):
        n,L=u.shape
        assert n==K*self.n
        ids=np.arange(n)//self.n
        # No label or role from the paired arm enters the observer. All roles execute independently.
        answer=np.empty_like(incumbent)
        log=np.empty((n,6),"f")
        parts=np.empty((n,6),"f")
        for j in range(0,n,384):
            lines=np.arange(j,min(j+384,n))
            idx=np.pad(lines,(0,384-len(lines)),mode="edge")
            a,b,c=batch(net,self.judges,u[idx],rx[idx],{k:v[idx]for k,v in fit.items()},
                     target[idx],incumbent[idx],lag,rule,ids[idx],check)
            answer[lines],log[lines],parts[lines]=a[:len(lines)],b[:len(lines)],c[:len(lines)]
        np.testing.assert_array_equal(answer[:,:lag],incumbent[:,:lag])
        if self.first is None:
            cells=parts.reshape(K,self.n,6)
            np.testing.assert_array_equal(cells,np.broadcast_to(cells[0],cells.shape))
            self.first=cells[0]
        assert (log[:,2:]<=sim.EPS+1.e-8).all() and np.isfinite(answer).all()
        return answer,log,log[:,:1]


def key(tag,lag,filtering,seed):
    return ROOT/"paths"/f"{tag}_{lag}_{int(filtering)}_{seed}.npz"


def evaluate(tag,lag,filtering,seed,net,judges,stamp):
    out=key(tag,lag,filtering,seed)
    meta=out.with_suffix(".json")
    if meta.exists():
        r=read(meta)
        assert r["version"]==stamp and sha(out)==r["trajectory"]
        return
    v,h=get(tag)
    idx=np.flatnonzero(assign(tag)==seed)
    assert (idx[::2]%2==0).all() and np.array_equal(idx[::2]+1,idx[1::2])
    who=np.tile(idx,K)
    visible={k:x[who]for k,x in v.items()}
    hidden={k:x[who]for k,x in h.items()}
    solver=Solver(judges,len(idx))
    start=time.monotonic()
    a=ep.episode(tag,"belief",net,lag,filtering,visible,hidden,solver)
    save(out,arms=idx,terms=solver.first,**{k:q for k,q in a.items()if k in ("trace","plans","decision")})
    write(meta,dict(version=stamp,trajectory=sha(out),wall=time.monotonic()-start,arms=len(idx)))
    print("locked",tag,lag,int(filtering),seed,len(idx),round(time.monotonic()-start,1),flush=True)


def recover(tag,lag,filtering,stamp):
    v,h=get(tag)
    total=np.full((K,1024,13),np.nan)
    fork=np.full((K,1024),-2,int)
    terms=np.full((1024,6),np.nan)
    chosen=np.zeros((K,1024,4),int)
    for seed in SEEDS:
        path=key(tag,lag,filtering,seed)
        meta=read(path.with_suffix(".json"))
        assert meta["version"]==stamp and meta["trajectory"]==sha(path)
        z=load(path)
        ids=z["arms"]
        np.testing.assert_array_equal(ids,np.flatnonzero(assign(tag)==seed))
        who=np.tile(ids,K)
        visible={k:x[who]for k,x in v.items()}
        hidden={k:x[who]for k,x in h.items()}
        r=ep.replay(tag,z,visible,hidden,lag)
        price=recompute(z["trace"],hidden["past"],visible["ref"][:,:20].astype("d"))
        effect=price-r["baseline"]
        effect[:,0]*=-1.
        np.testing.assert_allclose(effect,r["total"],rtol=0.,atol=1.e-9)
        total[:,ids]=r["total"].reshape(K,len(ids),13)
        fork[:,ids]=r["fork"].reshape(K,len(ids))
        chosen[:,ids]=z["decision"][...,0].reshape(K,len(ids),4).astype(int)
        terms[ids]=z["terms"]
    assert np.isfinite(total).all() and np.isfinite(terms).all() and fork.min()>=-1
    return total,fork,terms,chosen


def paired(x):
    return x.reshape(K,-1,2).mean(2)


def stats(tag,lag,filtering,values):
    delta,fork,terms,chosen=values
    base=dict(group=tag,lag=lag,guard=int(filtering))
    gain=delta[...,0]
    bad=(delta[:,:,1:]>sim.EPS).any(2)
    touch=fork>=0
    event=lambda x:x.reshape(K,-1,2).any(2).astype(float)
    data=dict(gain_mrad=paired(gain),eligible_mrad=paired(np.where(bad,0.,gain)),
              violate=event(bad),harm=event(gain< -sim.EPS),trigger=event(touch))
    avg=[]
    for i,version in enumerate(RULES):
        r={k:a[i].mean() for k,a in data.items()}
        n=int(event(touch)[i].sum())
        affected=int(event(bad&touch)[i].sum())
        arr=data["gain_mrad"][i]
        avg.append(dict(**base,rule=version,parents=len(arr),**r,
              active=n,bad_active=affected,conditional=affected/n if n else "",
              active_arms=int(touch[i].sum()),bad_arms=int((touch[i]&bad[i]).sum()),
              first_differs_from_www=int((chosen[i,:,0]!=chosen[-1,:,0]).sum()),
              first_differs_from_sss=int((chosen[i,:,0]!=chosen[0,:,0]).sum()),
              worst_mrad=arr.min(),tail_mrad=np.sort(arr)[:int(np.ceil(.05*len(arr)))].mean(),
              **dict(zip(sim.COST_NAMES[1:],delta[i,:,1:].mean(0)))))
    table,roles=[],[]
    def test(dest,name,k,d,family):
        if k in ("violate","harm"):
            d=-d
        n=len(d)
        gap=-student.ppf(.025/family,n-1)*d.std(ddof=1)/np.sqrt(n)
        estimate=d.mean()
        dest.append(dict(**base,effect=name,metric=k,parents=n,family=family,benefit=estimate,
                       low=estimate-gap,high=estimate+gap,positive=int(estimate>gap),negative=int(estimate< -gap)))
    for k,d in data.items():
        for op in ("SSS","WWW"):
            test(table,"SSW_"+op,k,d[RULES.index("SSW")]-d[RULES.index(op)],180)
        for q in (1,2,3):
            for subset in itertools.combinations(range(3),q):
                # Average over the other roles and use a full difference on all selected axes.
                scale=(2*BINARY[:,subset]-1).prod(1)/2**(3-q)
                assert scale.sum()==0 and abs(scale).sum()==2**q
                contrast=scale@d
                test(roles,"_".join(AXES[j] for j in subset),k,contrast,630)
    info=dict(**base,parents=512,histories=1024,
              **dict(zip(("J0_mrad","Jnew_mrad","D_J_abs_mrad","D_dynamics_abs_mrad",
                          "D_total_abs_mrad","threshold_change"),terms.mean(0))))
    return avg,table,roles,info


def report():
    stamp=sign()
    locked=read(S/"lock.json")
    assert locked["source"]==stamp
    groups,primary,interactions,identity=[],[],[],[]
    for tag in TAGS:
        for lag,filtering in CONDITIONS:
            for seed in SEEDS:
                f=key(tag,lag,filtering,seed).with_suffix(".json")
                assert locked["files"][f.name]==sha(f)
            a,b,c,d=stats(tag,lag,filtering,recover(tag,lag,filtering,stamp))
            groups.extend(a)
            primary.extend(b)
            interactions.extend(c)
            identity.append(d)
            print("replayed",tag,lag,filtering,flush=True)
    assert (len(groups),len(primary),len(interactions),len(identity))==(144,180,630,18)
    output={}
    for label,table in (("factor",groups),("factor_primary",primary),("factor_effects",interactions),
                       ("factor_gap",identity)):
        f=S/(label+".csv")
        sim.export(f,table)
        output[f.name]=sha(f)
    write(S/"done.json",dict(locked=sha(S/"lock.json"),outputs=output,parents=3072,arms=len(groups)*1024))
    print("verified",len(groups)*1024,flush=True)


def run():
    lock=(ROOT/"job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert f.versions()==read(S/"pilot.json")["software"]
    p.npred.setup()
    stamp=sign()
    nets={s:p.make("belief",s)for s in SEEDS}
    heads=f.swap.gate()
    files={}
    for tag in TAGS:
        for lag,guard in CONDITIONS:
            for seed in SEEDS:
                evaluate(tag,lag,guard,seed,nets[seed],heads,stamp)
                path=key(tag,lag,guard,seed).with_suffix(".json")
                files[path.name]=sha(path)
    assert len(files)==54 and stamp==sign()
    write(S/"lock.json",dict(source=stamp,files=files))
    report()


def test():
    data=np.zeros((8,1024,13))
    # Unit increments in W for generation and no other interaction.
    data[...,0]=BINARY[:,0,None]
    trials=(data,np.zeros((8,1024)),np.zeros((1024,6)),np.zeros((8,1024,4)))
    a,b,c,d=stats("dummy",1,False,trials)
    y={r["effect"]:r["benefit"] for r in c if r["metric"]=="gain_mrad"}
    assert y["generate"]==1. and sum(abs(v)for v in y.values())==1.
    print("factor signs",y)


if __name__=="__main__":
    {"test":test,"run":run,"report":report}[sys.argv[1]]()
