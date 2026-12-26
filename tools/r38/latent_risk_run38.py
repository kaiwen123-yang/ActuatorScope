"""Policy-level simultaneous calibration. Compress only identical histories at action queries."""
from collections import defaultdict
import os,sys,time
import fcntl
from pathlib import Path
import numpy as np
import torch as t
from core38 import D,SRC,DOC,SEEDS,read,write,signed,sha,load,save
from latent_risk_features38 import ROOT,view,subset,indices,extract,signature,planner,ep,sim,CAL,REVIEW
import latent_certificate38 as cert
import latent_risk_fit38 as fit
from after38 import wait_stage

FOLDER=ROOT/"evaluation"
FOLDER.mkdir(exist_ok=True)
OPTIONS=cert.OPTIONS
K=len(OPTIONS)
WIDTH=13


def code():
    return dict(source=signed(__file__,cert.__file__,fit.__file__),model=signature(),
                calibrated_predictors=sha(ROOT/"fitted.json"))


def ranks(models,snap,panel,incumbent,ref,lag):
    plans,gain,pressure,w,dense,gw,path=panel
    x=extract(snap,panel,planner.tensor(incumbent),ref,lag)
    risk={k:net(x).sigmoid().amax(-1)for k,net in models.items()}
    output=[]
    # score, predicted gain as used for selection, four predicted increments, local warning
    for rule in ("mean","reserve","strict"):
        sel,rank,g,b=planner.old.select(gain,pressure,w,dense,gw,rule)
        output.append((rank,g,b,t.zeros_like(g)))
    base,g,b,_=output[0]
    for label in cert.LEARNERS:
        family="mean" if label=="mean_features" else "complete"
        r=risk[family+"_ordinary"]
        if label!="ordinary":
            r=t.maximum(r,risk[family+"_future"])
        nominal=t.isfinite(base) if label!="reconsider" else (b<=.01).all(-1)
        for threshold in cert.LEVELS:
            valid=nominal&(r<=threshold)&(g>.01)
            v=t.where(valid,g,-t.inf)
            v[:,0]=0.
            output.append((v,g,b,r))
    assert len(output)==K
    rank,objective,demand,chance=(t.stack(v,1) for v in zip(*output))
    picks=rank.argmax(-1)
    rows=t.arange(len(picks),device=x.device)[:,None]
    col=t.arange(K,device=x.device)[None]
    value=objective[rows,col,picks]
    costs=demand[rows,col,picks]
    warn=chance[rows,col,picks]
    original=t.isfinite(base)[rows,picks]
    # ID, admissible alternatives, predicted improvement and burdens, score, lifted veto, baseline ID,
    # baseline improved-any, gain under the old choice, posterior maximum.
    fallback=base.argmax(1)
    repeat=lambda v:v[:,None].expand(-1,K)
    stats=t.cat([picks[...,None],(t.isfinite(rank).sum(-1)-1)[...,None],value[...,None],costs,
                 warn[...,None],(~original)[...,None],repeat(fallback)[...,None],
                 repeat(fallback>0)[...,None],repeat(base.amax(-1))[...,None],
                 repeat(w.amax(-1))[...,None]],-1)
    assert stats.shape==(len(picks),K,WIDTH) and t.isfinite(stats).all()
    assert not stats[:,:-4,8].bool().any()
    assert (costs[:,:-4]<=sim.EPS+1.e-8).all() and (costs[:,-4:]<=.0100001).all()
    return plans[rows,picks].cpu().numpy(),stats.cpu().numpy()


class Solve:
    def __init__(self,models,rows,compact):
        self.models=models
        self.rows=rows
        self.compact=compact
        self.size=[]

    @t.inference_mode()
    def __call__(self,name,net,u,rx,fit,target,incumbent,lag,rule,check=False):
        n,H=u.shape
        assert n==self.rows*K and H>=160
        parent=np.arange(n)%self.rows
        policy=np.arange(n)//self.rows
        if self.compact:
            # Never pool two distinct physical histories. Keep all post-cut inputs and commitments in the key.
            key=np.column_stack((parent,u[:,160:],rx[:,160:].reshape(n,-1),incumbent))
            _,keep,rev=np.unique(key,axis=0,return_index=True,return_inverse=True)
            rev=rev.reshape(-1)
            reindex=keep[rev]
            for v in (u,rx,target,incumbent,*fit.values()):
                np.testing.assert_array_equal(v,v[reindex])
        else:
            keep=rev=np.arange(n)
        self.size.append(len(keep))
        plans=np.empty_like(incumbent)
        decisions=np.empty((n,WIDTH),"f")
        for j in range(0,len(keep),384):
            block=keep[j:j+384]
            # Use an identical numerical shape independent of the number of distinct policy histories.
            rows=np.pad(block,(0,384-len(block)),mode="edge")
            snap=planner.Snapshot(name,net,u[rows],rx[rows],subset(fit,rows))
            panel=planner.features(snap,target[rows],incumbent[rows],lag,"mean_dir","native",check)
            result,info=ranks(self.models,snap,panel,incumbent[rows],target[rows],lag)
            use=(rev>=j)&(rev<j+len(block))
            selector=(rev[use]-j,policy[use])
            plans[use]=result[selector]
            decisions[use]=info[selector]
        return plans,decisions,decisions[:,:1]


def broadcast(v):
    return {k:np.tile(x,(K,)+((1,)*(x.ndim-1)))for k,x in v.items()}


def execute(tag,net,models,lag,v,h,compact=True,pilot=False):
    row_count=len(v["cmd"])
    solver=Solve(models,row_count,compact)
    actual=broadcast(v)
    hidden=broadcast(h)
    trial=ep.episode(tag,"belief",net,lag,"all",actual,hidden,solver,pilot)
    return trial,solver.size


@t.inference_mode()
def pilot(models):
    v,h=view("pilot_shift")
    v,h=subset(v,slice(0,8)),subset(h,slice(0,8))
    net=planner.make("belief",6101)
    gaps=[]
    for lag in (4,1):
        x,counts=execute("pilot_shift",net,models,lag,v,h,True,True)
        y,_=execute("pilot_shift",net,models,lag,v,h,False,True)
        a=ep.episode("pilot_shift","belief",net,lag,("mean_dir","native"),v,h,planner.solve,True)
        for k in ("decision","plans","trace"):
            if k=="decision":
                np.testing.assert_array_equal(x[k][...,0],y[k][...,0])
                np.testing.assert_array_equal(x[k][:8,:,0],a[k][...,0])
            else:
                np.testing.assert_allclose(x[k],y[k],atol=1.e-5,rtol=1.e-5)
                np.testing.assert_allclose(x[k][:8],a[k],atol=1.e-5,rtol=1.e-5)
        np.testing.assert_array_equal(x["trace"],y["trace"])
        g=float(abs(x["trace"]-y["trace"]).max())
        gaps.append(dict(lag=lag,max_gap=g,unique=counts,original=len(x["trace"])))
        print("matched",lag,g,counts,flush=True)
    write(ROOT/"matrix_pilot.json",dict(checks=gaps,options=OPTIONS,version=code()))


@t.inference_mode()
def generate(tag,lag,models,stamp):
    assert tag in (*CAL,*REVIEW)
    if tag in REVIEW:
        assert read(ROOT/"selected.json")["code"]==stamp
    v,h=view(tag)
    for seed in SEEDS:
        rows=indices(tag,seed)
        key=f"{tag}_{seed}_{lag}"
        p=FOLDER/(key+".npz")
        a=FOLDER/(key+".json")
        if a.exists():
            mark=read(a)
            assert mark["sha"]==sha(p) and mark["source"]==stamp
            continue
        net=planner.make("belief",seed)
        tic=time.monotonic()
        reports=[]
        info=[]
        for j in range(0,len(rows),256):
            index=rows[j:j+256]
            x,counts=execute(tag,net,models,lag,subset(v,index),subset(h,index))
            reports.append({k:value.reshape(K,len(index),*value.shape[1:])for k,value in x.items()
                           if k in ("trace","decision","plans")})
            info.append(counts)
        outputs={k:np.concatenate([z[k] for z in reports],axis=1)for k in reports[0]}
        save(p,**outputs)
        write(a,dict(source=stamp,sha=sha(p),histories=len(rows),unique=info))
        print("locked",tag,seed,lag,len(rows),round(time.monotonic()-tic,1),flush=True)


def evaluate(tag,lag,stamp):
    v,h=view(tag)
    n=len(v["cmd"])
    records=defaultdict(list)
    for seed in SEEDS:
        key=f"{tag}_{seed}_{lag}"
        p=FOLDER/(key+".npz")
        a=read(FOLDER/(key+".json"))
        assert a["source"]==stamp and a["sha"]==sha(p)
        x=load(p)
        loc=indices(tag,seed)
        assert a["histories"]==len(loc)
        for j in range(0,len(loc),128):
            r=loc[j:j+128]
            flat={k:b[:,j:j+len(r)].reshape(K*len(r),*b.shape[2:]) for k,b in x.items()}
            actual=broadcast(subset(v,r))
            hidden=broadcast(subset(h,r))
            ledger=ep.replay(tag,flat,actual,hidden,lag)
            ledger["decisions"]=flat["decision"]
            ledger["arms"]=np.tile(r,K)
            for k,b in ledger.items():
                records[k].append(b.reshape(K,len(r),*b.shape[1:]))
    data={k:np.concatenate(z,axis=1) for k,z in records.items()}
    order=np.argsort(data["arms"][0])
    np.testing.assert_array_equal(data["arms"][:,order],np.tile(np.arange(n),(K,1)))
    data={k:b[:,order]for k,b in data.items() if k!="arms"}
    f=FOLDER/f"sum_{tag}_{lag}.npz"
    save(f,**data)
    return data


def summary(tag,lag,values,level):
    rows=[]
    d=values["total"]
    n=d.shape[1]//2
    assert d.shape==(K,2*n,13)
    for i,rule in enumerate(OPTIONS):
        gain=d[i,:,0]
        trigger=values["fork"][i]>=0
        burden=(d[i,:,1:]>sim.EPS).any(1)
        assert not (burden&~trigger).any()
        touch=trigger.reshape(n,2).any(1)
        bad=(burden&trigger).reshape(n,2).any(1)
        c=cert.certificate(n,touch.sum(),bad.sum(),level)
        a=gain.reshape(n,2).mean(1)
        overrides=values["decisions"][i,:,:,8]>0
        revisions=values["first"][i]>=0
        local=(values["marginal"][i,:,:,1:]>sim.EPS).any(2)
        rows.append(dict(group=tag,lag=lag,rule=rule,**c,
             gain_mrad=a.mean(),eligible_mrad=np.where(burden,0.,gain).mean(),
             harm=(gain< -sim.EPS).reshape(n,2).any(1).mean(),
             decision_differences=int((values["decisions"][i,:,:,0]!=values["decisions"][i,:,:,9]).sum()),
             changed_arms=int(trigger.sum()),bad_arms=int((burden&trigger).sum()),
             overrides=int(overrides.sum()),override_executed=int((overrides&revisions).sum()),
             override_bad=int((overrides&revisions&local).sum()),revisions=int(revisions.sum()),
             local_bad=int((local&revisions).sum()),tail_mrad=np.sort(a)[:int(np.ceil(.05*n))].mean(),
             worst_mrad=a.min(),over_01=(d[i,:,1:]>.01).any(1).reshape(n,2).any(1).mean(),
             **dict(zip(sim.COST_NAMES[1:],d[i,:,1:].mean(0)))))
    return rows


def choose(table,stamp):
    picked={}
    for lag in (4,1):
        winner=None
        best=-np.inf
        for name in OPTIONS:
            records=[x for x in table if x["lag"]==lag and x["rule"]==name]
            assert len(records)==2
            value=min(x["eligible_mrad"]for x in records)
            if all(x["accepted"] for x in records) and value>best:
                winner,best=name,value
        picked[str(lag)]=winner
    write(ROOT/"selected.json",dict(code=stamp,picked=picked,table=sha(ROOT/"risk_cal.csv")))
    return picked


def run():
    planner.npred.setup()
    lock=(ROOT/"cal.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    models=fit.fetch()
    stamp=code()
    assert read(ROOT/"matrix_pilot.json")["version"]==stamp
    for name,roots,level in (("cal",CAL,cert.CAL),("review",REVIEW,cert.CHECK)):
        out=ROOT/("risk_"+name+".csv")
        if (ROOT/(name+"_done.json")).exists():
            r=read(ROOT/(name+"_done.json"))
            assert r["signature"]==stamp and r["sha"]==sha(out)
            if name=="cal":
                assert r["selection"]==sha(ROOT/"selected.json")
            continue
        for tag in roots:
            for lag in (4,1):
                generate(tag,lag,models,stamp)
        assert code()==stamp
        table=[]
        for tag in roots:
            for lag in (4,1):
                data=evaluate(tag,lag,stamp)
                table+=summary(tag,lag,data,level)
                print("scored",tag,lag,flush=True)
        if name=="cal":
            sim.export(out,table)
            picked=choose(table,stamp)
        else:
            picked=read(ROOT/"selected.json")["picked"]
            for row in table:
                match=picked[str(row["lag"])]==row["rule"]
                row["selected"]=int(match)
                if not match:
                    row["accepted"]=""
            sim.export(out,table)
        write(ROOT/(name+"_done.json"),dict(signature=stamp,sha=sha(out),
            selection=sha(ROOT/"selected.json"),picked=picked,cases=len(table)))
        print(name,picked,len(table),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="after":
        wait_stage("riskfit")
        planner.npred.setup()
        pilot(fit.fetch())
        run()
    elif sys.argv[1]=="pilot":
        planner.npred.setup()
        pilot(fit.fetch())
    elif sys.argv[1]=="run":
        run()
    else:
        raise ValueError(sys.argv[1])
