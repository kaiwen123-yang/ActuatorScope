"""Independent ledger for U closed-loop commitments. No learned observer is queried for scoring."""
import sys
import numpy as np
from scipy.stats import t
from core38 import D,DOC,SRC,read,write,save,load,signed,sha
from program_data38 import U,S,KINDS,LOOP,assign
import program_control38 as c
import program_data38 as plant
import control_audit38 as audit
import closed38 as sim
import laws37

BASE=c.C/"ledger"
BASE.mkdir(exist_ok=True)
METRICS=("gain_mrad","eligible_mrad","violate","harm","trigger")
TABLES=("program_control","program_sample","program_native","program_guard","program_control_old",
        "program_controls_changed","program_requests")


def origin():
    return {**c.source(),**signed(__file__,audit.__file__,sim.__file__,laws37.__file__)}


def read_cell(rule,m,tag,kind,head):
    info=c.record(rule,m)
    assert head["files"][info.name]==sha(info)
    q=c.path(rule,m,tag,kind)
    b=q.with_suffix(".json")
    assert read(info)["files"][b.name]==sha(b)
    meta=read(b)
    assert meta["hash"]==sha(q) and meta["dataset"]==sha(plant.filenames(tag)[2])
    return load(q)


def replay(kind,v,h,plans):
    n,k,T=plans.shape
    assert T==20 and v["cmd"].shape==(n,160) and h["noise"].shape[1]>=20
    rep=lambda x:np.repeat(x,k,axis=0)
    z,x=rep(h["z"]),rep(h["x"])
    previous=rep(v["cmd"][:,-1])
    observed=rep(v["packet"][:,-1])
    seq=[]
    law=laws37.CONTINUE
    assert law.integral==0. and law.current==0. and law.name=="dev"
    # Include all remaining scheduled actions. At every instant a branch uses its own packets.
    ref=rep(v["ref"][:,:20]).astype("d")
    offsets=plans.reshape(n*k,20)
    noise=rep(h["noise"][:,:20])
    for tick in range(T):
        goal=ref[:,tick]
        request=goal+law.p*(goal-observed[:,0])-law.d*observed[:,1]+offsets[:,tick]
        low=np.maximum(previous-law.slew,-.15)
        high=np.minimum(previous+law.slew,.15)
        u=np.minimum(np.maximum(request,low),high)
        assert np.max(abs(u))<=.1500001 and np.max(abs(u-previous))<=.0470001
        x,y,g,_=plant.simulate(kind,z,u[:,None],x,previous,160+tick,grid=True)
        seq.append(np.column_stack([u,y[:,0,:6],g[:,0]]))
        observed=plant.basic.ref.receive(y[:,0],noise[:,tick])
        previous=u
    return np.stack(seq,1).reshape(n,k,T,13)


def baseline(kind,v,h):
    ref=v["ref"][:,:20].astype("d")
    y=replay(kind,v,h,np.zeros((len(ref),1,20),"f"))[:,0]
    return y,audit.recompute(y,h["past"],ref)


def ledger(kind,v,h,data,y0,c0):
    n=len(y0)
    plans,info=data["plans"],data["decision"]
    assert plans.shape==(n,4,20)and info.shape==(n,4,13)
    assert np.isfinite(plans).all()and abs(plans).max()<=.029401
    change=data["forecast"]
    assert change.shape==(n,4,17,5)
    valid=((change[...,0]>.01)&(change[...,1:]<=sim.EPS).all(-1)&(data["risk"]<=.15))
    valid[...,0]=True
    expected=np.where(valid,change[...,0],-np.inf)
    expected[...,0]=0.
    np.testing.assert_array_equal(valid,data["allowed"])
    np.testing.assert_array_equal(expected.argmax(-1),info[...,0])
    np.testing.assert_array_equal(valid.sum(-1)-1,info[...,1])
    selection=change[np.arange(n)[:,None],np.arange(4)[None],info[...,0].astype(int)]
    np.testing.assert_array_equal(selection,info[...,2:7])
    assert (selection[...,1:]<=sim.EPS+1.e-8).all()
    oldplan=np.zeros_like(plans[:,0])
    for j,tick in enumerate(c.ORDERS):
        np.testing.assert_array_equal(plans[:,j,:tick+1],oldplan[:,:tick+1])
        keep=info[:,j,0]==0.
        np.testing.assert_array_equal(plans[keep,j],oldplan[keep])
        oldplan=plans[:,j]
    actual=replay(kind,v,h,plans)
    np.testing.assert_array_equal(actual[:,-1],data["trace"])
    prev=y0
    first=np.full((n,4),-1,int)
    for j,tick in enumerate(c.ORDERS):
        np.testing.assert_array_equal(prev[:,:tick+1],actual[:,j,:tick+1])
        diff=abs(actual[:,j,:,0]-prev[:,:,0])>sim.EPS
        first[:,j]=np.where(diff.any(-1),diff.argmax(-1),-1)
        assert np.all((first[:,j]<0)|(first[:,j]>=tick+1))
        prev=actual[:,j]
    ref=v["ref"][:,:20].astype("d")
    cost=sim.costs(actual,ref,h["past"])
    for j in range(4):
        np.testing.assert_allclose(cost[:,j],audit.recompute(actual[:,j],h["past"],ref),atol=1.e-9,rtol=0.)
    benefit=cost-c0[:,None]
    benefit[...,0]*=-1.
    marginal=np.diff(benefit,axis=1,prepend=np.zeros_like(benefit[:,:1]))
    np.testing.assert_allclose(marginal.sum(1),benefit[:,-1],atol=1.e-10,rtol=0.)
    end=abs(actual[:,-1,:,0]-y0[:,:,0])>sim.EPS
    return dict(baseline=c0,total=benefit[:,-1],marginal=marginal,first=first,changed=end.any(-1),
                choice=info[...,0].astype("i"),allowed=valid.sum(-1)-1,selected=selection)


def path(tag,kind):
    return BASE/f"{tag}_{kind}.npz"


def generate(tag,kind):
    assert tag in LOOP and kind in KINDS
    head=read(c.LOCK)
    assert head["source"]==c.source() and head["arms"]==458752
    i=KINDS.index(kind)
    v,h=[c.pred.profile(plant.data(tag,g),i)for g in (False,True)]
    y0,c0=baseline(kind,v,h)
    rows=[]
    for rule,m in c.JOBS:
        a=read_cell(rule,m,tag,kind,head)
        b=ledger(kind,v,h,a,y0,c0)
        rows.append(b)
        print(rule,m,len(rows),flush=True)
    q=path(tag,kind)
    save(q,**{k:np.stack([a[k]for a in rows])for k in rows[0]})
    write(q.with_suffix(".json"),dict(source=origin(),lock=sha(c.LOCK),sha=sha(q),rows=len(rows),
             replays=len(rows)*4096,arms=len(y0),tasks=c.JOBS))


def read_ledger(tag,kind):
    q=path(tag,kind)
    meta=read(q.with_suffix(".json"))
    assert meta["source"]==origin() and meta["sha"]==sha(q) and meta["lock"]==sha(c.LOCK)
    assert meta["tasks"]==[list(pair)for pair in c.JOBS]
    return load(q)


def compare(tag,kind,rule,m,key,a,b,family):
    sign=-1 if key in ("violate","harm") else 1
    x=(a[key]-b[key])*sign
    n=len(x)
    assert n==512
    d=x.mean()
    err=-t.ppf(.025/family,n-1)*x.std(ddof=1)/np.sqrt(n)
    return dict(group=tag,profile=kind,rule=rule,reference=m,metric=key,parents=n,family=family,
           drive=a[key].mean(),other=b[key].mean(),benefit=d,low=d-err,high=d+err,
           positive=int(d>err),negative=int(d < -err),wins=int((x>1.e-9).sum()),losses=int((x< -1.e-9).sum()),
           worst_5pct=np.sort(x)[:26].mean(),worst=x.min())


def summaries(tag,kind,v,values,masks,requests):
    all_stats={}
    anyarm=lambda a:a.reshape(-1,2).any(1)
    for j,(rule,m)in enumerate(c.JOBS):
        a={k:b[j]for k,b in v.items()}
        d=a["total"]
        ch=a["changed"]
        burden=(d[:,1:]>sim.EPS).any(-1)
        hurt=d[:,0] < -sim.EPS
        stats=audit.reduction(d,ch)
        all_stats[rule,m]=stats
        parents=len(stats["gain_mrad"])
        count=int(anyarm(ch).sum())
        worse=int(anyarm(ch&burden).sum())
        tail=np.sort(stats["gain_mrad"])
        common=dict(group=tag,profile=kind,rule=rule,model=m,parents=parents)
        values.append(dict(**common,**{k:stats[k].mean()for k in METRICS},
            actual_triggers=count,bad_triggers=worse,rate=worse/count if count else "",
            arms=int(ch.sum()),bad_arms=int((ch&burden).sum()),
            harm_and_active=int(anyarm(ch&hurt).sum()),excess01=stats["excess01"].mean(),
            any_failure=int(anyarm(hurt|burden).sum()),tail_mrad=tail[:26].mean(),worst_mrad=tail.min(),
            strict_gain_mrad=np.where(anyarm(burden),0.,stats["gain_mrad"]).mean(),
            baseline_mrad=a["baseline"][:,0].mean(),**dict(zip(sim.COST_NAMES[1:],d[:,1:].mean(0)))))
        for k,name in enumerate(sim.COST_NAMES[1:],1):
            masks.append(dict(**common,cost=name,mean=d[:,k].mean(),peak=d[:,k].max(),
                 any=int(anyarm(d[:,k]>sim.EPS).sum()),active=int(anyarm((d[:,k]>sim.EPS)&ch).sum()),
                 any_above01=int(anyarm(d[:,k]>.01).sum())))
        for r,tick in enumerate(c.ORDERS):
            q=a["marginal"][:,r]
            own=a["first"][:,r]>=0
            bad=(q[:,1:]>sim.EPS).any(-1)
            requests.append(dict(**common,request=tick,arms=len(own),chosen=int((a["choice"][:,r]!=0).sum()),
                 offered=int((a["allowed"][:,r]>0).sum()),changes=int(own.sum()),bad=int((bad&own).sum()),
                 harmed=int(((q[:,0]<-sim.EPS)&own).sum()),succeed=int(((q[:,0]>sim.EPS)&own&~bad).sum()),
                 gain_mrad=q[:,0].mean(),predicted_suffix_mrad=a["selected"][:,r,0].mean()))
    return all_stats


def report():
    values,main,native,guard,old,masks,requests=[[]for k in TABLES]
    checks={}
    for tag in LOOP:
        for kind in KINDS:
            v=read_ledger(tag,kind)
            checks[path(tag,kind).stem]=sha(path(tag,kind).with_suffix(".json"))
            stats=summaries(tag,kind,v,values,masks,requests)
            for rule,m in c.JOBS:
                if m=="drive":
                    continue
                table,n=(old,320)if m in c.pred.OLD else (native,400)if rule=="native"else (
                           guard,400)if rule=="guard"else(main,800)
                for key in METRICS:
                    table.append(compare(tag,kind,rule,m,key,stats[rule,"drive"],stats[rule,m],n))
    tables=(values,main,native,guard,old,masks,requests)
    assert [len(a)for a in tables]==[448,800,400,400,320,5376,1792]
    hashes={}
    for label,rows in zip(TABLES,tables,strict=True):
        f=S/(label+".csv")
        sim.export(f,rows)
        hashes[f.name]=sha(f)
    write(S/"control_result.json",dict(lock=sha(c.LOCK),ledger=checks,source=origin(),
          arms=458752,commitments=1835008,comparisons=1920,parents=2048,scores=hashes))
    print("verified",len(values),len(checks),flush=True)


def pilot():
    import torch as th
    c.pred.setup()
    heads=c.swap.gate()
    v,h=c.pilot_case()
    y0,c0=baseline("standard",v,h)
    th.manual_seed(6101)
    for rule,m in (("guard","drive"),("native","worlds"),("direction","neural"),("fixed","T_point")):
        model=c.pred.fetch(m,6101)if m in c.pred.OLD else c.pred.model.Joint(m).eval().cuda()
        a=c.episode(m,model,rule,heads,v,h,"standard",True)
        rec=ledger("standard",v,h,a,y0,c0)
        print(rule,m,float(abs(rec["marginal"].sum(1)-rec["total"]).max()))
    write(S/"replay_pilot.json",dict(source=origin(),n=len(y0)))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        generate(*sys.argv[1:])
