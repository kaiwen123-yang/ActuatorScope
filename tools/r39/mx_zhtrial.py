"""Blindly generated, frozen choices tested on entirely new development parents."""
from zh_bank import (ACTIONS,setup,system,generate,observable,gate_model,sw_sample,load_control,weigh,episode,wrap)
from mx_zhcheck import CF,KINDS,load
from zh_choice import net_input,ranks
from mx_zxtrial import nominal,old,precommit,request,tag,tables,adjust,joint_contact,export
from mx_flow import DIR,dep,verify,Task,result
from pathlib import Path
import numpy as np,sys,os,json
ROOTS=(4170031,4170032)
TESTS=tuple((r,i)for r in ROOTS for i in range(72))
NAMES=(*ACTIONS,"nr",*KINDS,"point","prior_rms","cautious")
TRIAL=CF+("mx_zhtrial.py","mx_zxtrial.py",DIR/"zhcheck/summary/done.json")
def locked(s,m,w,r,i,n,prior,b,c,policy,gate):
    choice,_,h=precommit(s,m,w,r,i,gate)
    tap=2*int(choice[-1])
    ctx=system(s,m,w,r,i,tap,n,prior,b,c)
    np.testing.assert_array_equal(choice,request(ctx[-1],gate)[0])
    z=generate(ctx);d=observable(ctx,z);x=net_input(d)
    rule={k:ranks(x,g)for k,g in policy.items()}
    index=[int(rule[k]["rank"].item())for k in KINDS]
    q=rule["paired"];idx=index[0]
    ok=d["ok"]
    base=int(np.where(ok,-d["ref"][:,1],-np.inf).argmax())if ok.any()else 0
    cautious=idx if q["p"][0,0,idx,3]<.04 and q["p"][0,0,idx,2]>.20 else 0
    index.extend([int(q["point"].item()),base,cautious])
    assert all(t==0 or ok[t]for t in index)
    a,d0,pkt=nominal(s,m,w,r,i)
    original=old(a,pkt,m)[0]
    act=np.concatenate([z,original[None],z[index]])
    probes=np.full(len(act),tap,dtype=int);probes[[0,len(z)]]=0
    assert len(act)==len(NAMES)and not np.delete(act,len(z),0)[:,:5].any()
    return act,probes,index,d0["cmd"],ctx[-1]["cmd"]
def freeze(r,i,out):
    m,w,n,prior,b,c=setup();p={k:load(k)for k in KINDS}
    s=sw_sample(r,i);gate=gate_model()
    data=[locked(s,m,g[0],r,i,n,prior,b,c,p,gate)for g in w]
    x,prep,ix,cmd,sensor=map(np.stack,zip(*data))
    np.savez(out/"choice.npz",u=x,tap=prep,selected=ix,cmd=cmd,sensor=sensor)
    result(dict(r=r,i=i,rules=NAMES))
def measure(r,i,out):
    x=np.load(dep(tag(r,i))/"choice.npz")
    m=load_control(["fuse"]);w=weigh();s=sw_sample(r,i)
    y=[];count=0
    for j,g in enumerate(w):
        row=[]
        for rep in (0,1):
            for den in (2,4):
                memo={};values=[]
                for t,(z,tap)in enumerate(zip(x["u"][j],x["tap"][j])):
                    k=int(tap),z.tobytes()
                    if k not in memo:
                        a=episode(s,m,g[0],r,i,int(tap),wrap(z),sub=den,rep=rep);count+=1
                        if den==2:np.testing.assert_array_equal(a["cmd"][:25],x["sensor"if tap else "cmd"][j])
                        memo[k]=a["y"]
                    values.append(memo[k])
                row.append(values)
        y.append(row)
    assert np.isfinite(y).all()
    np.savez(out/"test.npz",y=y)
    result(dict(r=r,i=i,calls=count))
def close(out):
    y=[];choice=[];calls=0;tap=0
    for r,i in TESTS:
        k=tag(r,i);p=dep("run"+k)
        d=np.load(dep(k)/"choice.npz");choice.append(d["selected"])
        tap+=int((d["tap"][:,NAMES.index("paired")]>0).sum())
        y.append(np.load(p/"test.npz")["y"])
        calls+=json.loads((p/"result.json").read_text())["calls"]
    y=np.stack(y);choice=np.stack(choice)
    pairs=[("paired",k)for k in NAMES if k not in ("paired","hold")]
    v=tables(out,"decision",y,NAMES,pairs,{"generated":list(range(1,len(ACTIONS))),"chosen":[NAMES.index("paired")]})
    adjust(out,"h3")
    tab=[];cases=[]
    for j,rule in enumerate(NAMES[len(ACTIONS)+1:]):
        votes=choice[:,:,j];counts=np.bincount(votes.ravel(),minlength=len(ACTIONS))
        tab.append(dict(rule=rule,parents=144,decisions=432,unanimous=int((np.ptp(votes,axis=1)==0).sum()),
                 **{k:int(n)for k,n in zip(ACTIONS,counts)}))
    for j,t in enumerate(NAMES):
        for h in np.flatnonzero(v["joint"][:,j]):
            r,i=TESTS[h]
            cases.append(dict(root=r,i=i,rule=t,large=int(v["large"][h,j]),
              min_N=float((y[h,:,:,0,1]-y[h,:,:,j,1]).min())))
    export(out/"votes.csv",tab)
    if cases:export(out/"witness.csv",cases)
    result(dict(n=144,roots=ROOTS,taps=tap,logical=144*12*len(NAMES),calls=calls,arms=NAMES))
def plan():
    jobs={}
    for r,i in TESTS:
        q=tag(r,i)
        jobs[q]=Task("mx_zhtrial.py",("lock",r,i),files=TRIAL)
        jobs["run"+q]=Task("mx_zhtrial.py",("measure",r,i),(q,))
    jobs["summary"]=Task("mx_zhtrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":close(out)
    else:dict(lock=freeze,measure=measure)[op](int(sys.argv[2]),int(sys.argv[3]),out)
