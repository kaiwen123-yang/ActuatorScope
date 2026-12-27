"""Post hoc, independent full-path re-execution and irreversible-prefix accounting for AB14."""
from base39 import *
from jobs39 import job,run
from scipy.stats import t as student
import phase_policy39 as rule
import phase_score39 as original
from phase_policy39 import TEST,CONDITIONS,FIRST,AFTER,sim,pred,train,data,d
from phase_plant39 import bank
from phase_screen39 import independent,laws37
from phase_data39 import u,ROOT,R

NAME="lead"
MODES=("active_read","direct_read","active_masked","direct_masked")
METHODS=("original","fine_fixed","fine_read")
STATIC=[Path(x.__file__)for x in (rule,original,data,d,sim,pred,train,bank,u,independent,laws37)]
CHECK=R/"phase_replay_pilot.json"
LOCK=R/"phase_recheck.json"
WORK=ROOT/"replay"
WORK.mkdir(exist_ok=True)


def source():
    return {**original.source(),**signed(__file__,*STATIC)}


def picks(before,after):
    n=len(before["choice"])
    row=np.arange(n)
    out=[]
    for i in range(4):
        p=before["choice"][:,i%2]
        a=after["selected"][row,p]if i<2 else np.broadcast_to(before["masked"][row,p,:,None],(n,2,2))
        out.append((p,a))
    out.append((np.zeros(n,int),np.zeros((n,2,2),int)))
    return tuple(np.stack(w)for w in zip(*out))


def rerun(k,v,h,first,paths,sub):
    n=len(v["cmd"])
    prefix,chosen=paths
    nm=len(chosen)
    m,i,direction,w=np.indices((nm,n,2,2)).reshape(4,-1)
    p=prefix[m,i]
    option=chosen[m,i,direction,w]
    buffer=first["body"][i,p,w]
    x=first["end"][i,p,w]
    packet=first["sensor"][i,p,w,-1]
    last=buffer[:,-1,0]
    z=h["z"][i,w]
    goal=v["options"][i,direction]
    delta=data.candidate(v["options"],NAME)[i,direction,option]
    rows=[]
    for j in range(20):
        issued,_=laws37.reference_action(laws37.CONTINUE,packet,goal[:,j],0.,last,delta[:,j])
        x,t,g,_=u.simulate(d.KINDS[k],z,issued[:,None],x,last,168+j,sub,True)
        packet=u.basic.ref.receive(t[:,0],h["noise"][i,8+j])
        rows.append(np.column_stack([issued,t[:,0,:6],g[:,0]]))
        last=issued
    future=np.stack(rows,1)
    tape=np.concatenate([buffer,future],1)
    track=np.column_stack((np.zeros((len(i),8)),goal))
    cost=independent.recompute(tape,h["past"][i],track)
    shape=nm,n,2,2
    return cost.reshape(*shape,13),future[...,0].reshape(*shape,20).astype("f")


def all_values(price):
    gap=price[:4]-price[4]
    gain=-gap[...,0]
    bad=(gap[...,1:]>1.e-7).any(-1)
    harm=gain< -1.e-7
    q=np.where(bad,0.,gain)
    return np.stack([a.mean((2,3))for a in(q-.5*bad-.5*harm,q,gain)]+
                  [a.any(3).mean(2)for a in (bad,harm)],-1)


def attr(k,c,first,prior,after,old,choice):
    rows=[]
    prefix,selected=choice
    price=old["price"]
    ref=price[:,0,:,:,0]
    n=len(ref)
    a=np.arange(n)
    i=a[:,None,None]
    g=np.arange(2)[None,:,None]
    w=np.arange(2)[None,None,:]
    details={}
    for j in range(2):
        p=prefix[j]
        suffix=selected[j]
        at=i,p[:,None,None],g,w
        hit=(price[at][...,1:]-ref[:,:,:,None,1:]>1.e-7).any(-1)
        empty=hit.all(-1)
        actual=hit[i,g,w,suffix]
        tape=first["body"][a,p]
        # Exact lower bounds for the eight within-window peak and rms metrics. The earlier 160 ticks
        # are held fixed, hence the whole-window test cannot give less margin than these.
        analog=[tape[...,x]for x in (6,5)]
        padded=[]
        for z in analog:
            padded.extend([abs(z).max(-1),np.sqrt((z*z).sum(-1)/28.)])
        for r in (7,9):
            padded.extend([tape[...,r].max(-1),np.sqrt(tape[...,r+1].sum(-1)/28.)])
        lower=np.stack(padded,-1)
        fails=(lower[:,None]-ref[..., [1,2,3,4,9,10,11,12]]>1.e-7).any(-1)
        assert not(fails&~empty).any()and not(empty&~actual).any()
        single=actual&~empty
        possible=(~hit).all(2).any(-1)
        components=dict(events=actual,prefix=fails,all_suffix=empty&~fails,can_change=single)
        counts={r:int(v.sum())for r,v in components.items()}
        assert counts["events"]==sum(counts[q]for q in ("prefix","all_suffix","can_change"))
        rows.append(dict(tag=k,case=c,choice=MODES[j],arms=n*4,**counts,
                         common_admissible=int(possible.sum()),parent_directions=2*n))
        true=old["motion"][(*at,suffix)].astype("d")
        details[j]=(true,p,at,suffix)
    same=[]
    for m in ("arrival","static","before"):
        forecasts=pred.get(k,NAME,m)
        for j,(true,p,at,suffix)in details.items():
            f=forecasts["final"]
            lo=f[i,p[:,None,None],g,0,suffix].astype("d")
            hi=f[i,p[:,None,None],g,1,suffix].astype("d")
            for label,weight in (("prior",.5),("posterior",after["mass"][a,p][:,None,:,None,None])):
                y=lo+weight*(hi-lo)
                rms=np.sqrt(np.mean((y-true)**2,3)).mean((0,1,2))
                same.append(dict(tag=k,case=c,choice=MODES[j],model=m,weight=label,parents=n,
                              mrad=1000.*rms[0],shaft_mNm=1000.*rms[1],current_mA=1000.*rms[2]))
    return rows,same


def files(k,c):
    f=WORK/(k+"_"+c)
    return tuple(WORK/(f.name+ext)for ext in (".npz",".csv","_prediction.csv",".json"))


def visit(k,c,pilot=False):
    train.setup()
    v=data.get(k)
    h=data.plant(k,NAME,c)
    q=pred.get(k,NAME,"arrival")
    first=sim.prefix(k,NAME,c,False)
    before=rule.before(k,NAME)["arrival"]
    after=rule.after(k,NAME,c)["arrival"]
    old=sim.charges(k,NAME,c)
    choices=picks(before,after)
    current,orders=rerun(k,v,h,first,choices,4)
    n=len(v["cmd"])
    i=np.arange(n)[:,None,None]
    goal=np.arange(2)[None,:,None]
    arm=np.arange(2)[None,None,:]
    worst=0.
    for j,(p,suffix)in enumerate(zip(*choices)):
        ids=i,p[:,None,None],goal,arm,suffix
        np.testing.assert_array_equal(orders[j],old["command"][ids])
        worst=max(worst,float(abs(old["price"][ids]-current[j]).max()))
    assert worst<1.e-9
    m=all_values(current)
    expected=load(original.files(k,NAME,c)[0])["outcomes"]
    for j,tag in enumerate(MODES):
        raw=expected[original.METHODS[NAME].index(tag),:,:5]
        np.testing.assert_allclose(m[j],raw,atol=1.e-9,rtol=0.)
    observed=sim.body(k,NAME,c,v,h,8)
    sensor=observed["sensor"]
    law=rule.calibrated(NAME,"arrival")
    models=rule.models("signal",NAME,"arrival")
    scores=rule.estimates(v,q,sensor,models,NAME)
    new=rule.response(scores,law,before)
    later=picks(before,new)
    np.testing.assert_array_equal(choices[0],later[0])
    np.testing.assert_array_equal(choices[1][2:],later[1][2:])
    delta=later[1][:2]!=choices[1][:2]
    equal=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
    choice=new["selected"].transpose(0,1,3,2)
    np.testing.assert_array_equal(choice[:,:,0][equal],choice[:,:,1][equal])
    together=(np.vstack([choices[0],later[0][:2]]),np.vstack([choices[1],later[1][:2]]))
    alt,_=rerun(k,v,h,observed,together,8)
    paired=np.stack([m,all_values(alt[:5]),all_values(alt[[5,6,2,3,4]])])
    rows,models=attr(k,c,first,before,after,old,choices)
    meta=dict(source=source(),tag=k,case=c,worst=worst,parents=n,
               changed=int((sensor!=first["sensor"]).any((3,4)).sum()),opportunities=n*7*2,
               changes=[int(z.sum())for z in delta],responses=n*4)
    if pilot:
        write(CHECK,meta)
        print(worst,meta["changes"],flush=True)
    else:
        a,b,d0,r=files(k,c)
        save(a,results=paired)
        export(b,rows)
        export(d0,models)
        write(r,dict(**meta,files=[sha(x)for x in (a,b,d0)]))


def report():
    totals=[]
    ranges=[]
    evidence=[]
    mechanics=[]
    predictions=[]
    for c in CONDITIONS:
        data=[]
        for k in TEST:
            a,b,t,r=files(k,c)
            obj=read(r)
            assert obj["source"]==source()and obj["files"]==[sha(z)for z in (a,b,t)]
            data.append(load(a)["results"])
            totals.extend(table(b))
            predictions.extend(table(t))
            evidence.append(dict(tag=k,case=c,max_error=obj["worst"],changed=obj["changed"],
                    observations=obj["opportunities"],switch_active=obj["changes"][0],
                    switch_direct=obj["changes"][1],arms=obj["responses"]))
        for j,kind in enumerate(METHODS):
            a=np.stack(data)[:,j]
            for k,delta in (("direct",a[:,0]-a[:,1]),("DID_direct",(a[:,0]-a[:,2])-(a[:,1]-a[:,3]))):
                center=delta.mean((0,1))
                half=student.isf(.025/600.,511)*np.sqrt(delta.var(1,ddof=1).sum(0)/512)/8.
                for i,r in enumerate(original.KEYS):
                    ranges.append(dict(case=c,method=kind,against=k,metric=r,parents=4096,
                        estimate=center[i],lower=center[i]-half[i],upper=center[i]+half[i]))
    for c in CONDITIONS:
        for name in MODES[:2]:
            x=[r for r in totals if r["choice"]==name and r["case"]==c]
            mechanics.append(dict(case=c,choice=name,**{k:sum(int(q[k])for q in x)for k in list(x[0])[3:]}))
    assert len(ranges)==120
    for tag,x in (("effects",ranges),("rebuild",evidence),("burden",mechanics),("prediction",predictions)):
        export(R/f"phase_recheck_{tag}.csv",x)
    write(LOCK,dict(source=source(),origin=sha(original.FINAL),old=4,new=8,subsets=len(evidence),
          max_error=max(q["max_error"]for q in evidence),total_choices=sum(q["arms"]for q in evidence)*5,
          new_choices=sum(q["arms"]for q in evidence)*7))


def graph():
    order=[]
    for k in TEST:
        for c in CONDITIONS:
            key=k+"_"+c
            order.append(key)
            yield job(key,["phase_recheck39.py","one",k,c],files(k,c),pool="gpu",
                   inputs=[FIRST,AFTER,sim.FINAL,original.FINAL,CHECK,sim.files(k,NAME,c,"truth")[1]],sources=STATIC)
    yield job("report",["phase_recheck39.py","report"],[LOCK,*[R/f"phase_recheck_{key}.csv"
                    for key in ("effects","rebuild","burden","prediction")]],deps=order,inputs=[original.FINAL],sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="pilot":
        visit(TEST[0],"early",True)
    elif op=="one":
        visit(*sys.argv[2:])
    elif op=="queue":
        assert read(CHECK)["source"]==source()
        run("phaserecheck",graph(),dict(cpu=1,gpu=5),reserve=24000,check="--check"in sys.argv)
    else:
        assert op=="report"
        report()
