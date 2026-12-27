"""First and second decision locks using the signed AB14 sensor likelihoods and matched action budgets."""
from base39 import *
from jobs39 import job,run
import menu_learn39 as learn
import phase_policy39 as old
from menu_learn39 import data,sim,pred,TRAIN,TEST,ROOT,R,PILOT,d,plant,pool,setup,leader
from menu_data39 import FIRST,REPLY,CONDITIONS,LIBRARIES
from menu_execute39 import actions_file

# policy -> evaluator, preparation rule, read or withhold the eight-packet mechanism update
WAYS={
 "active":("balanced",0,1),"direct":("balanced",1,1),"natural":("balanced",2,1),
 "information":("balanced",3,1),"opposite":("balanced",4,1),"masked":("balanced",0,0),
 "direct_masked":("balanced",1,0),"static":("static",0,1),"nodiff":("nodiff",0,1),
 "blind":("blind",0,1),"original":("original",0,1),"original_direct":("original",1,1),
 "robust":("robust",0,1),"unweighted":("unweighted",0,1),"old_active":("old",0,1),"old_direct":("old",1,1)}
METHODS=tuple(WAYS)
CHECKS=(*(k for k in METHODS if k not in ("active","direct_masked")),"DID_direct")
EVALUATORS=(*learn.METHODS,"old")
assert len(CHECKS)==15
STATIC=[Path(q.__file__)for q in (learn,old,leader,data,sim,pred,pool)]
CHECK=R/"motion_choice_pilot.json"


def source():
    return {**learn.source(),**old.source(),**signed(__file__,*STATIC)}


def law():
    return old.calibrated("lead","arrival")


def family(m):
    return "original"if m=="old"else learn.library(m)


def prior(k):
    setup()
    v=data.get(k)
    tables={}
    channel=law()
    for mode in pred.MODES:
        q=pred.get(k,mode)
        for m in EVALUATORS:
            if ("original"if m=="old"else learn.parent(m))!=mode:
                continue
            legacy=m=="old"
            nets=(old.models("value","lead","arrival") if legacy else
                   [learn.readout(m,s)for s in SEEDS])
            estimates=[]
            for start in range(0,len(v["cmd"]),64):
                cut=lambda a:{j:z[start:start+64]for j,z in a.items()}
                x=leader.value(cut(v),cut(q),"arrival","lead")if legacy else learn.design(cut(v),cut(q),m)
                estimates.append(old.apply(nets,x,"value"))
            values=np.concatenate(estimates)
            tables[m]=old.plan(values,"lead",channel)
    assert set(tables)==set(EVALUATORS)
    return tables


def paths(k):
    a=ROOT/"choices"/(k+"_before.npz")
    return a,a.with_suffix(".json")


def prefixes(table):
    return np.stack([table[m]["choice"][:,j]for m,j,_ in WAYS.values()],1)


def plan(k):
    assert k in TEST
    tables=prior(k)
    a,r=paths(k)
    save(a,**{m+"__"+key:v for m,row in tables.items()for key,v in row.items()})
    write(r,dict(source=source(),group=k,choices=sha(a),estimate=sha(learn.LOCK),channel=sha(old.PRIOR),
          preview=sha(pred.LOCK)))


def before(k,check=True):
    a,r=paths(k)
    if check:
        assert read(FIRST)["groups"][k]==sha(r)
    assert read(r)==dict(source=source(),group=k,choices=sha(a),estimate=sha(learn.LOCK),channel=sha(old.PRIOR),
            preview=sha(pred.LOCK))
    z=load(a)
    return {m:{name[len(m)+2:]:v for name,v in z.items()if name.startswith(m+"__")}for m in EVALUATORS}


def first():
    groups={}
    rows=[]
    for k in TEST:
        z=before(k,False)
        p=prefixes(z)
        for m,a in z.items():
            y=a["choice"]
            assert (a["benefit"]>.01).sum()==(y[:,0]!=y[:,1]).sum()
            rows.append(dict(group=k,model=m,parents=len(p),different=int((y[:,0]!=y[:,1]).sum()),
                    active=int((y[:,0]!=0).sum()),direct=int((y[:,1]!=0).sum()),benefit=a["benefit"].mean()))
        groups[k]=sha(paths(k)[1])
    export(R/"motion_first_counts.csv",rows)
    write(FIRST,dict(source=source(),groups=groups,prediction=sha(pred.LOCK),training=sha(learn.LOCK),
                      table=sha(R/"motion_first_counts.csv")))
    print(len(groups),flush=True)


def choose(v,q,table,sensor,nets):
    observed=old.estimates(v,q,sensor,nets,"lead")
    channel=law()
    equal=(sensor[:,:,0]==sensor[:,:,1]).all((-1,-2))
    np.testing.assert_array_equal(observed[:,:,0][equal],observed[:,:,1][equal])
    decisions={m:old.response(observed,channel,row)for m,row in table.items()}
    posterior=decisions["balanced"]["mass"]
    n=len(sensor)
    i=np.arange(n)
    chosen=[]
    common=[]
    p=prefixes(table)
    for col,(m,index,readable)in enumerate(WAYS.values()):
        pre=p[:,col]
        assert np.array_equal(pre,table[m]["choice"][:,index])
        if readable:
            action=decisions[m]["selected"][i,pre]
        else:
            action=np.broadcast_to(table[m]["masked"][i,pre,:,None],(n,2,2))
        same=equal[i,pre]
        np.testing.assert_array_equal(action[same,:,0],action[same,:,1])
        chosen.append(action)
        common.append(np.asarray(sim.indices(family(m)))[action])
    return dict(prefix=p,slot=np.stack(chosen,1),union=np.stack(common,1),
          belief=posterior,score=observed)


def answer(k):
    setup()
    v=data.get(k)
    x=pred.get(k,"balanced")
    table=before(k)
    nets=old.models("signal","lead","arrival")
    for c in CONDITIONS:
        y=choose(v,x,table,sim.prefix(k,c),nets)
        save(actions_file(k,c),**y)
    assert sha(actions_file(k,"late"))==sha(actions_file(k,"none"))


def second():
    groups={}
    for k in TEST:
        p=prefixes(before(k))
        for c in CONDITIONS:
            a=actions_file(k,c)
            x=load(a)
            np.testing.assert_array_equal(x["prefix"],p)
            assert x["slot"].shape==(512,len(METHODS),2,2)
            assert x["slot"].min()>=0 and x["slot"].max()<17
            groups[k+"_"+c]=sha(a)
    write(REPLY,dict(source=source(),first=sha(FIRST),groups=groups,observed=sha(sim.READY),methods=list(METHODS)))
    print(len(groups),flush=True)


def pilot():
    setup()
    k=PILOT
    v,h,real=sim.initial(k,"early")
    table=prior(k)
    q=pred.get(k,"balanced")
    nets=old.models("signal","lead","arrival")
    x=choose(v,q,table,real["sensor"],nets)
    alt=real["sensor"].copy()
    alt[:,:,1]+=2.
    y=choose(v,q,table,alt,nets)
    for name in ("union","slot","belief","score"):
        np.testing.assert_array_equal(x[name][...,0],y[name][...,0])
    np.testing.assert_array_equal(x["prefix"],y["prefix"])
    np.testing.assert_array_equal(x["prefix"][:,0],x["prefix"][:,5])
    np.testing.assert_array_equal(x["prefix"][:,1],x["prefix"][:,6])
    q0=pred.get(k,"original")
    np.testing.assert_array_equal(q["head"],q0["head"])
    p=leader.value(v,q0,"arrival","lead")
    out=old.plan(old.apply(old.models("value","lead","arrival"),p,"value"),"lead",law())
    for key,value in out.items():
        np.testing.assert_array_equal(table["old"][key],value)
    write(CHECK,dict(source=source(),n=64,methods=list(METHODS),legacy=True,isolated=True,values=sha(learn.LOCK)))
    print(x["union"].shape,flush=True)


def graph(stage):
    if stage=="first":
        for k in TEST:
            yield job(k,["menu_decide39.py","plan",k],paths(k),pool="gpu",
                 sources=STATIC,inputs=[learn.LOCK,pred.LOCK,old.PRIOR,CHECK,d.files(k)[2]])
        yield job("seal",["menu_decide39.py","first"],[FIRST,R/"motion_first_counts.csv"],deps=TEST,sources=STATIC)
    else:
        assert stage=="second"
        for k in TEST:
            yield job(k,["menu_decide39.py","answer",k],[actions_file(k,c)for c in CONDITIONS],pool="gpu",
                 sources=STATIC,inputs=[FIRST,sim.READY,pred.LOCK,old.PRIOR,paths(k)[1]])
        yield job("seal",["menu_decide39.py","second"],[REPLY],deps=TEST,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        stage=sys.argv[2]
        assert read(CHECK)["source"]==source()
        run("motion"+stage,graph(stage),dict(cpu=1,gpu=4),reserve=22000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"plan":plan,"first":first,"answer":answer,"second":second}[cmd](*sys.argv[2:])
