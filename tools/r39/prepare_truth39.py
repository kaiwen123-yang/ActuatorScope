"""Realize precommitted preparation and motor outcomes under two true payloads and both future cues."""
from base39 import *
from jobs39 import job,run
import prepare_data39 as d
import prepare_predict39 as pred
import closed38 as sim
import control_audit38 as independent
import laws37
from alias_labels39 import menu
from prepare_data39 import ROOT,R,TEST,TRAIN,CAL,PILOT,CONDITIONS,KINDS,ACTIONS,u,BEFORE,AFTER

PROOF=R/"prepare_truth_pilot.json"
TRAINED=ROOT/"cost/train.json"
RECEIVED=ROOT/"prefix/received.json"
FINAL=ROOT/"cost/test.json"
ACTIVE=tuple((k,m)for k in TEST for m in CONDITIONS)
LEARNING=tuple((k,"early")for k in (*TRAIN,*CAL))
STATIC=[Path(q.__file__)for q in (d,pred,sim,laws37,independent,u)]


def source():
    return {**pred.source(),**signed(__file__,*STATIC)}


def paths(k,m,step):
    z=ROOT/step/(k+"_"+m)
    return z.with_suffix(".npz"),z.with_suffix(".json")


def lock(k,step):
    if k==PILOT:
        return sha(pred.CHECK)
    if k in TEST:
        return sha(BEFORE if step=="prefix"else AFTER)
    return sha(pred.LOCK)


def head(k,m,sample,hidden,sub=4):
    n=len(sample["cmd"])
    params=hidden["z"][CONDITIONS.index(m)]
    tile=lambda v:np.repeat(v,14,0)
    z=np.repeat(params[:,None],7,1).reshape(n*14,31)
    offsets=np.broadcast_to(ACTIONS[None,:,None],(n,7,2,8)).reshape(n*14,8)
    initial,last=tile(hidden["x"]),tile(sample["cmd"][:,-1])
    x,y,g,_=u.simulate(KINDS[k],z,offsets,initial,last,160,sub,True)
    after=u.basic.ref.receive(y,tile(hidden["noise"][:,:8])).reshape(n,7,2,8,3)
    traces=np.concatenate((offsets[...,None],y[...,:6],g),axis=-1).reshape(n,7,2,8,13)
    np.testing.assert_array_equal(traces[:,:,:,0],np.broadcast_to(traces[:,:1,:,0],traces[:,:,:,0].shape))
    assert (traces[...,-1,0]==0.).all()
    if m in ("late","none"):
        for active in (after,traces,x.reshape(n,7,2,10)):
            np.testing.assert_array_equal(active[:,:,0],active[:,:,1])
    return dict(sensor=after,body=traces,end=x.reshape(n,7,2,10))


def issue(k,m):
    ref=lock(k,"prefix")
    if k in TEST:
        assert read(BEFORE)["prediction"]==sha(pred.LOCK) and k in read(BEFORE)["groups"]
    v,h=d.get(k),d.get(k,True)
    result=head(k,m,v,h)
    a,r=paths(k,m,"prefix")
    save(a,**result)
    write(r,dict(tag=k,condition=m,source=source(),inputs=sha(d.files(k)[2]),
           prior=ref,actual=sha(a),same=int((result["sensor"][:,:,0]==result["sensor"][:,:,1]).all((2,3)).sum())))
    print(k,m,len(result["sensor"]),flush=True)


def prefix(k,m,only=True):
    a,r=paths(k,m,"prefix")
    info=read(r)
    assert info["prior"]==lock(k,"prefix")and info["source"]==source()and info["actual"]==sha(a)
    return load(a,"sensor")["sensor"]if only else load(a)


def rollout(k,m,v,h,head0,sub=4):
    # All schedules are evaluated by the same low-level command law. No future feedback crosses paths.
    n=len(v["cmd"])
    plan=menu()
    indices=np.indices((n,7,2,2,17)).reshape(5,-1)
    parent,p,task,arm,j=indices
    z=h["z"][CONDITIONS.index(m),parent,arm]
    state=head0["end"][parent,p,arm]
    packet=head0["sensor"][parent,p,arm,-1]
    latest=np.zeros(len(j))
    target=v["options"][parent,task].astype("d")
    slots=plan[j]
    noise=h["noise"][parent,8:]
    history=head0["body"][parent,p,arm]
    frames=[]
    controller=laws37.CONTINUE
    assert controller.integral==controller.current==0.
    for i in range(20):
        cmd,_=laws37.reference_action(controller,packet,target[:,i],0.,latest,slots[:,i])
        assert abs(cmd).max()<=.1500001 and abs(cmd-latest).max()<=.0470001
        state,tape,g,_=u.simulate(KINDS[k],z,cmd[:,None],state,latest,168+i,sub,True)
        packet=u.basic.ref.receive(tape[:,0],noise[:,i])
        latest=cmd
        frames.append(np.column_stack([cmd,tape[:,0,:6],g[:,0]]))
    trial=np.stack(frames,1)
    full=np.concatenate([history,trial],1)
    expanded=full.reshape(n,7,2,2,17,28,13)
    np.testing.assert_array_equal(expanded[:,:,:,:,0],expanded[:,:,:,:,1])
    np.testing.assert_array_equal(expanded[...,:9,:],np.broadcast_to(expanded[:,:,:,:,:1,:9,:],expanded[...,:9,:].shape))
    if m=="none":
        np.testing.assert_array_equal(expanded[:,:,:,0],expanded[:,:,:,1])
    ref=np.column_stack([np.zeros((len(task),8)),target])
    original=h["past"][parent]
    c=sim.costs(full[:,None],ref,original)[:,0]
    other=independent.recompute(full,original,ref)
    gap=float(abs(c-other).max())
    assert gap<1.e-9
    np.testing.assert_array_equal(c[:,11],full[:,:,9].max(1))
    np.testing.assert_array_equal(c[:,9],full[:,:,7].max(1))
    applied=full[...,0].reshape(n,7,2,2,17,28)
    different=(abs(applied-applied[:,:1,:,:,:1])>1.e-7).any(-1)
    return dict(price=c.reshape(n,7,2,2,17,13),motion=trial[...,4:7].reshape(n,7,2,2,17,20,3).astype("f"),
          changed=different,command=applied[...,8:].astype("f")),gap


def suffix(k,m):
    ref=lock(k,"cost")
    if k in TEST:
        assert read(AFTER)["first"]==sha(BEFORE)and k+"_"+m in read(AFTER)["groups"]
    v,h= d.get(k),d.get(k,True)
    full=prefix(k,m,False)
    worst=0.
    bits=[]
    for first in range(0,len(v["cmd"]),24):
        ix=slice(first,first+24)
        cut=lambda a:{k:z[ix]for k,z in a.items()}
        b=cut({name:z for name,z in h.items()if name!="z"})
        b["z"]=h["z"][:,ix]
        pack,err=rollout(k,m,cut(v),b,cut(full))
        bits.append(pack)
        worst=max(err,worst)
    f,r=paths(k,m,"cost")
    save(f,**{name:np.concatenate([a[name]for a in bits])for name in bits[0]})
    write(r,dict(source=source(),tag=k,case=m,prior=ref,actual=sha(f),prefix=sha(paths(k,m,"prefix")[1]),
          count=len(v["cmd"])*7*2*2*17,error=worst))
    print(k,m,worst,flush=True)


def charges(k,m,small=False):
    f,r=paths(k,m,"cost")
    info=read(r)
    assert info["source"]==source()and info["prior"]==lock(k,"cost")and info["actual"]==sha(f)
    return load(f,"price")["price"]if small else load(f)


def seal(scope):
    ready={}
    counts=0
    turns=LEARNING if scope=="training"else ACTIVE
    for k,m in turns:
        for step in ("prefix","cost"):
            if step=="cost"and (scope=="prefix" or k in CAL):
                continue
            a,r=paths(k,m,step)
            v=read(r)
            assert v["source"]==source()and v["prior"]==lock(k,step) and v["actual"]==sha(a)
            ready[step+"_"+r.name]=sha(r)
            counts+=v.get("count",0)
    f={"training":TRAINED,"prefix":RECEIVED,"final":FINAL}[scope]
    write(f,dict(items=ready,stamps=scope,count=counts,source=source()))
    print(scope,len(ready),counts,flush=True)


def test():
    details=[]
    for m in CONDITIONS:
        v,h=d.get(PILOT),d.get(PILOT,True)
        n=8
        part=lambda a:{k:z[:n]for k,z in a.items()}
        v=part(v)
        h0=part(h)
        h0["z"]=h["z"][:,:n]
        a=head(PILOT,m,v,h0)
        q,e=rollout(PILOT,m,v,h0,a)
        b=head(PILOT,m,v,h0,8)
        r,f=rollout(PILOT,m,v,h0,b,8)
        record=dict(case=m,n=n,candidates=n*7*2*2*17,repeat=max(e,f),
             max_peak_difference=float(abs(q["price"][...,11]-r["price"][...,11]).max()),
             relative_commands=float((q["command"]!=r["command"]).mean()))
        details.append(record)
        print(record,flush=True)
    issue(PILOT,"early")
    suffix(PILOT,"early")
    write(PROOF,dict(records=details,source=source(),actual=sha(paths(PILOT,"early","cost")[1])))


def graph(scope):
    before=dict(training=pred.LOCK,prefix=BEFORE,final=AFTER)[scope]
    names=[]
    if scope=="training":
        for k,m in LEARNING:
            yield job(k,["prepare_truth39.py","issue",k,m],paths(k,m,"prefix"),
                      sources=STATIC,inputs=[before,PROOF,d.LOCK])
            names.append(k)
        for k in TRAIN:
            p="score_"+k
            yield job(p,["prepare_truth39.py","suffix",k,"early"],paths(k,"early","cost"),
                      deps=[k],sources=STATIC,inputs=[before])
            names.append(p)
    else:
        step="prefix" if scope=="prefix"else "cost"
        for k,m in ACTIVE:
            name=k+"_"+m
            action="issue"if step=="prefix"else "suffix"
            inputs=[before,PROOF]if step=="prefix"else [before,RECEIVED,paths(k,m,"prefix")[1]]
            yield job(name,["prepare_truth39.py",action,k,m],paths(k,m,step),sources=STATIC,inputs=inputs)
            names.append(name)
    yield job("seal",["prepare_truth39.py","seal",scope],[dict(training=TRAINED,prefix=RECEIVED,final=FINAL)[scope]],
              deps=names,inputs=[before],sources=STATIC)


if __name__=="__main__":
    act=sys.argv[1]
    if act=="test":
        test()
    elif act=="queue":
        stage=sys.argv[2]
        run("prepare"+stage,graph(stage),dict(cpu=6,gpu=1),check="--check"in sys.argv)
    elif act=="seal":
        seal(sys.argv[2])
    else:
        {"issue":issue,"suffix":suffix}[act](sys.argv[2],sys.argv[3])
