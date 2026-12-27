"""Independent measurement and outcome locks. Old T is training material only."""
from base39 import *
import recourse_data39 as data
import dual_truth39 as old
import branch_truth39 as branch
from recourse_data39 import Y,K,u,SPEC,TIER,PILOT,TRAIN,TEST,FIRST,LATER
from alias_labels39 import sim,audit,menu


def source():
    return {**data.source(),**signed(__file__,branch.__file__,old.__file__,sim.__file__,audit.__file__)}


def files(tag):
    if tag in TRAIN:
        return old.prefix(tag)
    return [Y/"prefix"/(tag+s)for s in (".packet.npz",".latent.npz",".json")]


def paths(tag):
    if tag in TRAIN:
        return old.suffix(tag)
    return [Y/"outcome"/(tag+s)for s in (".npz",".json")]


def rollout(tag,a,b,sub=4):
    n=len(a["cmd"])
    tile=lambda x:np.repeat(x,7,0)
    plan=a["plan"].reshape(n*7,8)
    state,y,cost,_=data.plant.simulate(K[tag],tile(b["z"]),plan,tile(b["state"]),tile(a["cmd"][:,-1]),160,sub)
    sensors=u.basic.ref.receive(y,tile(b["noise"][:,:8])).reshape(n,7,8,3)
    x=np.concatenate((plan[...,None],y[...,:6],cost),-1).reshape(n,7,8,13)
    blank=b["extra"]==0.
    for item in (sensors,x):
        np.testing.assert_array_equal(item[::2][blank],item[1::2][blank])
        np.testing.assert_array_equal(item[:,:,0],np.broadcast_to(item[:,:1,0],item[:,:,0].shape))
    return sensors,state.reshape(n,7,10),x


def prefix(tag):
    assert tag not in TRAIN
    gate=None if tag==PILOT else sha(FIRST)
    v,h=data.get(tag),data.get(tag,True)
    y,x,head=rollout(tag,v,h)
    if TIER[tag]=="original":
        copy=old.front(tag,v,dict(h,z=h["z"][:,:31]))
        for a,b in zip((y,x,head),copy,strict=True):
            np.testing.assert_array_equal(a,b)
    f,b,r=files(tag)
    save(f,sensor=y)
    save(b,state=x,trace=head)
    write(r,dict(tag=tag,source=source(),commitment=gate,packets=sha(f),physical=sha(b),inputs=sha(data.files(tag)[-1])))
    print(tag,len(y),flush=True)


def observed(tag):
    if tag in TRAIN:
        return old.observed(tag)
    f,b,r=files(tag)
    q=read(r)
    assert q["packets"]==sha(f)and q["source"]==source()and q["inputs"]==sha(data.files(tag)[-1])
    if tag in TEST:
        assert q["commitment"]==sha(FIRST)
    return load(f,"sensor")["sensor"]


def update(tag):
    data.anchor.setup()
    rx=observed(tag)
    now=data.extract(tag,data.get(tag),data.fit(tag),rx)
    f,r=data.representations(tag,"post")
    save(f,**now)
    write(r,dict(tag=tag,source=source(),tape=sha(files(tag)[0]),parameters=sha(data.calibration(tag)[0]),
           predecessor=sha(data.representations(tag,"input")[0]),output=sha(f)))
    print(tag,len(rx),flush=True)


def proposal(tag):
    f,r=data.representations(tag,"post")
    assert read(r)==dict(tag=tag,source=source(),tape=sha(files(tag)[0]),parameters=sha(data.calibration(tag)[0]),
           predecessor=sha(data.representations(tag,"input")[0]),output=sha(f))
    return load(f)


def compute(tag,v,h,rx,state,pre,sub=4):
    plans=menu()
    n=len(rx)
    moves=[]
    metrics=[]
    gap=0.
    for j in range(7):
        task=branch.actual(K[tag],h["z"],168,state[:,j],v["plan"][:,j,-1],rx[:,j,-1],
              v["ref"][:,8:],h["noise"][:,8:],plans,sub)
        np.testing.assert_array_equal(task[::2][h["extra"]==0],task[1::2][h["extra"]==0])
        raw=np.concatenate([np.broadcast_to(pre[:,j,None],(n,17,8,13)),task],2)
        cost=sim.costs(raw,v["ref"],h["past"])
        for k in range(17):
            second=audit.recompute(raw[:,k],h["past"],v["ref"])
            gap=max(gap,float(abs(cost[:,k]-second).max()))
        moves.append(task[...,0].copy())
        metrics.append(cost)
    assert gap<1.e-9
    return np.stack(moves,1),np.stack(metrics,1),gap


def score(tag):
    assert tag==PILOT or tag in TEST
    lock=sha(LATER) if tag!=PILOT else None
    v,h=data.get(tag),data.get(tag,True)
    rx=observed(tag)
    a,b,s=files(tag)
    assert read(s)["physical"]==sha(b)
    info=load(b)
    sent,cost,err=compute(tag,v,h,rx,info["state"],info["trace"])
    f,r=paths(tag)
    save(f,cost=cost,sent=sent,end=info["trace"][:,:,-1,4:7],
            torque=abs(h["z"][:,23])*h["z"][:,31],amplitude=h["extra"])
    note={}
    if tag==PILOT:
        fine=rollout(tag,v,h,8)
        new,c,e=compute(tag,v,h,*fine,8)
        note=dict(precision=float(abs(c-cost).max()),repeat_precision=e,
                    messages_different=int((fine[0]!=rx).any((2,3)).sum()))
    write(r,dict(tag=tag,source=source(),prefix=sha(s),reply=lock,output=sha(f),gap=err,
           actions=len(v["cmd"])*119,**note))
    print(tag,len(v["cmd"])*119,err,note,flush=True)


def truth(tag):
    if tag in TRAIN:
        return old.read_truth(tag)
    f,r=paths(tag)
    report=read(r)
    assert report["output"]==sha(f) and report["source"]==source()and sha(files(tag)[-1])==report["prefix"]
    if tag!=PILOT:
        assert report["reply"]==sha(LATER)
    return load(f)


if __name__=="__main__":
    tag=sys.argv[2]
    {"prefix":prefix,"score":score,"update":update}[sys.argv[1]](tag)
