"""Privileged simulator. Test observations and subsequent outcomes are behind different locks."""
from base39 import *
import dual_data39 as data
import alias_labels39 as base
from dual_data39 import D,TEST,CAL,PILOT,K,u
from alias_labels39 import sim,audit

FIRST=D/"decision/locked.json"
SECOND=D/"reply/locked.json"


def source():
    return {**data.source(),**signed(__file__,base.__file__,sim.__file__,audit.__file__)}


def prefix(tag):
    return [D/"prefix"/(tag+x)for x in (".received.npz",".hidden.npz",".json")]


def suffix(tag):
    return [D/"truth"/(tag+x)for x in (".npz",".json")]


def front(tag,v,h,sub=4):
    n=len(v["cmd"])
    repeat=lambda x:np.repeat(x,7,0)
    action=v["plan"].reshape(n*7,8)
    x,y,g,_=data.lab.simulate(K[tag],repeat(h["z"]),action,repeat(h["state"]),
            repeat(v["cmd"][:,-1]),160,sub)
    packet=u.basic.ref.receive(y,repeat(h["noise"][:,:8])).reshape(n,7,8,3)
    traces=np.concatenate((action[...,None],y[...,:6],g),-1).reshape(n,7,8,13)
    np.testing.assert_array_equal(packet[:,:,:1],np.broadcast_to(packet[:,:1,:1],packet[:,:,:1].shape))
    null=h["extra"]==0.
    for z in (packet,traces):
        np.testing.assert_array_equal(z[::2][null],z[1::2][null])
    assert (abs(np.diff(traces[:,:,:,0],axis=-1))<=.0470001).all()
    return packet,x.reshape(n,7,10),traces


def stamp(tag):
    return dict(tag=tag,source=source(),data=sha(data.paths(tag)[-1]),
            first=sha(FIRST)if tag in TEST else None)


def issue(tag):
    before=stamp(tag)
    seen,secret,r=prefix(tag)
    rx,x,trace=front(tag,data.get(tag),data.get(tag,True))
    save(seen,sensor=rx)
    save(secret,state=x,trace=trace)
    assert before==stamp(tag)
    write(r,dict(**before,received=sha(seen),physical=sha(secret)))
    print(tag,len(rx),flush=True)


def observed(tag):
    seen,_,r=prefix(tag)
    record=read(r)
    assert all(record[x]==v for x,v in stamp(tag).items())
    assert record["received"]==sha(seen)
    return load(seen,"sensor")["sensor"]


def score(tag,v,h,rx,x,trace,sub=4):
    n=len(x)
    values=[]
    orders=[]
    gap=0.
    for i in range(7):
        result=base.run(K[tag],h["z"],168,x[:,i],v["plan"][:,i,-1],
              rx[:,i,-1],v["ref"][:,8:],h["noise"][:,8:],base.menu(),sub)
        assert result.shape==(n,17,20,13)
        np.testing.assert_array_equal(result[:,0],result[:,1])
        np.testing.assert_array_equal(result[::2][h["extra"]==0.],result[1::2][h["extra"]==0.])
        start=np.broadcast_to(trace[:,i,None],(n,17,8,13))
        whole=np.concatenate((start,result),2)
        cost=sim.costs(whole,v["ref"],h["past"])
        for k in range(17):
            other=audit.recompute(whole[:,k],h["past"],v["ref"])
            gap=max(gap,float(abs(other-cost[:,k]).max()))
        # Check that the chosen suffix obeys its own actual feedback.
        if tag==PILOT:
            for k in (0,2,9,16):
                q,y,g,_=data.lab.simulate(K[tag],h["z"],result[:,k,:,0],x[:,i],
                          v["plan"][:,i,-1],168,sub)
                np.testing.assert_array_equal(y[...,:6],result[:,k,:,1:7])
                np.testing.assert_array_equal(g,result[:,k,:,7:])
        values.append(cost)
        orders.append(result[...,0].copy())
    assert gap<1.e-9
    v0=np.stack(values,1)
    orders=np.stack(orders,1)
    delta=v0-v0[:,:1,:1]
    delta[...,0]*=-1.
    assert (delta[:,0,:2]==0.).all()
    return dict(cost=v0,sent=orders),gap


def reality(tag):
    assert tag in TEST or tag==PILOT
    gate=sha(SECOND) if tag in TEST else None
    v,h=data.get(tag),data.get(tag,True)
    rx=observed(tag)
    _,hidden,r=prefix(tag)
    assert sha(hidden)==read(r)["physical"]
    start=load(hidden)
    out,gap=score(tag,v,h,rx,start["state"],start["trace"])
    f,m=suffix(tag)
    save(f,**out)
    assert gate==(sha(SECOND)if tag in TEST else None)
    write(m,dict(start=sha(r),second=gate,output=sha(f),source=source(),cost_error=gap,
          trials=int(np.prod(out["cost"].shape[:3]))))
    print(tag,gap,len(rx)*7*17,flush=True)
    if tag==PILOT:
        alt=front(tag,v,h,8)
        finer,diff=score(tag,v,h,*alt,sub=8)
        x,y=out["cost"],finer["cost"]
        def outcome(a):
            e=sim.effects(a.reshape(len(a),119,13))
            return np.where((e[...,1:]<=sim.EPS).all(-1),e[...,0],0.)
        a,b=outcome(x),outcome(y)
        write(D/"report/dual_steps.json",dict(trials=int(a.size),cost_error=max(gap,diff),
              changed_best=int(np.sum(a.argmax(1)!=b.argmax(1))),rows=len(a),
              max_best_mrad=float(abs(a.max(1)-b.max(1)).max()),
              max_track_mrad=float(abs(x[...,0]-y[...,0]).max()),
              max_burdens=abs(x[...,1:]-y[...,1:]).max((0,1,2)).tolist(),
              max_qualified_mrad=float(abs(a-b).max()),source=source()))


def read_truth(tag):
    f,m=suffix(tag)
    item=read(m)
    assert item["start"]==sha(prefix(tag)[-1]) and item["source"]==source()
    assert item["second"]==(sha(SECOND)if tag in TEST else None)
    assert item["output"]==sha(f)
    return load(f)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        issue(PILOT)
        reality(PILOT)
    elif sys.argv[1]=="prefix":
        issue(sys.argv[2])
    else:
        assert sys.argv[1]=="score"
        reality(sys.argv[2])
