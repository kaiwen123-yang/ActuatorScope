"""Apply fixed feedback candidates to every independently integrated mechanical scale."""
from base39 import *
import scale_data39 as d
import scale_decide39 as models
from scale_data39 import G,TEST,PILOT,KINDS,SPEC,SCALES,u
from alias_labels39 import sim,audit,laws37 as laws


def files(tag):
    y=G/"actual"/(tag+".npz")
    return y,y.with_suffix(".json")


def source():
    return {**models.signature(),**signed(__file__,audit.__file__,sim.__file__)}


def rollout(tag,v,h,j):
    n=len(v["cmd"])
    inject=models.menu.menu()
    k=len(inject)
    rep=lambda x:np.repeat(x,k,0)
    assert k==17
    z=rep(h["z"])
    state=rep(h["state"][:,j])
    aim=rep(v["ref"]).astype("d")
    prev=rep(v["cmd"][:,-1])
    y=rep(v["packet"][:,j,-1])
    records=[]
    for t in range(20):
        sent,_=laws.reference_action(laws.CONTINUE,y,aim[:,t],0.,prev,np.tile(inject[:,t],n))
        assert abs(sent).max()<=.1500001 and abs(sent-prev).max()<=.0470001
        state,w,grid,_=d.physical(KINDS[tag],z,sent[:,None],SCALES[j],x=state,last=prev,start=160+t)
        y=u.basic.ref.receive(w[:,0],rep(h["noise"][:,t]))
        records.append(np.column_stack((sent,w[:,0,:6],grid[:,0])).reshape(n,k,13))
        prev=sent
    trajectory=np.stack(records,2)
    np.testing.assert_array_equal(trajectory[:,0],trajectory[:,1])
    np.testing.assert_array_equal(trajectory[:,:,0],np.broadcast_to(trajectory[:,:1,0],trajectory[:,:,0].shape))
    cost=sim.costs(trajectory,v["ref"].astype("d"),h["past"][:,j])
    discrepancy=max(float(abs(cost[:,l]-audit.recompute(trajectory[:,l],h["past"][:,j],v["ref"])).max())for l in range(k))
    assert discrepancy<1.e-9
    return trajectory,cost,discrepancy


def run(tag):
    assert tag==PILOT or tag in TEST
    gate=sha(models.LOCK)if tag!=PILOT else None
    v,h=d.get(tag),d.get(tag,True)
    rows=[]
    factors=np.array([1,1,1,1,1,2,1,1,1,2,4,1,1],float)
    prices=np.array([1,1,1,2,2,1,1,2,2,1,1,2,2],float)
    for j in range(3):
        y,c,q=rollout(tag,v,h,j)
        if j==0:
            anchor=y.copy()
            ref=c.copy()
        errors=abs(y-anchor*(1.+(factors==2)*(SCALES[j]-1.)+(factors==4)*(SCALES[j]**2-1.)))
        delta=abs(c-ref*(1.+(prices==2)*(SCALES[j]-1.)))
        if j==1:
            np.testing.assert_array_equal(y,anchor*factors)
            np.testing.assert_array_equal(c,ref*prices)
        if tag==PILOT:
            # Repeat the actual commands as open loop, without the feedback code feeding into their calculation.
            for l in (0,2,8,16):
                before=h["state"][:,j]
                _,raw,g,_=d.physical(KINDS[tag],h["z"],y[:,l,:,0],SCALES[j],
                          x=before,last=v["cmd"][:,-1],start=160)
                np.testing.assert_array_equal(raw[...,:6],y[:,l,:,1:7])
                np.testing.assert_array_equal(g,y[:,l,:,7:])
        issued=(abs(y[...,0]-y[:,:1,:,0])>sim.EPS).any(2)
        rows.append(dict(time=y[...,4:7],price=c,action=issued,gap=q,
                   same=(y[...,0]==anchor[...,0]).all((1,2)),
                   max_delta=float(errors.max()),price_delta=float(delta.max())))
    target,r=files(tag)
    save(target,**{k:np.stack([row[k]for row in rows],1)for k in ("time","price","action","same")})
    write(r,dict(tag=tag,rows=len(anchor),cases=len(anchor)*3*17,
           rates=[dict(same_command=int(a["same"].sum()),max_delta=a["max_delta"],
                     price_delta=a["price_delta"],repeat_error=a["gap"])for a in rows],
           output=sha(target),locked=gate,source=source(),plant=sha(d.inputs(tag)[1])))
    print(tag,read(r)["rates"],flush=True)


def get(tag):
    f,r=files(tag)
    info=read(r)
    assert info["source"]==source()and info["plant"]==sha(d.inputs(tag)[1])
    if tag!=PILOT:
        assert info["locked"]==sha(models.LOCK)
    assert info["output"]==sha(f)
    return load(f)


if __name__=="__main__":
    run(sys.argv[1])
