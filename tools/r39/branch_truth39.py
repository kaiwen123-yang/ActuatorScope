"""Score only after joint freezing of all 45 method-seed forecasts."""
from base39 import *
import branch_predict39 as prediction
import branch_data39 as d
from branch_data39 import K,ROOT,PILOT,TEST,CUTS,PHASE,u
from alias_labels39 import sim,audit,menu,laws37 as law
import alias_labels39 as legacy


def source():
    return {**d.source(),**signed(__file__,legacy.__file__,law.__file__,sim.__file__,audit.__file__)}


def files(tag):
    return [ROOT/"label"/(tag+s)for s in (".npz",".json")]


def actual(kind,z,start,x,prev,obs,ref,noise,plans,sub=4):
    n=len(z)
    r,k=plans.shape
    assert (r,k)==(17,20)
    rep=lambda a:np.repeat(a,r,axis=0)
    parameters,now,prior,current=map(rep,(z,x,prev,obs))
    rows=[]
    for j in range(20):
        command,_=law.reference_action(law.CONTINUE,current,rep(ref[:,j]),0.,prior,np.tile(plans[:,j],n))
        assert abs(command).max()<=.1500001 and abs(command-prior).max()<=.0470001
        now,raw,g,_=d.simulate(kind,parameters,command[:,None],now,prior,start+j,sub)
        current=u.basic.ref.receive(raw[:,0],rep(noise[:,j]))
        prior=command
        rows.append(np.column_stack((command,raw[:,0,:6],g[:,0])).reshape(n,r,13))
    result=np.stack(rows,2)
    np.testing.assert_array_equal(result[:,0],result[:,1])
    np.testing.assert_array_equal(result[:,:,0],np.broadcast_to(result[:,:1,0],result[:,:,0].shape))
    return result


def generate(tag):
    if tag!=PILOT:
        assert len(read(prediction.LOCK)["records"])==45
    gate=sha(prediction.LOCK)if tag!=PILOT else None
    v,h=d.get(tag),d.get(tag,True)
    plans=menu()
    ref=v["ref"].astype("d")
    blank=h["extra"]==0.
    rows=[]
    logs=[]
    for j,(arm,tick)in enumerate(CUTS):
        start=h["state"][:,arm,int(tick==168)]
        latest=v["packet"][:,arm,tick-1]
        last=v["cmd"][:,arm,tick-1]
        before=h["past"][:,arm,:tick]
        args=K[tag],h["params"],tick,start,last,latest,ref,h["noise"],plans
        y=actual(*args)
        np.testing.assert_array_equal(y[::2][blank],y[1::2][blank])
        if d.TIER[tag]=="original":
            compare=legacy.run(K[tag],h["params"][:,:31],tick,start,last,latest,ref,h["noise"],plans)
            np.testing.assert_array_equal(y,compare)
        price=sim.costs(y,ref,before)
        error=max(float(abs(price[:,i]-audit.recompute(y[:,i],before,ref)).max())for i in range(17))
        assert error<1.e-9
        evidence=(v["packet"][::2,arm,:tick]==v["packet"][1::2,arm,:tick]).all((1,2))
        assert evidence[blank].all()
        shift=sim.effects(price)
        success=np.where((shift[...,1:]<=sim.EPS).all(-1),shift[...,0],0.)
        upper=.5*(success[::2].max(1)+success[1::2].max(1))
        common=.5*(success[::2]+success[1::2]).max(1)
        assert (upper>=common-1.e-10).all()
        active=(abs(y[...,0]-y[:,:1,:,0])>sim.EPS).any(-1)
        rows.append(dict(physical=y[...,4:7].astype("f"),orders=active,cost=price,equal=evidence,
                  upper=upper,shared=common,angle=start[:,2]))
        info=dict(phase=PHASE[j],identical=int(evidence[~blank].sum()),gap=error)
        if tag==PILOT:
            fine=actual(*args,sub=8)
            z=sim.effects(sim.costs(fine,ref,before))
            high=np.where((z[...,1:]<=sim.EPS).all(-1),z[...,0],0.)
            info.update(maximum_change=float(abs(high-success).max()),
                changed_best=int((high.argmax(1)!=success.argmax(1)).sum()),histories=len(y))
        logs.append(info)
    f,r=files(tag)
    save(f,**{k:np.stack([v[k]for v in rows])for k in rows[0]})
    write(r,dict(source=source(),forecast=gate,receipt=sha(d.files(tag)[-1]),truth=sha(f),checks=logs,
          count=len(ref)*17*3))
    print(tag,logs,flush=True)


def fetch(tag):
    f,r=files(tag)
    info=read(r)
    assert info["source"]==source()and info["receipt"]==sha(d.files(tag)[-1])and info["truth"]==sha(f)
    if tag!=PILOT:
        assert info["forecast"]==sha(prediction.LOCK)
    return load(f)


if __name__=="__main__":
    generate(sys.argv[1])
