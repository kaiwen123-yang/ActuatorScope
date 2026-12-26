"""Numerical re-evaluation of already registered recurrent controls. No retraining or new policy."""
import numpy as np
import torch as t
from core38 import SEEDS,SRC,D,read,write,save,load,signed,sha
import program_control38 as u
import memory_control38 as m
from program_control38 import laws,p,ORDERS,subset
import program_replay38 as replay
import memory_data38 as msample
import program_data38 as usample
import direction38 as proposal

ROOT=D/"numeric"
ROOT.mkdir(exist_ok=True)
FAMILIES={"U":("neural","T_neural"),"M":("neural",)}
STAGE={"U":u,"M":m}
DATA={"U":usample,"M":msample}


def signature():
    return {**u.source(),**m.source(),**signed(__file__,replay.__file__)}


def model_for(group,name,s):
    if group=="U":
        return u.pred.fetch(name,s)
    return m.pred.load_model(name,s)


def controls(group,name,snap):
    assert name in FAMILIES[group]
    if group=="U":
        return snap.model,snap.state,snap.prev,snap.y
    return snap.net,snap.state,snap.last,snap.y


def propagate(net,state,previous,y,goal,options,prior=None,verify=False):
    # dev is the only law in this diagnostic. Its integral state is identically zero.
    n,k,h=options.shape
    assert laws.CONTINUE.integral==0. and k==(10 if prior is None else 7)
    law=laws.config((laws.CONTINUE,)*k,goal.device)
    observed=y[:,None].expand(-1,k,-1)
    raw=observed
    hidden=net.neural_init(*state,y).repeat_interleave(k,0)
    last=previous[:,None].expand(-1,k)
    memo=t.zeros_like(last)
    cache=[]
    predictions=[]
    equal=t.zeros((n,k),dtype=t.long,device=y.device)
    row=t.arange(n,device=y.device)[:,None]
    for j in range(h):
        cmd,memo=laws.action(observed,goal[:,j,None],memo,last,law[None],options[:,:,j])
        hidden,value=net.neural_advance(hidden,cmd.flatten(),raw.reshape(-1,3))
        result=t.cat([value.view(n,k,6),hidden.view(n,k,-1)],-1)
        # Two paths only share a state when every past AND the current actual issued command
        # agree, on the same row. Matching the last value alone would erase genuine hysteresis.
        if prior is None:
            all_prior,issued,combined=equal,cmd,result
        else:
            groups,asked,pre=prior[j]
            all_prior=t.cat([groups,equal],1)
            issued=t.cat([asked,cmd],1)
            combined=t.cat([pre,result],1)
        same=(equal[:,:,None]==all_prior[:,None])&(cmd[:,:,None]==issued[:,None])
        owner=same.to(t.int32).argmax(-1)
        selected=combined[row,owner]
        if prior is None:
            cache.append((equal,cmd,selected))
        if verify:
            assert same.any(-1).all()
            t.testing.assert_close(issued[row,owner],cmd,atol=0.,rtol=0.)
            if j==0:
                assert not owner.count_nonzero()
        equal=owner
        hidden=selected[...,6:].reshape(n*k,-1)
        output=selected[...,:6]
        raw=output[...,:3]
        observed=(raw/net.resolution).round()*net.resolution
        last=cmd
        predictions.append(t.cat((cmd[...,None],output),-1))
    return t.stack(predictions,2)[:,:,None],cache


def invariant(path):
    values=path[:,:,0]
    n,k,h,_=values.shape
    assert k==17 and t.isfinite(values).all()
    same=t.ones((n,k,k),dtype=t.bool,device=values.device)
    for j in range(h):
        z=values[:,:,j]
        same&=z[:,:,None,0]==z[:,None,:,0]
        equal=(z[:,:,None,1:]==z[:,None,:,1:]).all(-1)
        assert (equal|~same).all()
        if j==0:
            assert same.all()


def panel(group,name,snap,goal,active,check=False):
    target=p.tensor(goal)
    before=p.tensor(active)
    basis=proposal.basis(target.size(1),1,before)
    first=proposal.first(before,basis,1)
    args=controls(group,name,snap)
    left,cache=propagate(*args,target,first,verify=check)
    w=left.new_ones((len(target),1))
    more=proposal.second("mean_dir",left,w,target,before,basis,1)
    right,_=propagate(*args,target,more,cache,check)
    path=t.cat([left,right],1)
    options=t.cat([first,more],1)
    if check:
        invariant(path)
        # Batching may change roundoff, but not the mathematical common prefix.
        t.testing.assert_close(options[:,:,0],before[:,:1].expand(-1,17),atol=0.,rtol=0.)
    prices=p.old.summary(path,target)
    gain=prices[:,:1,:,0]-prices[...,0]
    risk=prices[...,1:]-prices[:,:1,:,1:]
    return options,gain,risk,w,risk,w,path


def choose(group,name,snap,goal,active,check):
    x=panel(group,name,snap,goal,active,check)
    action,info,forecast=p.decision(x)
    mask=(forecast[:,:,1:]<=p.sim.EPS).all(2)&(forecast[:,:,0]>.01)
    mask[:,0]=True
    np.testing.assert_array_equal(action[:,0],active[:,0])
    np.testing.assert_array_equal(mask.sum(1)-1,info[:,1])
    return action,info,mask,forecast


@t.inference_mode()
def episode(group,name,net,v,h,kind,check=False):
    state=u.score.start(v,h)
    history=u.legal(v)
    if group=="M":
        stream=m.Online(name,net)
    offsets=np.zeros((len(v["cmd"]),20),"f")
    trace,plans,decisions,allowed,est=[],[],[],[],[]
    for tick,end in zip(ORDERS,(4,8,12,20),strict=True):
        if group=="M":
            stream.consume(history,check)
        else:
            stream=u.Snapshot(name,net,history)
        a,info,mask,fx=choose(group,name,stream,v["ref"][:,tick:20],offsets[:,tick:],check)
        offsets[:,tick:]=a
        plans.append(offsets.copy())
        decisions.append(info)
        allowed.append(mask)
        est.append(fx)
        x,ob,state=u.score.execute(kind,v,h,laws.CONTINUE,offsets[:,tick:end],tick,state)
        history=u.advance(history,x,ob)
        trace.append(x)
    return dict(trace=np.concatenate(trace,1),plans=np.stack(plans,1),decision=np.stack(decisions,1),
                allowed=np.stack(allowed,1),forecast=np.stack(est,1),risk=np.zeros((len(offsets),4,17),"f"))


def recipe(group,name):
    stage=STAGE[group]
    return dict(original=sha(stage.LOCK),source=signature(),model=stage.sign(name),group=group,method=name)


def path(group,name,tag,kind):
    return ROOT/f"{group}_{name}_{tag}_{kind}.npz"


def lockfile(group):
    return ROOT/(group+"_frozen.json")


def weights(group,name):
    return {s:model_for(group,name,s)for s in SEEDS}


def fixed(group,name,nets,tag,kind,v,h):
    which=DATA[group].assign(tag)
    assert np.array_equal(which[::2],which[1::2])
    output={}
    for s in SEEDS:
        ids=np.flatnonzero(which==s)
        a=episode(group,name,nets[s],subset(v,ids),subset(h,ids),kind)
        for k,b in a.items():
            if k not in output:
                output[k]=np.empty((len(which),*b.shape[1:]),b.dtype)
            output[k][ids]=b
    if tag.endswith("_late"):
        event=h["z"][1::2,16]-160
        allowed=np.arange(20)[None]<=event[:,None]
        np.testing.assert_array_equal(output["trace"][::2,:,0][allowed],output["trace"][1::2,:,0][allowed])
    return output


def run(group):
    import fcntl
    guard=(ROOT/(group+".lock")).open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    u.pred.setup()
    assert read(ROOT/"pilot.json")["source"]==signature()
    data=DATA[group]
    results={}
    for name in FAMILIES[group]:
        before=recipe(group,name)
        nets=weights(group,name)
        for tag in data.LOOP:
            v,h=data.data(tag),data.data(tag,True)
            for j,kind in enumerate(data.KINDS):
                f=path(group,name,tag,kind)
                q=f.with_suffix(".json")
                if not q.exists():
                    y=fixed(group,name,nets,tag,kind,u.pred.profile(v,j),u.pred.profile(h,j))
                    save(f,**y)
                    write(q,dict(version=before,sha=sha(f)))
                assert read(q)==dict(version=before,sha=sha(f))
                results[q.name]=sha(q)
                print(group,name,tag,kind,len(results),flush=True)
        assert before==recipe(group,name)
    write(lockfile(group),dict(files=results,parents=2048,source=signature()))


def pilot():
    u.pred.setup()
    v,h=u.pilot_case()
    rows=[]
    for group,names in FAMILIES.items():
        for name in names:
            t.manual_seed(6101)
            net=model_for(group,name,6101)if group=="U" else m.pred.net.Observer(name).eval().cuda()
            result=episode(group,name,net,v,h,"standard",True)
            for key,x in result.items():
                np.testing.assert_array_equal(x[::2],x[1::2])
            base,price=replay.baseline("standard",v,h)
            replay.ledger("standard",v,h,result,base,price)
            rows.append(dict(group=group,method=name,arms=len(base),requests=4*len(base)))
            print(rows[-1],flush=True)
    write(ROOT/"pilot.json",dict(source=signature(),tests=rows))


if __name__=="__main__":
    import sys
    if sys.argv[1]=="pilot":
        pilot()
    else:
        run(sys.argv[1])
