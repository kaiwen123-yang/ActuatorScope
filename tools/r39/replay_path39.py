"""Audit the frozen temporal comparator. No simulator outcomes enter any path computation."""
from base39 import *
import torch as t
import alias_model39 as model
import alias_predict39 as original
import alias_features39 as features
import step_layer39 as flow
from alias_data39 import F,PILOT,TEST,PHASE
from alias_train39 import flatten
from alias_labels39 import menu
from latent_predict38 import tensor,setup
import laws37 as laws

B=flow.ROOT
LOCK=B/"fixed/frozen.json"
OPTIONS=("separate","reordered","fixed","aligned","aligned_fixed","aligned_reordered","physical")


def source():
    return {**model.recipe(),**signed(__file__,flow.__file__,original.__file__,features.__file__)}


def slots(tag,seed):
    f=B/("test"if tag==PILOT else "fixed")/f"{tag}_{seed}.npz"
    return f,f.with_suffix(".diagnostics.npz"),f.with_suffix(".json")


def encode(net,visible):
    z,_,h,last,y,goal,_,_=visible
    p,l,rho,fast,init=net.revise(visible)
    return z,init,last,y,goal


def run(net,encoded,plans,track,fixed=None,merge=True):
    z,h,last,packet,ref=encoded
    n,k,H=plans.shape
    assert track in ("nominal","actual")
    assert fixed is None or fixed.shape==(n,k,H)
    if track=="nominal":
        nominal=model.base.servo39.dyn.solve(z[:,None],last,plans,packet,ref,net.coeff.expand(k,5))[:,:,0]
    physical=t.cat([z,z.new_zeros(n,1)],-1)[:,None].expand(n,k,32).contiguous()
    current=h.repeat_interleave(k,0)
    seen=packet[:,None].expand(-1,k,-1)
    prev=last[:,None].expand(-1,k)
    integral=t.zeros_like(prev)
    group=t.zeros(n,k,dtype=t.long,device=h.device)
    row=t.arange(n,device=h.device)[:,None]
    seq=[]
    for j in range(H):
        if fixed is None:
            cmd,integral=laws.action(seen,ref[:,j,None],integral,prev,net.coeff,plans[:,:,j])
        else:
            cmd=fixed[:,:,j]
        if track=="nominal":
            point=nominal[:,:,j,1:]
        else:
            moved=flow.step(physical,prev,cmd)
            point=moved[:,:,1:11]
            physical=t.cat((moved[:,:,11:],physical[:,:,8:]),-1)
        x=t.cat((cmd[...,None]/.08,seen/net.sense,point/net.scale),-1)
        current=net.memory(x.flatten(0,1),current)
        correction=net.next(current).view(n,k,10)
        f=point+net.scale*correction.tanh()*3.
        observed=t.stack([abs(f[...,5]),abs(f[...,4])],-1)
        peak=t.maximum(observed,t.stack([f[...,6],f[...,8]],-1))
        power=t.stack([f[...,7],f[...,9]],-1).relu()
        grid=t.stack((peak,t.minimum(power,peak.square())),-1).flatten(-2)
        raw=t.cat((f[...,:6],grid,current.view(n,k,-1)),-1)
        if merge:
            same=(group[:,:,None]==group[:,None])&(cmd[:,:,None]==cmd[:,None])
            group=same.to(t.int32).argmax(-1)
            parts=raw[row,group]
        else:
            parts=raw
        current=parts[:,:,10:].reshape(n*k,-1).contiguous()
        seen=(parts[...,:3]/net.resolution).round()*net.resolution
        prev=cmd
        seq.append(t.cat((cmd[...,None],parts[...,:10]),-1))
    return t.stack(seq,2),nominal if track=="nominal"else None


def decision(sequence,goal):
    price=model.base.metrics(sequence,goal)
    picked,ok=original.select(model.base.changes(price))
    return picked,ok,price


def measure(a,b,goal):
    pick0=decision(a,goal)[0]
    pick1=decision(b,goal)[0]
    delta=(a-b).double().abs()
    cmd=delta[...,0]
    prior=(cmd>0).to(t.int32).cumsum(-1)==0
    prefix=(delta[...,1:]*prior[...,None]).flatten(1)
    result=dict(choice=(pick0!=pick1),command=cmd.amax((1,2)),identical_order=(cmd==0.).all(-1).sum(1),
         observable=delta[...,1:4].flatten(1).amax(1),motion=delta[...,4].flatten(1).amax(1),
         shaft=delta[...,5].flatten(1).amax(1),current=delta[...,6].flatten(1).amax(1),
         peak=delta[...,7:11].flatten(1).amax(1),prefix=prefix.amax(1),
         load_rms=delta[...,4].square().mean((1,2)).sqrt(),
         shaft_rms=delta[...,5].square().mean((1,2)).sqrt())
    return result


def trial(net,other,x,plans):
    encoded=encode(net,x)
    goal=encoded[-1]
    true=net(x,plans)
    omega=true[0]
    raw=true[5][:,:,0]
    same,nominal=run(net,encoded,plans,"nominal")
    assert t.equal(raw,same)
    orig=original.forecast("temporal",net,x,plans)
    aligned,_=run(net,encoded,plans,"actual")
    revisited,_=run(net,encoded,plans,"actual",aligned[...,0])
    assert t.equal(aligned,revisited)
    check,_=run(net,encoded,plans,"actual",raw[...,0])
    assert t.equal(check[...,0],raw[...,0])
    branch,_=run(net,encoded,plans,"nominal",merge=False)
    reverse=net.recurrent(*encoded,plans.flip(1))[:,:,0].flip(1)
    swapped,_=run(net,encoded,plans.flip(1),"actual")
    alternate=swapped.flip(1)
    assert t.equal(aligned[:,0],aligned[:,1])
    assert t.equal(aligned[:,:,:1],aligned[:,:1,:1].expand(-1,plans.size(1),-1,-1))
    # Independent physics branch check. Do not swap in any true latent coordinate.
    p,l,rho,fast,_=other.revise(x)
    z,w=other.hypotheses(x[0],p,rho,fast)
    physical=other(x,plans)[5]
    initial=z[:,None].expand(-1,plans.size(1),-1,-1)
    again=flow.replay(initial,x[3][:,None,None].expand_as(physical[...,0,0]),physical[...,0])[...,:11]
    assert t.equal(physical,again)
    before=physical[:,:,0]
    after=again[:,:,0]
    shifts=(nominal[...,0]-raw[...,0]).abs()
    differs=shifts>1.e-7
    onset=t.where(differs.any(-1),differs.to(t.int32).argmax(-1)+1,0)
    diagnostics=dict(nominal_mrad=1000.*shifts.amax((1,2)),split=differs.any(-1).sum(1),
            first=onset,displaced=differs.sum((1,2)))
    for k,a,b in zip(OPTIONS,(raw,raw,raw,raw,aligned,aligned,before),
       (branch,reverse,check,aligned,revisited,alternate,after),strict=True):
        diagnostics.update({k+"_"+name:q for name,q in measure(a,b,goal).items()})
    pick,valid,price=decision(aligned,goal)
    revised={**orig,"mechanics":aligned[:,:,None,:,4:7],"choice":pick,"eligible":valid,"expected":price}
    return orig,revised,diagnostics


@t.inference_mode()
def compare(tag,seed):
    setup()
    net=model.fetch("temporal",seed)
    other=model.fetch("pair",seed)
    arrays=features.load_features(tag,seed)
    v=tuple(flatten(x)for x in model.features(arrays))
    actions=tensor(menu())
    data=[[],[],[]]
    for j in range(0,len(v[0]),192):
        x=[tensor(a[j:j+192])for a in v]
        branches=actions[None].expand(len(x[0]),-1,-1).contiguous()
        packs=trial(net,other,x,branches)
        for arr,new in zip(data,packs,strict=True):
            arr.append({k:a.cpu().numpy()for k,a in new.items()})
    orig,new,diag=[{k:original.rearrange(np.concatenate([a[k]for a in group]))for k in group[0]}for group in data]
    if tag!=PILOT:
        saved=original.load_locked("temporal",seed,tag)
        assert set(orig)==set(saved)
        for k,a in orig.items():
            np.testing.assert_array_equal(a,saved[k])
    same=np.ones((3,len(v[0])//6),bool)
    for a in arrays.values():
        same&=(a[:,::2]==a[:,1::2]).reshape(3,same.shape[1],-1).all(2)
    for a in new.values():
        np.testing.assert_array_equal(a[:,::2][same],a[:,1::2][same])
    f,s,r=slots(tag,seed)
    save(f,**new)
    save(s,**diag)
    write(r,dict(tag=tag,seed=seed,source=source(),adjusted=sha(f),diagnosis=sha(s),rows=len(v[0]),
        same=int(same.sum()),base=sha(features.file(tag,seed)),weights=sha(model.files("temporal",seed)[0]),
        forecast=sha(original.LOCK)))
    print(tag,seed,len(v[0]),diag["split"].sum(),diag["reordered_choice"].sum(),diag["fixed_shaft_rms"].mean(),
          diag["aligned_choice"].sum(),diag["aligned_reordered_choice"].sum(),flush=True)


def lock():
    index={}
    for tag in TEST:
        for s in SEEDS:
            f,x,r=slots(tag,s)
            q=read(r)
            assert q["source"]==source()and q["adjusted"]==sha(f)and q["diagnosis"]==sha(x)
            assert q["forecast"]==sha(original.LOCK)
            index[r.name]=sha(r)
    write(LOCK,dict(records=index,source=source(),methods=["temporal","aligned"]))
    print(len(index),flush=True)


def fetch(tag,s):
    f,x,r=slots(tag,s)
    if tag!=PILOT:
        assert read(LOCK)["records"][r.name]==sha(r)
    q=read(r)
    assert q["source"]==source()and q["adjusted"]==sha(f)and q["diagnosis"]==sha(x)
    return load(f),load(x)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    else:
        compare(sys.argv[1],int(sys.argv[2]))
