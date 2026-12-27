"""A single causal model for the first search, observation revision and downstream actions."""
from base39 import *
import torch as t
import joint39 as core
import branch39 as net
import branch_train39 as trained
import recourse_data39 as data
import recourse_plant39 as plant
from recourse_data39 import Y,PILOT,TEST,TRAIN,SPEC,u,READY
from alias_labels39 import menu
from latent_predict38 import tensor,setup

METHODS=("inside","outside","direct","nodiff","reset","mixed")
MODES=("masked","mass","response","read")
START=Y/"first/models.json"


def source():
    return {**plant.source(),**net.source(),**signed(__file__,core.__file__)}


def files(tag,m,stage):
    assert m in METHODS and stage in ("first","post")
    f=Y/stage/f"{tag}_{m}.npz"
    return f,f.with_suffix(".json")


def prior(x,actor,plans,ref):
    z,h,mass,prob,l,rho,fast=actor.infer(x)
    n,k,L=plans.shape
    assert (k,L)==(7,8)and z.shape==(n,2,32)and ref.shape==(n,28)
    z=z[:,None].expand(-1,k,-1,-1)
    h=h[:,None].expand(-1,k,-1,-1).contiguous()
    prev=x[3][:,None,None].expand(n,k,2)
    see=x[4][:,None,None].expand(n,k,2,3)
    history=[]
    for tick in range(L):
        cmd=plans[:,:,tick,None].expand(-1,-1,2)
        z,h,point=actor.frame(z,h,prev,see,cmd)
        prev=cmd
        see=(point[...,1:4]/actor.resolution).round()*actor.resolution
        history.append(point)
    first=t.stack(history,3)
    assert t.equal(first[...,0],plans[:,:,None].expand(-1,-1,2,-1))
    # Each mechanism's last hypothetical packet is different. Flatten the worlds rather
    # than feeding their average back to the low-level controller.
    q=n*k*2
    offsets=tensor(menu())[None].expand(q,-1,-1)
    goal=ref[:,None,None,8:].expand(-1,k,2,-1).reshape(q,20)
    result=actor.simulate((z.reshape(q,1,32),h.reshape(q,1,112)),
           prev.reshape(-1),see.reshape(q,3),goal,offsets)
    later=result[:,:,0].reshape(n,k,2,17,20,11)
    assert t.equal(later[:,:,:,0],later[:,:,:,1])
    assert t.equal(later[:,:,:,0:1,0].expand(-1,-1,-1,17,-1),later[:,:,:,:,0])
    whole=t.cat([first[:,:,:,None].expand(-1,-1,-1,17,-1,-1),later],4)
    cost=core.metrics(whole,ref)
    return dict(head=first,charge=cost,prob=mass,rho=rho,position=fast[:,2])


def gain(price):
    d=price-price[:,:1,:,:1]
    d[...,0]*=-1.
    return d


def utility(change):
    g=change[...,0]
    b=change[...,1:].max(-1)
    return np.where(b<=1.e-7,g,np.minimum(g,0.)-.5-.5*b/.01)


def valuation(x):
    q=gain(x["charge"].astype("d"))
    u=utility(q)
    w=x["prob"].astype("d")
    np.testing.assert_allclose(w.sum(1),1.,rtol=0.,atol=1.e-7)
    planned=(u*w[:,None,:,None]).sum(2)
    assert (planned[:,0,:2]==0.).all()
    return dict(blind=planned.argmax(-1),prior_value=planned.max(-1),utilities=u)


def feedback(actor,origin,new,executed,ref,head):
    # Observed packet after each committed command belongs to the actual trajectory.
    start=actor.infer(origin)
    current=actor.infer(new)
    state=actor.assimilate(start,current,origin[3],origin[4],executed)
    z,h,w,prob,l,rho,fast=state
    actions=tensor(menu())[None].expand(len(z),-1,-1)
    branch=actor.simulate(state,new[3],new[4],ref[:,8:],actions)
    assert t.equal(branch[:,0],branch[:,1])
    assert t.equal(branch[:,:1,:,0].expand(-1,17,-1,-1),branch[:,:,:,0])
    whole=t.cat([head[:,None].expand(-1,17,-1,-1,-1),branch],3)
    c=core.metrics(whole,ref).transpose(1,2)
    return dict(price=c,mass=w,q=fast[:,2],external=prob[:,0]*rho,estimate=rho)


def classify(plan,reply):
    pre=gain(plan["charge"].astype("d"))
    after=reply["price"].astype("d")
    delta=after-after[:,:,:,:1]
    delta[...,0]*=-1.
    post=pre[:,:,:,:1]+delta
    np.testing.assert_array_equal(post[:,:,:,0],pre[:,:,:,0])
    old=plan["prob"][:,None,:,None].astype("d")
    now=reply["mass"][...,None].astype("d")
    both=[]
    for w,c in [(old,pre),(now,pre),(old,post),(now,post)]:
        fields=(w*utility(c)).sum(-2)
        assert np.isfinite(fields).all() and (fields[:,0,0]==0.).all()
        both.append(fields.argmax(-1))
    choice=np.stack(both,2)
    assert not (choice==1).any()
    np.testing.assert_array_equal(choice[:,:,0],plan["blind"])
    return dict(index=choice,mass=reply["mass"][:,:,0],external=reply["external"],
               q=reply["q"],estimate=reply["estimate"])


def assign(tag):
    return u.assign(tag)if tag!=PILOT else np.full(2*SPEC[tag][1],6101)


def get_model(m,s,pilot):
    if pilot:
        t.manual_seed(s)
        return net.Branch(m).cuda().eval()
    assert read(trained.LOCK)["weights"][f"{m}_{s}"]==sha(net.files(m,s)[-1])
    return net.fetch(m,s)


def group(tag,stage):
    assert stage in ("first","post")
    a=data.get(tag)
    origin=data.visible(tag)
    owner=assign(tag)
    n=len(owner)
    assert len(a["ref"])==n
    slim=lambda y:y.reshape(n,-1)
    if stage=="first":
        keys=np.column_stack([slim(x)for x in (*a.values(),*origin.values())])
        reps=1
        rx=updated=None
    else:
        rx=plant.observed(tag)
        updated=plant.proposal(tag)
        duplicate=lambda v:np.repeat(v,7,axis=0).reshape(n*7,-1)
        keys=np.column_stack([duplicate(x)for x in (*origin.values(),a["cmd"],a["packet"],a["ref"])]+
             [x.reshape(n*7,-1)for x in (a["plan"],rx,*updated.values())])
        reps=7
    return a,origin,owner,keys,reps,rx,updated


@t.inference_mode()
def calculate(tag,m,stage,material,boot=False):
    a,origin,owner,keys,reps,rx,updated=material
    n=len(owner)
    rows=np.repeat(owner,reps)
    result={}
    prior_stage=stored(tag,m,"first")if stage=="post"else None
    number=0
    for s in np.unique(owner):
        actor=get_model(m,int(s),boot)
        ix=np.flatnonzero(rows==s)
        _,unique,undo=np.unique(keys[ix],axis=0,return_index=True,return_inverse=True)
        use=ix[unique]
        number+=len(use)
        parts=[]
        chunk=96 if stage=="first"else 256
        for j in range(0,len(use),chunk):
            take=use[j:j+chunk]
            i=take//reps
            x=tuple(tensor(origin[k][i])for k in net.PS)
            goal=tensor(a["ref"][i])
            if stage=="first":
                value=prior(x,actor,tensor(a["plan"][i]),goal)
            else:
                pair=i,take%7
                y=tuple(tensor(updated[k][pair])for k in net.PS)
                actual=np.concatenate([a["plan"][pair][...,None],rx[pair]],-1)
                value=feedback(actor,x,y,tensor(actual),goal,tensor(prior_stage["head"][pair]))
            parts.append({k:v.cpu().numpy()for k,v in value.items()})
        for k in parts[0]:
            v=np.concatenate([p[k]for p in parts])[undo.ravel()]
            if k not in result:
                result[k]=np.empty((len(rows),*v.shape[1:]),v.dtype)
            result[k][ix]=v
    if stage=="first":
        priced=valuation(result)
        result["blind"]=priced["blind"]
        result["prior_value"]=priced["prior_value"]
        np.testing.assert_allclose(result["head"][:,:,:,0,0],a["plan"][:,:,0,None].repeat(2,axis=2),
                     rtol=0.,atol=1.e-8)
    else:
        diagnosis={k:z.reshape(n,7,*z.shape[1:])for k,z in result.items()}
        result=classify(prior_stage,diagnosis)
    same=(a["packet"][::2]==a["packet"][1::2]).all((1,2))
    if stage=="post":
        same=same[:,None]&(rx[::2]==rx[1::2]).all((2,3))
    for item in result.values():
        np.testing.assert_array_equal(item[::2][same],item[1::2][same])
    return result,number


def stamp(tag,m,stage):
    x=dict(tag=tag,method=m,role=stage,source=source(),initial=sha(data.representations(tag,"input")[-1]),
       fitted=None if tag==PILOT else sha(trained.LOCK))
    if stage=="post":
        x.update(visible=sha(data.representations(tag,"post")[-1]),prior=sha(files(tag,m,"first")[1]),
                 commitment=sha(data.FIRST)if tag in TEST else None)
    return x


def operate(tag,stage):
    setup()
    mat=group(tag,stage)
    for m in METHODS:
        f,r=files(tag,m,stage)
        meta=stamp(tag,m,stage)
        value,n=calculate(tag,m,stage,mat,boot=tag==PILOT)
        save(f,**value)
        write(r,dict(receipt=meta,data=sha(f),unique=n))
        print(tag,stage,m,n,flush=True)


def stored(tag,m,stage):
    f,r=files(tag,m,stage)
    stamp0=read(r)
    assert stamp0["receipt"]==stamp(tag,m,stage) and stamp0["data"]==sha(f)
    return load(f)


if __name__=="__main__":
    operate(sys.argv[2],sys.argv[1])
