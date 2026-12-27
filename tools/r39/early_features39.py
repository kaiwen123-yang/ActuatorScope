"""Possible shocks are introduced into estimated state copies. No future label or object reaches this function."""
from base39 import *
import torch as t
import early_data39 as d
import delayed_run39 as policy
import step_layer39 as dynamics
from early_data39 import D,SPEC,PILOT,TRAIN,u
from delayed_run39 import fc,core,older,profile,tensor,subset,Stream,laws,sim
from online39 import permission

FAST=("strict03","strict15","review40")
SCHEDULE=("selected",*FAST)
CHANGES=("inertia","dry_low","dry_high","stiff","delay_low","delay_high","mixture","resist","assist")
ONSET=(0,4,8)


def files(tag):
    return [D/"initial"/(tag+s)for s in (".npz",".json")]


def sources():
    return {**policy.signature(),**d.sources(),**signed(__file__,dynamics.__file__)}


def modify(z):
    # Deterministic supports only. These coefficients belong to the estimated motor model.
    n=len(z)
    v=z[:,None].expand(n,len(CHANGES),31).clone()
    mass=t.where(z[:,8]>=.011,.0059,.01725)
    v[:,0,8]=mass
    v[:,1,12]=(.42*z[:,12]).clamp(.012,.29)
    v[:,2,12]=(1.80*z[:,12]).clamp(.012,.29)
    v[:,3,9]=(1.48*z[:,9]).clamp(28.,202.)
    v[:,3,10]=(z[:,10]/1.48).clamp(.0003,.011)
    v[:,4,14]=(z[:,14]-5.).clamp(1.,18.)
    v[:,5,14]=(z[:,14]+5.).clamp(1.,18.)
    v[:,6,8]=mass
    v[:,6,9]=(.65*z[:,9]).clamp(28.,202.)
    v[:,6,10]=(z[:,10]/.65).clamp(.0003,.011)
    v[:,6,12]=v[:,2,12]
    v[:,6,14]=t.where(z[:,14]>9.,v[:,4,14],v[:,5,14])
    v[:,7,23]+=.10
    v[:,8,23]-=.10
    return v


def stress(z,last,y,ref,plan,model):
    n=len(z)
    options=modify(z)
    m=len(CHANGES)
    k=1+m*len(ONSET)
    phases=t.cat([z[:,None],options.repeat(1,len(ONSET),1)],1)
    event=t.tensor([99]+[s for s in ONSET for _ in CHANGES],device=z.device)
    initial=z[:,None,None].expand(-1,4,k,-1)
    extra=z.new_zeros(n,4,k,1)
    state=initial[...,:8]
    nominal=initial[...,8:]
    measured=y[:,None,None].expand(-1,4,k,3)
    prev=last[:,None,None].expand(-1,4,k)
    integral=t.zeros_like(prev)
    seq=[]
    coeff=laws.config((laws.CONTINUE,),z.device)[0]
    for at in range(20):
        if at in ONSET:
            nominal=t.where(event[None,None,:,None]==at,phases[:,None,:,8:],nominal)
        cmd,integral=laws.action(measured,ref[:,None,None,at],integral,prev,coeff,plan[:, :,None,at])
        pred=dynamics.step(t.cat((state,nominal,extra),-1),prev,cmd)
        state=pred[...,11:]
        seq.append(pred[...,:11])
        measured=(pred[...,1:4]/model.resolution).round()*model.resolution
        prev=cmd
    y=t.stack(seq,3)
    assert t.equal(y[:,0:1,:,0],y[:,1:2,:,0]) and (y[:,:,:,0,0]==y[:,0:1,:1,0,0]).all()
    price=core.metrics(y,ref)
    diff=price[:,1:]-price[:,:1]
    diff[...,0]*=-1.
    return diff


def stress_features(cost):
    scale=cost.new_tensor([1.,.01,.01,.01,.01,.01,.01,.01,.01])
    z=(cost/scale).asinh()
    d=z[:,:,1:]
    score=cost[:,:,1:,0]
    pressure=cost[:,:,1:,1:].amax(-1)
    bad=(pressure>sim.EPS)
    shape=(*score.shape[:2],len(ONSET),len(CHANGES))
    by_time=t.stack(((score.reshape(shape)).mean(-1),bad.reshape(shape).float().mean(-1)),3).flatten(2)
    f=t.cat((d.mean(2),d.amax(2),d.amin(2),d.std(2),by_time,
              score.asinh(),(pressure/.01).asinh(),(score.masked_fill(bad,0.)).asinh(),
              bad.float().mean(-1,keepdim=True)),2)
    return f.flatten(1)


@t.inference_mode()
def inspect(net,x):
    assert set(x)=={"cmd","packet","ref","fit_param","fit_score","fit_normalized","fit_residual"}
    n=len(x["cmd"])
    controller=Stream("joint",net)
    controller.observe(older.legal(x))
    plans,delta,chance=controller.panel(x["ref"],np.zeros((n,20),"f"),"strict15")
    a,b=delta.cpu().numpy(),chance.cpu().numpy()
    choice=[]
    for key in FAST:
        allow=permission(a,b,key)
        v=np.where(allow,a[...,0],-np.inf)
        v[:,0]=0.
        choice.append(v.argmax(1))
    picks=np.stack(choice,1)
    study=np.column_stack([np.zeros(n,int),picks])
    row=t.arange(n,device=plans.device)[:,None]
    ix=t.tensor(study,device=plans.device)
    order=plans[row,ix]
    assert not order[:,:,0].count_nonzero()
    base=fc.center(controller.state)[1][:,0]
    goal=tensor(x["ref"])
    parts=[]
    for i in range(0,n,96):
        q=slice(i,i+96)
        parts.append(stress(base[q],controller.last[q],controller.measured[q],goal[q],order[q],net))
    response=t.cat(parts,0)
    original=delta[row,ix[:,1:]]
    q=chance[row,ix[:,1:]]
    gap=float(abs(response[:,:,0]-original).max())
    assert gap<3.e-5,gap
    p,w,context=controller.state
    spread=(((w-base[:,None]).square()*p[...,None]).sum(1)+1.e-12).sqrt()
    scale=t.cat([net.units,net.device_units])
    local=t.cat(((base/scale).asinh(),(spread/scale).asinh(),p,
         controller.measured/controller.measured.new_tensor([.08,3.,1.7]),
         controller.last[:,None]/.08,goal/.08,order[:,1:,:10].flatten(1)/.02,
         (original/net.effect_unit).asinh().flatten(1),q,1.*(ix[:,1:]!=0)),1)
    extras=stress_features(response)
    assert t.isfinite(local).all()and t.isfinite(extras).all()
    return dict(basic=local.cpu().numpy(),stress=extras.cpu().numpy(),picks=picks,
                local_risk=q.cpu().numpy(),gain=original[:,:,0].cpu().numpy()),gap


def compute(tag):
    fc.setup()
    ids=u.assign(tag)
    models={s:core.fetch("joint",s)for s in SEEDS}
    material=d.get(tag)
    items=[]
    maximum=0.
    for j,kind in enumerate(d.programs(tag)):
        view=profile(material,j)
        v={}
        for seed,actor in models.items():
            q=np.flatnonzero(ids==seed)
            if not len(q):
                continue
            result,gap=inspect(actor,subset(view,q))
            maximum=max(maximum,gap)
            for k,a in result.items():
                if k not in v:
                    v[k]=np.empty((len(ids),*a.shape[1:]),dtype=a.dtype)
                v[k][q]=a
        same=(view["packet"][::2]==view["packet"][1::2]).all((1,2))&(view["cmd"][::2]==view["cmd"][1::2]).all(1)
        for val in v.values():
            np.testing.assert_array_equal(val[::2][same],val[1::2][same])
        if tag in TRAIN:
            # Only compare the actual first choice after extracting legal features.
            for k,code in enumerate(FAST):
                found=policy.get("loop",code,tag)["choice"][j,:,0]
                np.testing.assert_array_equal(v["picks"][:,k],found)
        v["same"]=np.repeat(same,2)
        items.append(v)
    f,r=files(tag)
    save(f,**{k:np.stack([v[k]for v in items])for k in items[0]})
    write(r,dict(tag=tag,prior=sha(d.files(tag)[0]),source=sources(),steps=ONSET,changes=CHANGES,
          weights=sha(core.MODELS/"locked.json"),output=sha(f),difference=maximum,
          state_columns=v["basic"].shape[1],stress_columns=v["stress"].shape[1],rows=len(ids)*len(items)))
    print(tag,len(items),len(ids),maximum,flush=True)


def get(tag):
    f,r=files(tag)
    q=read(r)
    assert q["source"]==sources()and q["output"]==sha(f)and q["prior"]==sha(d.files(tag)[0])
    return load(f)


if __name__=="__main__":
    compute(sys.argv[1])
