"""Eight precommitted selectors, one fixed information history, two prescribed shaft waveforms."""
from base39 import *
import scale_decide39 as plan
import scale_data39 as d
from scale_decide39 import G,PILOT,TEST,METHODS,SCALES,CASES,EPS

RULES=("position","torque","middle","expected","worst","hold400","osc400","true")
TARGET=np.array([1.,-1.])[:,None]*.20*np.sin(2.*np.pi*np.arange(1.,21.)/20.)
SQ=.030
ST=.15
LOCK=G/"pred/goal_locked.json"


def source():
    return {**plan.signature(),**signed(__file__)}


def quadratic(x,reference):
    assert x.shape[1:]==(3,17,20,3)and reference.shape==(len(x),20)
    q,tau=x[...,0].astype("d"),x[...,1].astype("d")
    angle=np.mean(((q-reference[:,None,None])/SQ)**2,-1)
    power=np.mean((tau/ST)**2,-1)
    fixed=np.mean((TARGET/ST)**2,1)
    a=angle[:,:,None]+fixed[None,None,:,None]
    c=np.einsum("nsjt,gt->nsgj",tau,TARGET)/(20.*ST**2)
    return a,power[:,:,None],c,angle[:,:,None]


def direct(x,reference,units):
    q,tau=x[...,0].astype("d"),x[...,1].astype("d")
    error=q-reference[:,None,None]
    actual=tau*units[...,None,None]
    task=actual[:,:,None]-TARGET[None,None,:,None]
    return np.mean((error/SQ)**2,-1)[:,:,None]+np.mean((task/ST)**2,-1)


def lock_in(x,ref):
    a,b,c,angle=quadratic(x["motion"],ref)
    price=x["price"].astype("d")
    legal=(price[...,1:]-price[:,:,:1,1:]<=EPS).all(-1)
    assert legal[:,:,:2].all()
    def loss(mu,variance=0.):
        return a+b*(mu**2+variance)-2.*c*mu
    mid=loss(1.5)
    j=[np.broadcast_to(angle,mid.shape),mid-angle,mid,loss(1.5,.25),np.maximum(loss(1.),loss(2.))]
    for name in ("hold400","osc400","true"):
        j.append(loss(x["unit"][:,:,CASES.index(name),None,None]))
    scores=np.stack(j,3)
    assert scores.shape==(len(a),3,2,8,17)and np.isfinite(scores).all()
    selected=np.where(legal[:,:,None,None],scores,np.inf).argmin(-1)
    assert (selected!=1).all()
    np.testing.assert_array_equal(selected[:,:,0,0],selected[:,:,1,0])
    np.testing.assert_array_equal(selected[:,0,:,:5],selected[:,1,:,:5])
    return selected.astype("i")


def paths(tag):
    f=G/"pred"/(tag+"_goal.npz")
    return [f,f.with_suffix(".json")]


def run(tag):
    v=d.get(tag)
    gate=None if tag==PILOT else sha(plan.LOCK)
    choices={}
    errors=[]
    for m in METHODS:
        x=plan.fetch(tag,m)
        ref=v["ref"].astype("d")
        choices[m]=lock_in(x,ref)
        if tag==PILOT:
            a,b,c,angle=quadratic(x["motion"],ref)
            z=np.ones((len(a),3))
            for u in (z,z*1.5,z*2.,x["unit"][:,:,CASES.index("osc400")]):
                power=u[...,None,None]
                expected=direct(x["motion"],ref,u)
                gap=abs(expected-(a+power**2*b-2.*power*c))
                errors.append(float(gap.max()))
            lhs=(direct(x["motion"],ref,z)+direct(x["motion"],ref,z*2.))/2.
            errors.append(float(abs(lhs-(a+2.5*b-3.*c)).max()))
            assert max(errors)<1.e-10
    f,r=paths(tag)
    save(f,**choices)
    write(r,dict(controller=gate,decisions=sha(f),source=source(),tag=tag,
               trial_checks=len(errors),formula_error=max(errors) if errors else None))
    print(tag,len(choices),sum(x.size for x in choices.values()),max(errors)if errors else 0.,flush=True)


def freeze():
    ids={}
    for tag in TEST:
        f,r=paths(tag)
        x=read(r)
        assert x["controller"]==sha(plan.LOCK)and x["source"]==source()and x["decisions"]==sha(f)
        ids[tag]=sha(r)
    write(LOCK,dict(source=source(),complete=ids,methods=METHODS,policies=RULES,target=TARGET.tolist()))
    print("locked",len(ids),flush=True)


def current(tag):
    f,r=paths(tag)
    if tag!=PILOT:
        assert read(LOCK)["complete"][tag]==sha(r)
    x=read(r)
    assert x["decisions"]==sha(f)and x["source"]==source()
    return load(f)


def hand():
    x=np.array([.40,.89])
    mid=(1.5*x-1.)**2
    mean=((x-1.)**2+(2.*x-1.)**2)/2.
    np.testing.assert_allclose(mean,mid+.25*x**2,atol=1.e-15)
    np.testing.assert_allclose(mean,[.2,.31025])
    assert mid.argmin()==1 and mean.argmin()==0


if __name__=="__main__":
    hand()
    if sys.argv[1]=="lock":
        freeze()
    else:
        run(sys.argv[1])
