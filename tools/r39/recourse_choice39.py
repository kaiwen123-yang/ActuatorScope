"""Separate direct motion and the realized value of revising the continuation policy."""
from base39 import *
import recourse_data39 as d
import recourse_plant39 as sim
import recourse_policy39 as net
import dual_policy39 as proxy
import dual_value39 as math0
from recourse_policy39 import Y,TRAIN,TEST,PILOT,METHODS,MODES
from recourse_data39 import TASKS,TASK,FIRST,LATER

ROUTES=("informed","direct","natural","nominal","analytic","separation","opposite")
REG=.02


def source():
    return {**net.source(),**signed(__file__,proxy.__file__,math0.__file__)}


def files(m):
    f=Y/"fit"/(m+".npz")
    return f,f.with_suffix(".json")


def selections(tag):
    f=Y/"first"/(tag+"_selection.npz")
    return f,f.with_suffix(".json")


def model_data(a):
    return dict(mean=a["head"][...,1:4])


def design(a,v,channel):
    # All values precede the choice of a prefix. Only known references and a model simulation belong here.
    valuation=net.valuation(a)
    u=valuation["utilities"]
    n=len(u)
    actions=np.arange(n)[:,None],np.arange(7)[None]
    j=valuation["blind"]
    np.testing.assert_array_equal(j,a["blind"])
    np.testing.assert_array_equal(valuation["prior_value"],a["prior_value"])
    expected=a["prior_value"]
    mean=a["head"][...,1:4].astype("d").reshape(n,7,2,24)
    diff=mean[:,:,0]-mean[:,:,1]
    weight=np.einsum("pij,npj->npi",channel["precision"],diff)
    distance=np.sqrt(np.maximum(0.,np.sum(diff*weight,-1)))
    r=a["prob"][:,0,None].astype("d")
    turning=math0.expected(u,r,distance)
    np.testing.assert_allclose(expected,turning["common"],atol=2.e-5,rtol=1.e-6)
    best=turning["prior_value"]
    rows=np.arange(n)[:,None,None],np.arange(7)[None,:,None],np.arange(2)[None,None,:]
    movement=net.gain(a["charge"].astype("d"))
    chosen=movement[(*rows,j[...,None])]
    fallback=movement[:,:,:,0]
    transformed=np.concatenate((fallback.reshape(n,7,-1),chosen.reshape(n,7,-1)),2)
    scale=np.tile(np.array([1.,.01,.01,.01,.01,.01,.01,.01,.01]),4)
    relative=np.arcsinh(transformed/scale)
    raw_charges=np.stack((u.max(3),u[(*rows,j[...,None])]),-1).reshape(n,7,-1)
    signal=np.column_stack((a["prob"][:,0],a["rho"]/.10,a["position"]/.05,
            v["ref"][:,7]/.1,v["ref"][:,13]/.1,v["ref"][:,18]/.1,
            v["ref"][:,25]/.1,v["packet"][:,-1]/np.array([.08,3.,1.7])))
    amplitudes=np.broadcast_to(d.old.AMP/.03,(n,7))
    cost=np.stack([expected,best,turning["information"],turning["full"]-expected,
                   turning["derivative"],turning["switches"],distance],2)
    extra=np.stack([amplitudes,abs(amplitudes),amplitudes**2],2)
    basis=(signal[:,None,:,None]*extra[:,:,None]).reshape(n,7,-1)
    observed=np.arcsinh(diff.reshape(n,7,8,3)/np.array([.002,.12,.08]))
    cues=np.concatenate([extra,basis,relative,np.arcsinh(raw_charges),np.arcsinh(cost),
                        np.linalg.norm(observed,axis=2),observed[:,:,-1]],2)
    features=cues-cues[:,:1]
    assert features.shape[:2]==(n,7)and np.isfinite(features).all()and not features[:,0].any()
    return features,expected,best,distance


def targets(truth,choice):
    c=truth["cost"]
    w=c-c[:,:1,:1]
    w[...,0]*=-1.
    u=net.utility(w)
    i=np.arange(len(c))[:,None]
    j=np.arange(7)[None]
    direct=u[i,j,choice[:,:,0]]
    read=u[i,j,choice[:,:,3]]
    x=direct-direct[:,:1]
    total=read-read[:,:1]
    return np.stack([x,total-x,total],2)


def ridge(x,y):
    assert not x[:,0].any()and not y[:,0].any()
    a=x.reshape(-1,x.shape[-1])
    b=y.reshape(-1,y.shape[-1])
    std=np.mean(a*a,0)**.5
    std=std.clip(min=1.e-7)
    z=a/std
    gram=z.T@z
    reg=REG*np.diag(np.diag(gram).clip(min=1.e-7))
    coefficient=np.linalg.solve(gram+reg,z.T@b)/std[:,None]
    labels=x@coefficient
    error=float(abs(labels[:,:,2]-labels[:,:,:2].sum(2)).max())
    assert error<1.e-8
    return coefficient,error


def calibrate(m):
    assert m in METHODS
    settings={}
    signs={}
    feat=[]
    outcomes=[]
    for task in TASK:
        tags=[tag for tag in TRAIN if TASKS[tag]==task]
        assert len(tags)==4
        elements={k:net.stored(k,m,"first")for k in tags}
        raw=np.concatenate([proxy.residuals(model_data(elements[k]),sim.observed(k))for k in tags])
        estimated=proxy.covariance(raw)
        settings[task]=estimated["precision"]
        for tag in tags:
            v=d.get(tag)
            first=elements[tag]
            second=net.stored(tag,m,"post")
            np.testing.assert_array_equal(first["blind"],second["index"][:,:,0])
            phi,*_=design(first,v,estimated)
            feat.append(phi)
            outcomes.append(targets(sim.truth(tag),second["index"]))
            signs[tag]=[sha(net.files(tag,m,part)[1])for part in ("first","post")]+[sha(sim.paths(tag)[1])]
    X,y=np.concatenate(feat),np.concatenate(outcomes)
    assert X.shape[:2]==(12288,7)
    coef,gap=ridge(X,y)
    f,r=files(m)
    save(f,coefficient=coef,**settings)
    write(r,dict(method=m,parents=6144,rows=len(X),columns=X.shape[2],source=source(),
          calibration=signs,fit=sha(f),linearity=gap))
    print(m,X.shape,gap,flush=True)


def choose(a,v,prec,coef):
    x,nominal,analytic,separation=design(a,v,dict(precision=prec))
    means=x@coef
    direct=means[:,:,0]
    info=means[:,:,1]
    active=direct+info
    assert abs(active-means[:,:,2]).max()<1.e-8
    goal=active.argmax(1)
    fixed=direct.argmax(1)
    q=np.stack([goal,fixed,np.zeros(len(goal),int),nominal.argmax(1),analytic.argmax(1),
                separation.argmax(1),proxy.FLIP[goal]],1)
    return dict(route=q,forecasts=means)


def plan(tag):
    assert tag in TEST
    actions={}
    settings={}
    v=d.get(tag)
    for m in METHODS:
        f,r=files(m)
        item=read(r)
        assert item["source"]==source()and item["fit"]==sha(f)
        fit=load(f)
        first=net.stored(tag,m,"first")
        result=choose(first,v,fit[TASKS[tag]],fit["coefficient"])
        same=(v["packet"][::2]==v["packet"][1::2]).all((1,2))
        for k,a in result.items():
            np.testing.assert_array_equal(a[::2][same],a[1::2][same])
            actions[m+"_"+k]=a
        settings[m]=dict(fit=sha(r),predictions=sha(net.files(tag,m,"first")[-1]))
    f,r=selections(tag)
    save(f,**actions)
    write(r,dict(output=sha(f),source=source(),settings=settings,tag=tag))
    print(tag,len(v["cmd"])//2,flush=True)


def lock_first():
    records={}
    for tag in TEST:
        f,r=selections(tag)
        q=read(r)
        assert q["output"]==sha(f) and q["source"]==source() and q["tag"]==tag
        for m in METHODS:
            assert q["settings"][m]==dict(fit=sha(files(m)[1]),predictions=sha(net.files(tag,m,"first")[-1]))
        records[tag]=sha(r)
    write(FIRST,dict(records=records,source=source(),task=ROUTES,training=list(TRAIN),new=list(TEST)))
    print("first",len(records),flush=True)


def lock_later():
    records={}
    index=read(FIRST)
    assert index["source"]==source()
    for tag in TEST:
        assert index["records"][tag]==sha(selections(tag)[1])
        for m in METHODS:
            f,r=net.files(tag,m,"post")
            a=read(r)
            assert a["data"]==sha(f)and a["receipt"]==net.stamp(tag,m,"post")
            records[r.name]=sha(r)
    write(LATER,dict(records=records,source=source(),modes=MODES,initial=sha(FIRST)))
    print("second",len(records),flush=True)


def fetch(tag,m):
    if tag==PILOT:
        before=load(Y/"validation"/(m+".npz"))
    else:
        f,r=selections(tag)
        assert read(FIRST)["records"][tag]==sha(r) and read(r)["output"]==sha(f)
        m0=load(f)
        before={k:m0[m+"_"+k]for k in ("route","forecasts")}
        assert read(LATER)["records"][net.files(tag,m,"post")[-1].name]==sha(net.files(tag,m,"post")[-1])
    return before,net.stored(tag,m,"first"),net.stored(tag,m,"post")


def test():
    v=d.get(PILOT)
    errors=[]
    rows=[]
    for m in METHODS:
        a=net.stored(PILOT,m,"first")
        b=net.stored(PILOT,m,"post")
        residual=proxy.residuals(model_data(a),sim.observed(PILOT))
        u=proxy.covariance(residual)
        x,*_=design(a,v,u)
        q=targets(sim.truth(PILOT),b["index"])
        c,gap=ridge(x,q)
        actions=choose(a,v,u["precision"],c)
        save(Y/"validation"/(m+".npz"),**actions)
        assert not (b["index"]==1).any()
        np.testing.assert_array_equal(a["blind"],b["index"][:,:,0])
        errors.append(gap)
        rows.append(dict(model=m,parents=len(x)//2,features=x.shape[-1],linearity=gap))
    write(Y/"report/recourse_pilot.json",dict(results=rows,source=source(),maximum=max(errors)))
    print(rows,flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage in ("fit","choose"):
        (calibrate if stage=="fit"else plan)(sys.argv[2])
    else:
        {"first":lock_first,"second":lock_later,"pilot":test}[stage]()
