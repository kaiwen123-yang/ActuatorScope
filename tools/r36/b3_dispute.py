"""Audit the first disagreement. All hybrid command tapes and hidden mechanisms below are retrospective.
They are kept out of the control interface. Both branches have exactly the same past at the cut."""
from common import *
import b3_filter as live,b3_roll as flow,b3_geometry as geom,b2_plant as b,b2_fork as f,b2_valuebase as v
from concurrent.futures import ProcessPoolExecutor
import sys
DIR=b.HOME/"dispute"
DIR.mkdir(exist_ok=True)
def contrast(z,cmd,end,d):
    # Keep the actual structural atom of the drift mode and its coupled gain/damping unchanged.
    rate,lo,hi,rank,detail,before=geom.geometry(d,z,cmd,end,4)
    structural=(rate==0)==(z[:,13:14]==0)
    valid=structural&(lo<=hi+1.e-11)
    check(valid.any(1).all(),"retained true mechanism")
    scale=1.+.32*rate
    # Move just inside a non-degenerate feasible interval. Collapse a point section onto its equality.
    floor=lo*.99999+hi*.00001
    ceil=hi*.99999+lo*.00001
    least=np.where(valid,floor*scale,np.inf).argmin(1)
    most=np.where(valid,ceil*scale,-np.inf).argmax(1)
    ix=np.arange(len(z))
    out=[]
    for value,which in ((floor,least),(ceil,most)):
        q=z.copy()
        q[:,2]=np.clip(2*(value[ix,which]-1.),-1.,1.)
        q[:,13]=rate[ix,which]
        same=geom.geometry(d,q,cmd,end,4)[-1]
        np.testing.assert_allclose(same,before,atol=1.e-9,rtol=1.e-10)
        out.append(q)
    return rank,*out
def compare(a,b):
    return (a-b)[...,v.IDX]
def decision(delta):
    return (delta[...,0]<-1.e-7)&(delta[...,1:]<=1.e-10).all(-1)
def block(job):
    tag,i,method=job
    target=DIR/f"{tag}_{method}_{i:05d}.npz"
    key=live.name(method,"avg",8,0,0)
    left=flow.path(tag,"avg",12,i)
    right=live.path(tag,i,key)
    signature=np.array([sha(left),sha(right),sha(Path(__file__)),sha(Path(geom.__file__))])
    if target.exists():
        with np.load(target) as result:np.testing.assert_array_equal(result["sig"],signature)
        return
    with np.load(left)as y,np.load(right)as net:
        np.testing.assert_array_equal(y["sig"],flow.sig(tag,i,"avg",12))
        np.testing.assert_array_equal(net["sig"],live.sig(tag,i,key,method,live.seedset(0)))
        a=y["moves"];q=net["moves"]
        changed=a!=q
        ix=np.flatnonzero(changed.any(1));k=changed[ix].argmax(1)
        if not len(ix):
            np.testing.assert_allclose(compare(y["truth"],net["truth"]),0.,atol=1.e-7)
            save(target,sig=signature,which=ix,tick=k,rank=k,fit=k,rank2=k.astype(float),
                 **{h:np.empty((0,9))for h in ("before","after","full","first","future","high","low","estimated","replace_pair","replace_rest")})
            return
        early=np.arange(60)[None,:]<36+2*k[:,None]
        np.testing.assert_array_equal(y["packets"][ix][early],net["packets"][ix][early])
        np.testing.assert_allclose(y["z"][ix,k],net["z"][ix,k],atol=.00001,rtol=.0001)
        # Point reconstruction just before the first divergent control.
        loc=y["z"][ix,k].astype(float)
        plan=a[ix].copy();peer=q[ix].copy()
        actual=y["truth"][ix];learned=net["truth"][ix]
        rank2=net["distribution"][ix,k,4]
        pred=net["price"][ix,k,peer[np.arange(len(ix)),k],:9]-net["price"][ix,k,plan[np.arange(len(ix)),k],:9]
        old=y["price"][ix,k,peer[np.arange(len(ix)),k],:9]-y["price"][ix,k,plan[np.arange(len(ix)),k],:9]
        np.testing.assert_allclose(compare(y["truth"],net["truth"])[~changed.any(1)],0,atol=1e-7)
    d,z,c,sd,eps,step,_=f.inputs(tag,i)
    d,z,c,step=d[ix],z[ix],c[ix],step[ix].astype("f")
    first=plan.copy()
    first[np.arange(len(ix)),k]=peer[np.arange(len(ix)),k]
    menu=np.stack([plan,peer,first],axis=1)
    offset=(np.array([0.,-1.,1.,-2.,2.])[menu]*step[:,None,None]).repeat(2,axis=2)
    end=360+20*k
    command=c.copy()
    command[:,36:]+=offset[:,0]
    rank,minimum,maximum=contrast(z,command,end,d)
    predicted=geom.geometry(d,loc,command,end,2)[3]
    new=loc.copy();new[:,[2,13]]=z[:,[2,13]]
    reverse=z.copy();reverse[:,[2,13]]=loc[:,[2,13]]
    def price(world):
        return b.run(d,world,c,offset,sub=4)[2]
    truth=price(z)
    np.testing.assert_allclose(truth[:,0],actual,rtol=1.e-8,atol=1.e-7)
    np.testing.assert_allclose(truth[:,1],learned,rtol=1.e-8,atol=1.e-7)
    delta=lambda cost:compare(cost[:,1],cost[:,0])
    save(target,sig=signature,which=ix+i*6,tick=k,rank=rank,fit=predicted,before=old,after=pred,
         full=delta(truth),first=compare(truth[:,2],truth[:,0]),future=compare(truth[:,1],truth[:,2]),
         high=delta(price(maximum)),low=delta(price(minimum)),estimated=delta(price(loc)),
         replace_pair=delta(price(new)),replace_rest=delta(price(reverse)),rank2=rank2)
def summary(tag,method):
    n=b.SPLITS[tag][1]
    data=[]
    for i in range(0,n,32):
        with np.load(DIR/f"{tag}_{method}_{i:05d}.npz")as q:data.append({k:q[k]for k in q if k!="sig"})
    v={k:np.concatenate([z[k]for z in data])for k in data[0]}
    y=v["full"]
    np.testing.assert_allclose(v['first']+v['future'],y,atol=1.e-10)
    flag=lambda z:np.where(z>1.e-7,1,np.where(z< -1.e-7,-1,0))
    early=flag(v["first"][:,0]);late=flag(y[:,0])
    flip=flag(v["low"][:,0])*flag(v["high"][:,0])<0
    switch=decision(v["high"])!=decision(v["low"])
    opposed=(decision(v["high"])&decision(-v["low"]))|(decision(-v["high"])&decision(v["low"]))
    def tally(mask):
        values=y[mask]
        return dict(count=int(mask.sum()),better=int((values[:,0]<-1.e-7).sum()),
             worse=int((values[:,0]>1.e-7).sum()),any_higher=int((values[:,1:]>1.e-10).any(1).sum()),
             win=int(decision(values).sum()),loss=int(decision(-values).sum()),
             total=(values.sum(0)/(n*6)).tolist(),direct=(v["first"][mask].sum(0)/(n*6)).tolist(),
             carry=(v["future"][mask].sum(0)/(n*6)).tolist(),different_sign=int((early[mask]*late[mask]<0).sum()),
             pair_flip=int(flip[mask].sum()),pareto_change=int(switch[mask].sum()),opposed=int(opposed[mask].sum()))
    make={"overall":v["tick"]>=0,"first4":v["tick"]<4,"hidden_two":v["rank"]==2,"no_hidden":v["rank"]==0,
          "missed":(v["rank"]==2)&(v["fit"]==0),"predicted_miss":(v["rank2"]>=.5)&(v["fit"]==0),
          "no_estimated":v["fit"]==0,"predicted_two":v["rank2"]>=.5,"positive_forecast":decision(v["after"])}
    make.update({f"class_{j}":v["which"]%6==j for j in range(6)})
    table={k:tally(a)for k,a in make.items()}
    tape={}
    for k in ("estimated","replace_pair","replace_rest","low","high","before","after"):
        obs=v[k]
        tape[k]=dict(mae=np.abs(obs-y).mean(0).tolist(),reversal=int((flag(obs[:,0])*late<0).sum()),
                     net_dominance=int(decision(obs).sum()),real_dominance=int((decision(obs)&decision(y)).sum()))
    report(f"b3_disputes_{tag}_{method}",root=b.SPLITS[tag][0],n=n,policy=method,table=table,tests=tape,
           source=[sha(Path(__file__)),*live.source()])
    for k in ("overall","hidden_two","no_hidden","missed","predicted_miss"):
        x=table[k];print(tag,method,k,x["count"],x["win"],x["loss"],x["pair_flip"],x["pareto_change"],x["opposed"],
                        np.round([x[j][0]for j in ("direct","carry","total")],6),flush=True)
if __name__=="__main__":
    verify();b.function();geom.kernel()
    tag=sys.argv[1]
    check(tag in ("dev","cal"),"development simulation")
    for name in sys.argv[2:]:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14)))as pool:
            list(pool.map(block,[(tag,i,name)for i in range(0,b.SPLITS[tag][1],32)]))
        summary(tag,name)
