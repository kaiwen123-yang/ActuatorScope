"""Two actual decision cuts from the existing paired U training histories. Labels only."""
from base39 import *
from core38 import SPEC
import program_data38 as u
from program_data38 import TRAIN, PILOT, VALID
import laws37 as laws

ROOT = OUT/"teacher"
ROOT.mkdir(exist_ok=True)
TAGS=(PILOT,VALID,*TRAIN)


def files(tag):
    p=ROOT/(tag+".npz")
    return [p,p.with_suffix(".json")]


def curve(rng,n,h):
    q=rng.uniform(-1.,1.,(n,3,4))
    q/=np.max(abs(q),axis=2,keepdims=True)
    q*=rng.uniform(.003,.0294,(n,3,1))
    a=np.arange(9)*3./8.
    ramps=np.maximum(0.,1.-abs(np.arange(4)[:,None]-a[None]))
    out=np.zeros((n,7,h),"f")
    out[:,1::2,1:10]=q@ramps
    out[:,2::2]=-out[:,1::2]
    return np.repeat(out,2,axis=0)


def actions(tag):
    seed,n=SPEC[tag][:2]
    rng=np.random.default_rng([39042,seed])
    a=curve(rng,n,20)
    selected=np.repeat(rng.integers(0,7,n),2)
    b=a[np.arange(n*2),selected,8:]
    c=np.clip(b[:,None]+curve(rng,n,12),-.0294,.0294).astype("f")
    assert (a[...,0]==0.).all() and (c[...,0]==b[:,0,None]).all()
    assert np.array_equal(c[:,0],b) and (abs(c)<=.029401).all()
    return a,selected,c


def walk(kind,z,start,state,ref,noise,offset,cut=None):
    x,old,obs=state
    k=offset.shape[1]
    n=len(x)
    expand=lambda q:np.repeat(q,k,0)
    param,x,old,obs=map(expand,(z,x,old,obs))
    values=[]
    second=None
    for j in range(offset.shape[2]):
        a,_=laws.reference_action(laws.CONTINUE,obs,expand(ref[:,j]).astype("d"),
                                   0.,old,offset[:,:,j].ravel())
        assert abs(a).max()<.1500001 and abs(a-old).max()<.0470001
        x,y,g,_=u.simulate(kind,param,a[:,None],x,old,start+j,4,True)
        obs=u.basic.ref.receive(y[:,0],expand(noise[:,j]))
        old=a
        row=np.column_stack((a,y[:,0,:6],g[:,0,:4],obs)).reshape(n,k,14)
        values.append(row)
        if j==7 and cut is not None:
            idx=np.arange(n)*k+cut
            second=x[idx],old[idx],obs[idx]
    return np.stack(values,2),second


def create(tag):
    v,g=u.data(tag),u.data(tag,True)
    z,cmd,plans,ref,noise,*_=u.basic.design(tag)
    seed,n,L,case=SPEC[tag]
    a,idx,c=actions(tag)
    group=[]
    for j,kind in enumerate(u.KINDS[:2]):
        dev=u.devices(tag,z,kind)
        x,y,_,st=u.simulate(kind,dev,cmd,states=True)
        packet=u.basic.ref.receive(y,noise[:,:L])
        rows=(np.arange(n)[:,None]*4+2*j+np.arange(2)).ravel()
        np.testing.assert_array_equal(cmd,v["cmd"][rows])
        np.testing.assert_array_equal(ref,v["ref"][rows])
        np.testing.assert_array_equal(packet,v["packet"][rows])
        teacher=u.teacher_coordinates(dev,st,np.arange(51,L,4))
        for key,b in zip(("target","classes","program"),teacher,strict=True):
            np.testing.assert_array_equal(g[key][rows],b)
        first,carry=walk(kind,dev,L,(x,cmd[:,-1],packet[:,-1]),ref,noise[:,L:],a,idx)
        nextcut,_=walk(kind,dev,L+8,carry,ref[:,8:],noise[:,L+8:],c)
        applied=first[np.arange(2*n),idx]
        np.testing.assert_array_equal(nextcut[:,0],applied[:,8:])
        for b in [first,nextcut]:
            np.testing.assert_array_equal(b[:,:,0],np.broadcast_to(b[:,:1,0],b[:,:,0].shape))
            assert np.all(b[...,7]>=abs(b[...,6])) and np.all(b[...,9]>=abs(b[...,5]))
            assert np.all(b[...,[8,10]]>=0.)
        assert np.allclose(c[:,0],a[np.arange(2*n),idx,8:],rtol=0,atol=0)
        group.append(dict(a=a,b=c,initial=first[:,:, :,1:11].astype("f"),
                          follow=nextcut[:,:,:,1:11].astype("f"),selected=idx.astype("i"),
                          command=applied[:,:8,0].copy(),packet=applied[:,:8,11:].copy()))
    items={k:u.interleave([r[k]for r in group]) for k in group[0]}
    for k in ("a","b","selected"):
        np.testing.assert_array_equal(items[k],np.repeat(items[k][::4],4,axis=0))
    f,receipt=files(tag)
    save(f,**items)
    assert {k:digest(a)for k,a in load(f).items()}=={k:digest(a)for k,a in items.items()}
    write(receipt,dict(spec=SPEC[tag],seed=seed,parents=n,branches=n*4*14,bytes=f.stat().st_size,
           digest=sha(f),old=sha(u.filenames(tag)[2]),source={**u.signature(),**signed(laws.__file__,__file__)}))
    print(tag,n,L,case,f.stat().st_size,flush=True)


def branch(tag):
    assert tag in TAGS
    f,r=files(tag)
    x=read(r)
    assert x["digest"]==sha(f) and x["old"]==sha(u.filenames(tag)[2])
    assert x["source"]=={**u.signature(),**signed(laws.__file__,__file__)}
    return load(f)


def lock():
    record={}
    for tag in TAGS:
        p,r=files(tag)
        x=read(r)
        assert sha(p)==x["digest"] and x["old"]==sha(u.filenames(tag)[2])
        record[tag]=dict(file=sha(r),parents=x["parents"],bytes=x["bytes"],branches=x["branches"])
    assert sum(record[k]["parents"]for k in TRAIN)==32768
    write(ROOT/"locked.json",record)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        from jobs39 import job,run
        work=[job(tag,["teacher39.py",tag],files(tag),deps=[] if tag==PILOT else [PILOT]) for tag in TAGS]
        work.append(job("lock",["teacher39.py","lock"],[ROOT/"locked.json"],deps=TAGS))
        run("teacher",work,dict(cpu=10,gpu=1),check="--check"in sys.argv)
    elif mode=="lock":
        lock()
    else:
        assert mode in TAGS
        create(mode)
