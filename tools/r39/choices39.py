"""R39 frozen comparison. The forecast worker can open visible histories, never teacher trajectories."""
from base39 import *
import torch as t
import memory_control38 as ctrl
import memory_data38 as sample
import same_prefix38 as same
from program_control38 import p, subset, legal
import direction38 as search

P = OUT/"choice"
P.mkdir(exist_ok=True)
METHODS = ("memory","direct","reset","anchor","nodiff","neural","average","U_drive","U_worlds","hot")
TAGS = sample.LOOP
KINDS = sample.KINDS
CELLS = [(tag,k) for tag in TAGS for k in KINDS]


def origin(m):
    return "memory" if m=="average" else m


def weight_names(m):
    if m=="hot":
        return p.signature("hot",0)
    return {str(s):ctrl.pred.digest(origin(m),s)for s in SEEDS}


def fetch(m):
    if m=="hot":
        return {0:p.make("hot",0)}
    return {s:ctrl.pred.load_model(origin(m),s)for s in SEEDS}


def collapse(snap):
    p0,z,h=snap.state
    snap.state=(t.ones_like(p0[:,:1]),(p0[:,:,None]*z).sum(1,keepdim=True),h)


def invariant(y):
    assert t.isfinite(y).all()
    # Prefix equality against every other candidate, within one hypothesis.
    x=y.permute(0,2,1,3,4).flatten(0,1)
    for i in range(x.size(1)-1):
        left=x[:,i:i+1]
        right=x[:,i+1:]
        match=(left[...,0]==right[...,0]).to(t.int32).cumprod(-1).bool()
        assert match[...,0].all()
        assert ((left==right).all(-1)|~match).all()


def plan(snap,m,ref,active,check=False):
    target=p.tensor(ref)
    before=p.tensor(active)
    basis=search.basis(target.size(1),1,before)
    first=search.first(before,basis,1)
    if m=="neural":
        args=same.controls("M",m,snap)
        shared,cache=same.propagate(*args,target,first,verify=check)
        w=target.new_ones(len(target),1)
    else:
        shared,w=snap.query(target,first)
    result=[]
    for policy in ("stencil","mean_dir"):
        extra=search.second(policy,shared,w,target,before,basis,1)
        if m=="neural":
            other,_=same.propagate(*args,target,extra,cache,check)
        else:
            other,ww=snap.query(target,extra)
            assert t.equal(ww,w)
        path=t.cat([shared,other],1)
        candidates=t.cat([first,extra],1)
        assert path.shape[:2]==candidates.shape[:2] and t.isfinite(path).all()
        assert (candidates[:,:,0]==before[:,:1]).all() and candidates.abs().max()<=.029401
        assert (path[:,:,:,0]==path[:,:1,:,0]).all()
        if check:
            invariant(path)
        # Reproduce the exact old price/precision. Ranking uses the same fixed law.
        score=p.old.summary(path,target)
        diff=score-score[:,:1]
        diff[...,0]*=-1.
        delta=(diff*w[:,None,:,None]).sum(2)
        if path.size(-1)==11:
            grid,_=snap.grid(path,w)
            delta=t.cat((delta,(grid*w[:,None,:,None]).sum(2)),-1)
        # Also report how often the origin-based auxiliary metric changes the direction.
        q=path[...,4]
        geo=1000.*q.square().mean(-1).sqrt()
        geo=((geo[:,:1]-geo)*w[:,None]).sum(2)
        assert (delta[:,0]==0.).all() and (delta[:,1]==0.).all()
        assert t.isfinite(delta).all() and t.isfinite(geo).all()
        result.append(dict(plans=candidates.cpu().numpy(),delta=delta.cpu().numpy(),origin=geo.cpu().numpy()))
    return {k:np.stack([x[k]for x in result],1)for k in result[0]}


@t.inference_mode()
def prediction(m,nets,tag,v,check=False):
    n=len(v["cmd"])
    assigned=sample.assign(tag)[:n]
    result={}
    for s,net in nets.items():
        ix=np.arange(n) if not s else np.flatnonzero(assigned==s)
        if not len(ix):
            continue
        a=subset(v,ix)
        snap=ctrl.Online(origin(m),net)
        snap.consume(legal(a))
        if m=="average":
            collapse(snap)
        r=plan(snap,m,a["ref"][:,:20],np.zeros((len(ix),20),"f"),check)
        for k,x in r.items():
            if k not in result:
                result[k]=np.empty((n,*x.shape[1:]),x.dtype)
            result[k][ix]=x
    if tag=="mm_loop_late":
        for x in result.values():
            np.testing.assert_array_equal(x[::2],x[1::2])
    return result


def path(m,tag,kind):
    return P/f"{m}_{tag}_{kind}.npz"


def files(m):
    return [path(m,*cell) for cell in CELLS]+[P/(m+".json")]


def forecast(m):
    ctrl.pred.setup()
    nets=fetch(m)
    records={}
    for tag in TAGS:
        v=sample.data(tag)
        for i,k in enumerate(KINDS):
            a=prediction(m,nets,tag,ctrl.pred.profile(v,i))
            f=path(m,tag,k)
            save(f,**a)
            records[f.name]=sha(f)
            print(m,tag,k,flush=True)
    write(files(m)[-1],dict(records=records,weights=weight_names(m),
        source={**ctrl.source(),**signed(__file__,same.__file__)},
        inputs={tag:sha(sample.paths(tag)[0])for tag in TAGS}))


def lock():
    records={}
    for m in METHODS:
        f=files(m)[-1]
        r=read(f)
        assert r["weights"]==weight_names(m)
        assert r["records"]=={x.name:sha(x)for x in files(m)[:-1]}
        records[m]=sha(f)
    write(P/"locked.json",dict(methods=records,parents=2048,menus=2,cells=16))


def pilot():
    ctrl.pred.setup()
    tag=TAGS[2]
    v=subset(ctrl.pred.profile(sample.data(tag),2),slice(0,24))
    for m in METHODS:
        got=prediction(m,fetch(m),tag,v,True)
        if m==METHODS[0]:
            common=got["plans"][:,0]
        np.testing.assert_array_equal(common,got["plans"][:,0])
        print(m,got["delta"].shape,flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="lock":
        lock()
    elif mode in METHODS:
        forecast(mode)
    else:
        raise ValueError(mode)
