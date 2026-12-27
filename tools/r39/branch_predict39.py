"""Blind decisions on new parents. Uses scheduled actions and observed histories only."""
from base39 import *
import torch as t
import branch39 as net
import branch_data39 as data
import branch_train39 as fit
import alias_model39 as old
import alias_predict39 as legacy
import replay_path39 as align
from branch_data39 import ROOT,TEST,PILOT
from alias_train39 import flatten
from latent_predict38 import setup,tensor

OPTIONS=(*net.METHODS,"pair","aligned","original")
assert len(OPTIONS)==15
LOCK=ROOT/"pred/predictions.json"


def source():
    return {**fit.source(),**data.source(),**signed(__file__,align.__file__,legacy.__file__)}


def paths(method,seed):
    return [ROOT/"pred"/f"{method}_{seed}_{tag}.npz"for tag in TEST]+[ROOT/"pred"/f"{method}_{seed}.json"]


def get_model(m,s,pilot=False):
    if m in net.METHODS:
        if pilot:
            t.manual_seed(s)
            return net.Branch(m).cuda().eval()
        assert read(fit.LOCK)["weights"][f"{m}_{s}"]==sha(net.files(m,s)[-1])
        return net.fetch(m,s)
    if m=="original":
        return None
    assert m in ("pair","aligned")
    return old.fetch("pair"if m=="pair"else "temporal",s)


def forward(actor,m,x,tape,actions):
    z=x[0]
    if m in net.METHODS:
        state,seq,point,cost,delta=actor(x,tape,actions)
        coordinates,h,w,p,logits,rho,fast=state
    elif m=="pair":
        p,logits,rho,fast,w,seq,point,cost,delta=actor(x,actions)
    elif m=="aligned":
        p,logits,rho,fast,feat=actor.revise(x)
        a=align.run(actor,(z,feat,x[3],x[4],x[5]),actions,"actual")[0]
        w=t.ones_like(p[:,:1])
        seq=a[:,:,None]
        cost,delta=old.point_cost(seq,x[5],w)
    else:
        a,cost,delta=old.frozen(x,actions)
        w=t.ones_like(x[3][:,None])
        seq=a[:,:,None]
        fast=z[:,:8]
    assert t.isfinite(seq).all()
    assert t.equal(seq[:,0],seq[:,1])
    assert t.equal(seq[:,:1,:,0].expand(-1,17,-1,-1),seq[:,:,:,0])
    selected,admitted=legacy.select(delta)
    out=dict(motion=seq[...,4:7],weights=w,expected=cost,eligible=admitted,picked=selected,
        q=fast[:,2],external=z[:,23]if m=="original"else p[:,0]*rho)
    if m!="original":
        out.update(prob=p[:,0],amplitude=rho)
    return out


@t.inference_mode()
def compute(tag,actor,m,seed,check=False):
    v=data.get(tag)
    a=data.features(tag,seed)
    assert set(a)==set(net.PS)and set(v)=={"ref","cmd","packet"}
    x=tuple(flatten(w)for w in net.columns(a))
    receipts=fit.tape(v)
    size=len(receipts)
    assert size%6==0 and all(len(y)==size for y in x)
    menu=tensor(legacy.labels.menu())
    chunks=[]
    for j in range(0,size,192):
        values=tuple(tensor(y[j:j+192])for y in x)
        trace=tensor(receipts[j:j+192])
        plans=menu[None].expand(len(trace),-1,-1).contiguous()
        result=forward(actor,m,values,trace,plans)
        if check and j==0 and m in net.METHODS:
            state=actor.stacked(values,trace)
            initial=tuple(net.take(w,True)for w in values)
            # The first observation and its forecast cannot read a later intervention.
            changed=forward(actor,m,values,-trace,plans)
            for name,row in result.items():
                assert t.equal(net.take(row,True),net.take(changed[name],True))
            # Direct, single-history calls never require an adjacent opposing mechanism.
            unpacked=actor.infer(initial)
            diffs=[]
            for z,y in zip(state,unpacked,strict=True):
                gap=float(abs(net.take(z,True)-y).max())
                diffs.append(gap)
            assert max(diffs)<.0002,diffs
            print("individual",m,max(diffs),flush=True)
        chunks.append({k:y.cpu().numpy()for k,y in result.items()})
    out={k:legacy.rearrange(np.concatenate([c[k]for c in chunks]))for k in chunks[0]}
    assert out["motion"].shape[:3]==(3,size//3,17)and out["motion"].shape[-2:]==(20,3)
    equal=np.stack([(v["packet"][::2,arm,:end]==v["packet"][1::2,arm,:end]).all((1,2))
                  for arm,end in data.CUTS])
    for k,y in out.items():
        np.testing.assert_array_equal(y[:,::2][equal],y[:,1::2][equal])
    # Store each distinct pair only once per cut. Equality was verified on the entire output, not inferred.
    keep=np.ones(out["picked"].shape,bool)
    keep[:,1::2]=~equal
    owners=np.cumsum(keep.ravel())-1
    raw={k:y[keep]for k,y in out.items()}
    pack=dict(inverse=owners.reshape(keep.shape).astype("i"),**raw)
    for key,field in expand(pack).items():
        np.testing.assert_array_equal(field,out[key])
    return pack


def expand(a):
    return {k:y[a["inverse"]]for k,y in a.items()if k!="inverse"}


def run(m,s):
    setup()
    assert m in OPTIONS and s in SEEDS
    before=sha(fit.LOCK)
    actor=get_model(m,s)
    files=paths(m,s)
    ledger={}
    for tag,f in zip(TEST,files[:-1],strict=True):
        x=compute(tag,actor,m,s)
        save(f,**x)
        ledger[tag]=sha(f)
        print(m,s,tag,len(x["picked"]),flush=True)
    assert before==sha(fit.LOCK)
    write(files[-1],dict(files=ledger,model=m,seed=s,train=before,data=sha(data.FEATURES),source=source()))


def freeze():
    receipts={}
    for m in OPTIONS:
        for s in SEEDS:
            *items,record=paths(m,s)
            src=read(record)
            assert src["source"]==source() and src["train"]==sha(fit.LOCK)
            assert src["data"]==sha(data.FEATURES)
            for k,f in zip(TEST,items,strict=True):
                assert src["files"][k]==sha(f)
            receipts[record.name]=sha(record)
    assert len(receipts)==45
    write(LOCK,dict(models=OPTIONS,records=receipts,source=source(),features=sha(data.FEATURES),train=sha(fit.LOCK)))
    print("locked",len(receipts),flush=True)


def fetch(tag,m,s):
    if tag==PILOT:
        assert s==6101
        return expand(load(ROOT/"pilot"/f"v_{m}.npz"))
    *files,q=paths(m,s)
    assert read(LOCK)["records"][q.name]==sha(q)
    f=files[TEST.index(tag)]
    assert read(q)["files"][tag]==sha(f)
    return expand(load(f))


def pilot():
    setup()
    summary=[]
    for m in OPTIONS:
        x=compute(PILOT,get_model(m,6101,True),m,6101,check=True)
        f=ROOT/"pilot"/f"v_{m}.npz"
        save(f,**x)
        summary.append(dict(model=m,outputs=len(x["picked"]),profiles=int(x["inverse"].size),hash=sha(f)))
        print(m,len(x["picked"]),flush=True)
    write(ROOT/"report/branch_forecast_pilot.json",dict(results=summary,source=source()))


if __name__=="__main__":
    if sys.argv[1]=="lock":
        freeze()
    elif sys.argv[1]=="pilot":
        pilot()
    else:
        run(sys.argv[1],int(sys.argv[2]))
