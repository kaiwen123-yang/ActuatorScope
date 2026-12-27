"""Reopen only the Z reverse audit. Capture when the predicted and actual torque envelopes change."""
from base39 import *
import torch as t
import branch_predict39 as pr
import branch_truth39 as lab
from branch_predict39 import data,net,legacy,tensor,flatten,fit
from branch_data39 import K,PHASE,CUTS,TEST,TIER,u
from alias_labels39 import sim
from jobs39 import job,run

ROOT=OUT/"peak"
for folder in ("pred","label","report"):
    (ROOT/folder).mkdir(exist_ok=True,parents=True)
MODES=("inside","outside","nodiff","static","pair","gru")
C=PHASE.index("reverse")
assert C==2
PARENT=OUT/"state/brancheval.report.json"
LOCK=ROOT/"locked.json"
BANDS=("peak","base_peak","raised","first","free","shared","slack","delayed","winner",
       "same","active","split")
FIXED=[Path(q.__file__)for q in (pr,lab,data,net,legacy)]


def relation(y):
    # Raw y in shape [arm,candidate,world,20,channels].
    assert y.ndim==5 and y.shape[1]==17 and y.shape[3]==20
    grid=y[...,9]
    cmd=y[...,0]
    issued=(cmd!=cmd[:,:1])
    different=issued.cumsum(-1)>0
    maximum=grid.max(-1)
    split=t.where(different,1.,0.).argmax(-1)
    active=different.any(-1)
    following=grid.masked_fill(~different,0.).amax(-1)
    before=grid.masked_fill(different,0.).amax(-1)
    delta=(grid-grid[:,:1]).abs().masked_fill(different,0.).amax(-1)
    end=maximum.indices
    front=(end<split)&active
    peak=maximum.values
    base=peak[:,:1].expand_as(peak)
    return t.stack((peak,base,peak-base,grid[...,0],following,before,following-base,
                  end.float(),front.float(),delta,active.float(),split.float()),-1)


def source():
    return {**pr.source(),**lab.source(),**signed(__file__)}


def files(tag,m):
    return ROOT/"pred"/(tag+"_"+m+".npz"),ROOT/"pred"/(tag+"_"+m+".json")


def truthfiles(tag):
    return ROOT/"label"/(tag+".npz"),ROOT/"label"/(tag+".json")


@t.inference_mode()
def predict(tag,m,s):
    actor=pr.get_model(m,s)
    values=data.features(tag,s)
    x=tuple(flatten(a)for a in net.columns(values))
    trace=fit.tape(data.get(tag))
    menu=tensor(legacy.labels.menu())
    chunks=[]
    for j in range(0,len(trace),192):
        v=tuple(tensor(q[j:j+192])for q in x)
        path=tensor(trace[j:j+192])
        plans=menu[None].expand(len(path),-1,-1).contiguous()
        if m=="pair":
            _,_,_,_,w,seq,_,cost,_=actor(v,plans)
        else:
            state,seq,_,cost,_=actor(v,path,plans)
            w=state[2]
        chunks.append(dict(links=relation(seq).cpu().numpy(),mass=w.cpu().numpy(),price=cost.cpu().numpy()))
    observed={k:legacy.rearrange(np.concatenate([a[k]for a in chunks]))[C]for k in chunks[0]}
    stored=pr.fetch(tag,m,s)
    np.testing.assert_array_equal(observed["price"],stored["expected"][C])
    np.testing.assert_array_equal(observed["mass"],stored["weights"][C])
    largest=float(observed["links"][...,9].max())
    return observed,largest


def stage(tag,m):
    pr.setup()
    ids=u.assign(tag)
    x={}
    maxgap=0.
    for s in SEEDS:
        signals,gap=predict(tag,m,s)
        maxgap=max(maxgap,gap)
        mask=ids==s
        for name,val in signals.items():
            if name not in x:
                x[name]=np.empty_like(val)
            x[name][mask]=val[mask]
    f,q=files(tag,m)
    save(f,**x)
    write(q,dict(tag=tag,method=m,source=source(),data=sha(f),parent=sha(PARENT),
                 prefix=maxgap,columns=BANDS))
    print(tag,m,maxgap,flush=True)


def plant(tag):
    a,tick=CUTS[C]
    assert tick==168
    v,h=data.get(tag),data.get(tag,True)
    ref=v["ref"].astype("d")
    past=h["past"][:,a,:tick]
    args=(K[tag],h["params"],tick,h["state"][:,a,1],v["cmd"][:,a,tick-1],
        v["packet"][:,a,tick-1],ref,h["noise"],lab.menu())
    y=lab.actual(*args,sub=4)
    fine=lab.actual(*args,sub=8)
    cost=sim.costs(y,ref,past)
    check=sim.costs(fine,ref,past)
    np.testing.assert_array_equal(cost,lab.fetch(tag)["cost"][C])
    signals=relation(t.from_numpy(y[:,:,None])).numpy().squeeze(2)
    f,q=truthfiles(tag)
    save(f,positive=h["extra"]>0.,price=cost,fine=check,links=signals)
    write(q,dict(tag=tag,source=source(),data=sha(f),parent=sha(PARENT),columns=BANDS,
           gap=float(abs(check-cost).max())))
    print(tag,float(abs(check-cost).max()),flush=True)


def seal():
    entries={}
    for tag in TEST:
        for f,r in (truthfiles(tag),*(files(tag,m)for m in MODES)):
            q=read(r)
            assert q["data"]==sha(f)and q["parent"]==sha(PARENT)and q["source"]==source()
            entries[r.name]=sha(r)
    assert len(entries)==8*(1+len(MODES))
    write(LOCK,dict(overlays=entries,parent=sha(PARENT),source=source()))


def get(tag,m):
    ledger=read(LOCK)
    f,r=files(tag,m)if m else truthfiles(tag)
    assert ledger["source"]==source()and ledger["overlays"][r.name]==sha(r)
    assert read(r)["data"]==sha(f)
    return load(f)


def graph():
    done=[]
    for k in TEST:
        done.append(k)
        yield job(k,["peak_data39.py","plant",k],truthfiles(k),sources=FIXED,inputs=[PARENT,lab.files(k)[1]])
        for m in MODES:
            done.append(k+"_"+m)
            yield job(k+"_"+m,["peak_data39.py","estimate",k,m],files(k,m),pool="gpu",
                     sources=FIXED,inputs=[PARENT,pr.LOCK,fit.LOCK])
    yield job("seal",["peak_data39.py","seal"],[LOCK],deps=done,sources=FIXED,inputs=[PARENT])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        run("peakdata",graph(),dict(cpu=4,gpu=4),reserve=18000,check="--check"in sys.argv)
    elif cmd=="estimate":
        stage(*sys.argv[2:])
    elif cmd=="plant":
        plant(sys.argv[2])
    else:
        assert cmd=="seal"
        seal()
