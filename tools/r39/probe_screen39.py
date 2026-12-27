"""Prospective first-prefix decision. Only hist, schedules and task references are visible."""
from base39 import *
import torch as t
from scipy.special import ndtr
import probe_data39 as lab
from probe_data39 import ROOT, TAGS, KIND, UNIT, SIGMA
import forecast39 as fc
import online39 as ctrl
from online39 import core, laws, search
from program_predict38 import profile,tensor

SCREEN=ROOT/"design"
SCREEN.mkdir(exist_ok=True)
RULES=("natural","active","reverse","separation","direct","plus3","minus3","plus9","minus9")


def menu(n,like):
    before=like.new_zeros(n,16)
    b=search.basis(16,1,before)
    a=search.first(before,b,1)
    more=search.second("stencil",None,None,None,before,b,1)
    return t.cat((a,more),1)


def info(utility,means):
    assert utility.shape[1:]==(5,2,17) and means.shape[1:]==(5,2,4,3)
    diff=means[:,:,1]-means[:,:,0]
    std=np.sqrt(SIGMA**2+UNIT**2/12.)
    snr=np.linalg.norm((diff/std).reshape(len(diff),5,-1),axis=-1)
    q=ndtr(.5*snr)
    a=q[...,None]
    f,g=utility[:,:,0],utility[:,:,1]
    none=(.5*(f+g)).max(2)
    bin1=.5*((a*f+(1.-a)*g).max(2)+((1.-a)*f+a*g).max(2))
    full=.5*(f.max(2)+g.max(2))
    assert (bin1>=none-1.e-9).all() and (bin1<=full+1.e-9).all()
    increase=bin1-none
    eligible=(bin1>bin1[:,:1]+.01)&(increase>increase[:,:1]+.01)
    eligible[:,0]=True
    best=np.where(eligible,bin1,-np.inf).argmax(1)
    reverse=np.array([0,2,1,4,3])[best]
    chosen=np.zeros((len(best),len(RULES)),int)
    chosen[:,1:5]=np.stack([best,reverse,snr.argmax(1),none.argmax(1)],1)
    chosen[:,5:]=np.arange(1,5)
    return dict(chosen=chosen,none=none,bit=bin1,full=full,proxy=q,snr=snr)


def legal(v):
    assert set(v)=={"cmd","packet","ref","plans","fit_param","fit_normalized","fit_score","fit_residual"}
    return {k:x for k,x in v.items()if k not in ("plans","ref")}


@t.inference_mode()
def screen(model,v):
    n=len(v["cmd"])
    raw,prev,obs=fc.initial("joint",model,legal(v))
    base=fc.center(raw)[1]
    pair=base.expand(-1,2,-1).clone()
    pair[:,1,8]=t.where(base[:,0,8]>=.011,.0059,.01725)
    plans=tensor(v["plans"])
    reference=tensor(v["ref"])
    pre=core.servo39.dyn.solve(pair,prev,plans)
    # Propagate the same physical flow, retaining the end state for each design scenario.
    p=pair[:,None].expand(-1,5,-1,-1).reshape(n*5,2,31)
    block=core.prev.hist.forward(p,prev.repeat_interleave(5),plans.flatten(0,1))
    y=block[:,:,:,:3].reshape(n,5,2,4,3)
    assert t.equal(y,pre[...,1:4])
    z=t.cat((block[:,:,-1,3:],p[:,:,8:]),-1).reshape(-1,1,31)
    recv=(y[:,:,:,-1]/model.resolution).round()*model.resolution
    last=plans[:,:,-1,None].expand(-1,-1,2).reshape(-1)
    ref=reference[:,4:].repeat_interleave(10,0)
    coeff=laws.config((laws.CONTINUE,)*17,ref.device)
    post=core.servo39.dyn.solve(z,last,menu(n*10,ref),recv.reshape(-1,3),ref,coeff)
    tail=post.reshape(n,5,2,17,16,11)
    whole=t.cat([pre[:,:,:,None].expand(-1,-1,-1,17,-1,-1),tail],-2)
    price=core.metrics(whole,reference).cpu().numpy().astype("d")
    change=price-price[:,:1,:,:1]
    utility=-change[...,0]-.5*np.maximum(0.,change[...,1:].max(-1))/.01
    conceptual=y.cpu().numpy().astype("d")
    predicted=np.rint(conceptual[:,:,0]/UNIT)*UNIT
    return dict(**info(utility,conceptual),nominal=predicted,utility=utility,
       inertia=pair[...,8].cpu().numpy(),first_prediction=conceptual)


def file(tag,k):
    return SCREEN/f"{tag}_{k}.npz"


def outputs(tag):
    return [file(tag,k)for k in KIND]+[SCREEN/(tag+".json")]


def batched(models,tag,v):
    seed=lab.u.assign(tag)[::2]
    plans={}
    for s,net in models.items():
        idx=np.flatnonzero(seed==s)
        if not idx.size:
            continue
        part=screen(net,fc.subset(v,idx))
        for k,a in part.items():
            if k not in plans:
                plans[k]=np.empty((len(seed),*a.shape[1:]),a.dtype)
            plans[k][idx]=a
    return plans


def run(tag):
    fc.setup()
    assert tag in TAGS
    assert read(ROOT/"split.json")["hashes"][tag]==sha(lab.files(tag)[2])
    models={s:fc.network("joint",s)for s in SEEDS}
    x=lab.view(tag)
    records={}
    for i,k in enumerate(KIND):
        outcome=batched(models,tag,profile(x,i))
        f=file(tag,k)
        save(f,**outcome)
        records[k]=sha(f)
        print(tag,k,len(outcome["chosen"]),flush=True)
    write(outputs(tag)[-1],dict(source=signed(__file__,lab.__file__,core.__file__),files=records,
            fit=sha(core.MODELS/"locked.json"),input=sha(lab.files(tag)[0])))


def lock():
    signs={}
    for tag in TAGS:
        p=outputs(tag)[-1]
        r=read(p)
        assert r["files"]=={k:sha(file(tag,k))for k in KIND}
        assert r["fit"]==sha(core.MODELS/"locked.json") and r["input"]==sha(lab.files(tag)[0])
        signs[tag]=sha(p)
    write(SCREEN/"locked.json",dict(signatures=signs,source=sha(__file__)))


def fetch(tag,k):
    p=outputs(tag)[-1]
    assert sha(p)==read(SCREEN/"locked.json")["signatures"][tag]
    assert sha(file(tag,k))==read(p)["files"][k]
    return load(file(tag,k))


def pilot():
    fc.setup()
    gen=np.random.default_rng(3951)
    a=gen.normal(size=(80,5,2,17))
    y=gen.normal(size=(80,5,2,4,3))*SIGMA
    checked=info(a,y)
    no=info(a,0.*y)
    np.testing.assert_allclose(no["bit"],no["none"],atol=1.e-12)
    flat=info(np.repeat(a[:,:,:1],2,2),y)
    np.testing.assert_allclose(flat["bit"],flat["none"],atol=1.e-12)
    assert (no["chosen"][:,1]==0).all() and (flat["chosen"][:,1]==0).all()
    net=fc.network("joint",6101,True)
    v=profile(lab.view(lab.PILOT),1)
    b=screen(net,v)
    assert np.isfinite(b["bit"]).all() and len(b["chosen"])==64
    print("inequalities",checked["full"].size,"examples",len(v["cmd"]),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        lock()
    else:
        run(sys.argv[1])
