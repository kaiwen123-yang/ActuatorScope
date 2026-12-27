"""Read only real history fields up to each cutoff, cache the frozen R39 onset and current posterior."""
from base39 import *
import torch as t
import alias_data39 as d
import alias_flow39 as dyn
import joint39 as base
from alias_data39 import F,ALL,TRAIN,VALID,TEST,CUTS,PILOT
from latent_predict38 import setup,tensor

X=F/"features"
X.mkdir(exist_ok=True)


def signature(seed):
    a,_,r=base.files("joint",seed)
    assert sha(a)==read(r)["model"]
    assert read(OUT/"state"/f"learning_joint_{seed}.json")["files"][str(a.relative_to(OUT))]==sha(a)
    return dict(base=sha(a),new=signed(__file__,base.__file__,dyn.__file__),dataset=d.version())


def file(tag,seed):
    return X/f"{tag}_{seed}.npz"


def manifest(seed):
    return X/f"locked_{seed}.json"


def history(state,last,prior,cmd,packet):
    n,L=cmd.shape
    assert L in (4,12)
    z=state[:,None].expand(-1,3,-1).clone()
    z[:,:,23]=0.
    z[:,1,23]=.09
    pad=z.new_zeros(n,3,1)
    pad[:,2,0]=.09
    plans=cmd[:,None]
    seq=dyn.rollout(t.cat((z,pad),-1),last,plans)[:,0,...,1:4].transpose(1,2)
    unit=z.new_tensor([.002,.12,.08])
    coef=z.new_tensor([.08,3.,1.7])
    clear,external,drag=seq.unbind(2)
    middle=(external+drag)/2.
    c,m,r=[x/unit for x in (middle-clear,(external-drag)/2.,packet-middle)]
    def dot(a,b):
        return (a*b).sum((1,2))
    def proj(a,b):
        return dot(a,b)-dot(a,c)*dot(b,c)/(1.+dot(c,c))
    kappa=proj(m,m).clamp_min(0.)
    score=proj(m,r)
    cond=t.stack([kappa,score,proj(r,r),dot(c,c),dot(c,r),dot(m,r)],1)
    delta=packet-t.cat((prior[:,None],packet[:,:-1]),1)
    delta_u=cmd-t.cat((last[:,None],cmd[:,:-1]),1)
    raw=t.cat((packet/coef,delta/coef,(cmd/.08)[...,None],(delta_u/.03)[...,None],
                ((packet-clear)/unit).asinh(),c.asinh(),m.asinh(),r.asinh()),-1)
    assert raw.size(-1)==20
    # Only observed frames, aligned at the right edge. Zero padding has an explicit validity bit.
    waves=t.cat((raw,t.ones_like(raw[...,:1])),-1)
    waves=t.nn.functional.pad(waves,(0,0,12-L,0))
    return waves,cond


def extract(net,fit,u,packet,ref):
    n,L=u.shape
    assert L in (160,168)
    items={**fit,"cmd":u,"packet":packet}
    features=t.from_numpy(base.prev.base.features(items)).cuda()
    y=tensor(packet)
    cmd=tensor(u)
    p,z,h,_,_=net.posterior(features,cmd,y,True)
    center=(p[...,None]*z).sum(2)
    a=center[:,26]
    b=center[:,-1]
    assert center.shape[1]==(L-48)//4 and y.shape==(n,L,3)
    readings,coef=history(a,cmd[:,155],y[:,155],cmd[:,156:],y[:,156:])
    return dict(state=b,source=a,context=h[:,-1],last=cmd[:,-1],observed=y[:,-1],goal=tensor(ref),
                signal=readings,contrast=coef)


@t.inference_mode()
def compute(net,fit,v):
    assert set(v)=={"cmd","packet","ref"}
    assert not (set(fit)-{"fit_param","fit_score","fit_normalized","fit_residual"})
    out=[]
    for arm,end in CUTS:
        N=len(v["cmd"])
        allrows=[]
        for start in range(0,N,256):
            ix=slice(start,start+256)
            ans=extract(net,{k:x[ix]for k,x in fit.items()},v["cmd"][ix,arm,:end],
                  v["packet"][ix,arm,:end],v["ref"][ix])
            allrows.append({k:x.cpu().numpy()for k,x in ans.items()})
        values={k:np.concatenate([x[k]for x in allrows])for k in allrows[0]}
        # Coalesce only complete identical visible histories, never labels or latent state.
        seq=np.concatenate((v["cmd"][:,arm,:end,None],v["packet"][:,arm,:end]),2)
        _,owners,inv=np.unique(seq.reshape(N,-1),axis=0,return_index=True,return_inverse=True)
        for name,row in values.items():
            if name=="goal":
                continue
            canonical=row[owners[inv]]
            np.testing.assert_allclose(row,canonical,atol=.0005,rtol=.0002)
            values[name]=canonical
        out.append(values)
    return {k:np.stack([a[k]for a in out])for k in out[0]}


def process(seed):
    setup()
    source=signature(seed)
    net=base.fetch("joint",seed)
    records={}
    for tag in ALL:
        stamp=file(tag,seed).with_suffix(".json")
        f=file(tag,seed)
        meta=dict(seed=seed,source=source,history=sha(d.paths(tag)[0]),prior=sha(d.calfiles(tag)[0]))
        if not stamp.exists():
            x=compute(net,d.calibration(tag),d.get(tag))
            save(f,**x)
            write(stamp,dict(**meta,data=sha(f)))
        assert read(stamp)==dict(**meta,data=sha(f))
        records[tag]=sha(stamp)
        print(seed,tag,flush=True)
    write(manifest(seed),dict(source=source,tags=records,split=sha(F/"state/split.json")))


def load_features(tag,seed):
    f=file(tag,seed)
    stamp=f.with_suffix(".json")
    assert read(manifest(seed))["tags"][tag]==sha(stamp)
    assert sha(f)==read(stamp)["data"]
    return load(f)


@t.inference_mode()
def pilot():
    setup()
    seed=6101
    net=base.fetch("joint",seed)
    v=d.get(PILOT)
    cal=d.calibration(PILOT)
    a=compute(net,cal,v)
    u={k:x.copy()for k,x in v.items()}
    u["packet"][:,:,160:]*=-.4
    u["cmd"][:,:,160:]*=.3
    b=compute(net,cal,u)
    for k,val in a.items():
        np.testing.assert_array_equal(val[0],b[k][0])
        if k!="goal":
            np.testing.assert_array_equal(val[0,::2],val[0,1::2])
        assert np.isfinite(val).all()
    save(X/"pilot.npz",**a)
    print({key:arr.shape for key,arr in a.items()},flush=True)
    print("conditional",np.quantile(a["contrast"][:,:,0],[0.,.5,.99,1.],axis=1),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        process(int(sys.argv[1]))
