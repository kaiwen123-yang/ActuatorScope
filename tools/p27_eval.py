"""Frozen P27 paired comparison. No latent parameter, activation label or test outcome enters forecasts."""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p19_bench import digest,store_json
from p26_paired import grouping
from p26_train import configure
from p26_predict import fitted
import p26_core as core
from p26_model import plain_integrate,slice_data,tensor,altered,AXES
from p27_model import ActionWorld,history,MODES,SEEDS,STEPS
from p27_features import simulate,source,SEED
from p27_train import SCRIPTS,signature

METHODS=("grid","physical8","longvote","longjoint",*MODES,"joint_weights","vote_path",
         "state","future","wrong_action","wrong_history","no_blend","half")
FIELDS=("dq","angle","iq","torque","regret","delay","filter","speed_log","accel_log","lag",
        "ramp","wrong_delay","gate","gate_spread","mass","change","anchor_gain")
VIEWS=("dense","coarse")
CODE=digest(Path(__file__))


def load(root,d,seed,mode):
    name=d/"private"/"fits"/f"{mode}_{seed}"
    f=name/"final.pt"
    rec=json.loads((name/"done.json").read_text())
    assert rec["cfg"]==dict(name=mode,seed=seed,inputs=signature(d),steps=STEPS,train=19122001,
                            order=hashlib.sha256(grouping(seed).tobytes()).hexdigest(),code=SCRIPTS)
    assert rec["history"][-1][0]==STEPS and rec["sha"]==digest(f)
    net=ActionWorld(mode)
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net.eval(),rec


def mean(w,b):
    return np.einsum("bw,bwktc->bktc",w,b,optimize=True)


@torch.inference_mode()
def evaluate(root,d,a,nets,old,check=False):
    n=len(a["rx"])
    z=simulate(d,a,1)
    a.update(hist=z["hist"])
    h=history(a)
    post0=old["longvote"](h)[0]
    prior=h["prior"].double().numpy()
    prior/=prior.sum(1,keepdims=True)
    base=z["pilot"]
    pars=np.concatenate([a["p"],a["extra"]],1)
    result={}
    def save(name,w,p,y,g=None,reference=None):
        assert name not in result
        w=w/w.sum(1,keepdims=True)
        if g is None:g=np.ones((n,7,200))
        ref=prior if reference is None else reference
        orig=mean(ref,base)
        corrected=mean(w,y)
        pred=orig+g[...,None]*(corrected-orig)
        # Parameters here are summarized from the immutable history posterior only.
        # The time-varying blend of predictions is not treated as an inferred parameter.
        speed=p[:,:,11]
        accel=p[:,:,12]
        rows=np.stack([p[:,:,7],p[:,:,10],np.log(speed),np.log(accel),
                       p[:,:,7]+1./p[:,:,10]-1.,np.minimum(240.,1000.*speed/accel)],2)
        est=np.einsum("bk,bkf->bf",w,rows)
        delay=1+np.argmax(np.stack([(w*(p[:,:,7]==j)).sum(1) for j in range(1,5)],1),1)
        cost=np.mean((pred[...,0]-a["ref"][:,None])**2,axis=-1)
        pick=cost.argmin(1)
        diff=np.sqrt(np.mean((pred[...,0]-orig[...,0])**2,axis=(1,2)))*1000
        extras=np.column_stack([g.mean((1,2)),g.std(1).mean(1),w[:,4:].sum(1),diff])
        result[name]=(pred,est,delay,pick,extras)
    save("grid",np.column_stack([a["w"],np.zeros_like(a["w"])]),pars,base)
    save("physical8",prior,pars,base)
    def join(p):return np.concatenate([a["p"],p],1)
    def run(p,hist=None):
        q=plain_integrate(root,a,p,hist=hist)
        return np.concatenate([base[:,:4],q],axis=1)
    if check:
        q=run(a["extra"])
        np.testing.assert_allclose(base,q,atol=1.e-6,rtol=2.e-5)
    vote=post0.double().numpy()
    save("longvote",vote,pars,base)
    w,o=old["longjoint"](h)
    p=altered(a["extra"],o.numpy())
    save("longjoint",w.double().numpy(),join(p),run(p))
    actions=tensor(z["action"])
    heads={}
    for k,model in nets.items():
        w,znew,seq,summary=model.infer_history(h,post0 if k=="locked" else None)
        g=model.readout(seq,summary,actions).double().numpy()
        weights=w.double().numpy()
        p=altered(a["extra"],znew.numpy())
        paths=base if k=="vote" else run(p)
        save(k,weights,join(p),paths,g,vote if k=="locked" else None)
        if k in ("joint","vote"):heads[k]=(p,weights,paths,g,seq,summary)
    p,w,y,g,seq,summary=heads["joint"]
    net=nets["joint"]
    save("joint_weights",w,pars,base,g)
    save("vote_path",heads["vote"][1],join(p),y,heads["vote"][3])
    save("state",w,pars,run(a["extra"],p),g)
    save("future",w,join(p),run(p,a["extra"]),g)
    save("wrong_action",w,join(p),y,np.roll(g,1,axis=1))
    # Permute only the history probe blocks, not the actual raw measurements.
    wrong=dict(h,probes=h["probes"].roll(8,dims=2))
    wx,zx,gx=net(wrong,actions)
    alt=altered(a["extra"],zx.numpy())
    save("wrong_history",wx.double().numpy(),join(alt),run(alt),gx.double().numpy())
    save("no_blend",w,join(p),y)
    alt=altered(a["extra"],.5*(np.concatenate([a["extra"][:,:,10:11],np.log(a["extra"][:,:,11:13])],2)+
                                      np.concatenate([p[:,:,10:11],np.log(p[:,:,11:13])],2)))
    save("half",w,join(alt),run(alt),g)
    assert set(result)==set(METHODS)
    # History block statistics independent of future measurements.
    s=z["switch"]
    active=np.einsum("bw,bwv->bv",w,(s>0).astype(float))
    duty=np.einsum("bw,bwv->bv",w,s)
    sens=z["action"][:,:,:,:6].mean((1,2))
    context=np.column_stack([active,duty,sens,z["hist"][:,:,:,12:14].mean((1,2)),
                            z["hist"][:,:,:,15].mean((1,2))])
    if check:
        assert np.isfinite(context).all()
        # Altering unrelated plans and the last 100 ms must not move a prefix.
        alt={k:a[k].copy() for k in ("rx","p","w","info","extra","errors","plan","gain","ref")}
        alt["plan"][:,:,100:]+=.06
        alt["plan"][:,1,:]-=.05
        alt["ref"]*=0.
        zalt=simulate(d,alt,1)
        np.testing.assert_array_equal(zalt["hist"],a["hist"])
        ge=net.readout(seq,summary,tensor(zalt["action"])).numpy()
        np.testing.assert_allclose(ge[:,2:,:100],g[:,2:,:100],atol=1.e-7)
        updated=plain_integrate(root,alt,p)
        np.testing.assert_array_equal(updated[:,:,2:,:100],y[:,4:,2:,:100])
    return result,context


def score(item,y):
    pred,est,delay,pick,gate=item
    e=pred-y["y"]
    q,i,t=np.sqrt(np.mean(e**2,axis=(1,2))).T
    ds=(e[:,1:,:,0]-e[:,:1,:,0])*1000.
    dq=np.sqrt((ds**2).mean((1,2)))
    actual=y["score"]
    cost=actual[np.arange(len(pick)),pick]
    d,f,v,a=y["theta"][:,2:].astype(float).T
    true=np.column_stack([d,f,np.log(v),np.log(a),d+1./f-1.,np.minimum(240.,1000.*v/a)])
    row=np.column_stack([dq,1000*q,i,t,cost-actual.min(1),np.abs(est-true),d!=delay,gate,actual[:,0]-cost])
    m=ds.reshape(-1,2,4,6,200)
    interaction=np.sqrt(((m[:,:,3]-m[:,:,0])**2).mean((-2,-1)))
    return row,interaction


def one(job):
    x,d,out,seed,view=job
    configure(seed)
    core.ROOTS["fresh"]=SEED
    root=d/"new"/view
    pairs=[load(x,d,seed,k) for k in MODES]
    nets={k:z[0] for k,z in zip(MODES,pairs)}
    old={k:fitted(x,k,seed) for k in ("longjoint","longvote")}
    metrics=[];inter=[];picks=[];aux=[]
    for j in range(0,256,32):
        a=source(x,d,view,j)
        pred=[evaluate(root,d,slice_data(a,slice(pos,pos+16)),nets,old,j==0 and pos==0) for pos in range(0,256,16)]
        # Only the scoring stage receives labels, after predictions and action choices.
        t=core.labels(root,"fresh",j)
        for pos,(dec,ctx) in enumerate(pred):
            lab=slice_data(t,slice(pos*16,pos*16+16))
            scores=[score(dec[k],lab) for k in METHODS]
            metrics.append(np.stack([v[0] for v in scores]))
            inter.append(np.stack([v[1] for v in scores]))
            picks.append(np.stack([dec[k][3] for k in METHODS]))
            aux.append(ctx)
        print("PASS",seed,view,j,flush=True)
    file=out/f"{view}_{seed}.npz"
    assert not file.exists()
    np.savez_compressed(file,scores=np.concatenate(metrics,1),interaction=np.concatenate(inter,1),
                        picks=np.concatenate(picks,1).astype("u1"),context=np.concatenate(aux))
    return file


def collect(x,d,out,paths):
    flags=np.load(d/"diagnostic/true_flags.npy",allow_pickle=False)
    assert flags.shape==(2048,10)
    # Scoring-only validity of the ramp coordinate, before any averaging.
    core.ROOTS["fresh"]=SEED
    va=np.concatenate([core.labels(d/"new"/"dense","fresh",j)["theta"][:,4:6]
                       for j in range(0,256,32)])
    flags=np.column_stack([flags,(va[:,0]<100.)&(va[:,1]<1.e5)])
    files=[np.load(f,allow_pickle=False) for f in paths]
    path=out/"p27_results.npz"
    dat={}
    for k in files[0].files:
        v=np.stack([f[k] for f in files])
        v=v.reshape(2,3,*v.shape[1:])
        assert np.isfinite(v).all()
        if k=="picks":dat[k]=v
        elif k=="scores":
            for s in [1,2]:np.testing.assert_array_equal(v[:,0,:2],v[:,s,:2])
            dat[k]=v.mean(1).astype("f")
            dat["individual"]=v[:,:,:,:,[0,4]].astype("f")
            dat["seed_means"]=v.mean(3)
        else:dat[k]=v.mean(1).astype("f")
    np.savez_compressed(path,flags=flags.astype("f"),**dat)
    receipts=[]
    for seed in SEEDS:
        for mode in MODES:
            _,rec=load(x,d,seed,mode)
            receipts.append(dict(seed=seed,variant=mode,sha=rec["sha"],trace=rec["history"],
                                 order=rec["cfg"]["order"],parameters=rec["params"]))
    store_json(path.with_suffix(".json"),dict(sha=digest(path),new=SEED,training=19122001,
        methods=list(METHODS),metrics=list(FIELDS),modes=list(MODES),views=list(VIEWS),seeds=list(SEEDS),
        scripts={**SCRIPTS,**{f.name:digest(f) for f in [Path(__file__),Path(__file__).with_name("p27_generate.py"),
              Path(__file__).with_name("p27_strata.py")]}},fits=receipts,source=signature(d),hardware=False))
    print("PASS new frozen scores",dat["scores"].shape)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(a.x,a.d,a.out,s,v) for v in VIEWS for s in SEEDS]
    with ProcessPoolExecutor(a.jobs) as pool:
        files=list(pool.map(one,jobs))
    collect(a.x,a.d,a.out,files)
