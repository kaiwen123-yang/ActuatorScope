"""Hold the estimator fixed; cross how the same belief forms, ranks and screens actions."""
from pathlib import Path
import itertools,time,sys,hashlib,fcntl
import numpy as np
import torch as t
from core38 import D,SRC,SEEDS,SPEC,read,write,load,save,sha,signed,checked
import closed38 as sim
import plant38 as teacher
import latent_planner38 as p
import direction38 as direction
import latent_swap38 as swap
from latent_data38 import N
from firmware_control38 import restrict
import laws37

ROOT=N/"factor"
for sub in ("input","paths","results"):
    (ROOT/sub).mkdir(exist_ok=True,parents=True)
TAGS=tuple("role_"+q for q in ("track","heavy","restart","future","mix","moment"))
for j,tag in enumerate(TAGS):
    SPEC[tag]=(3803500+j,512,160,("ordinary","heavy","restart","future","external_mix","external")[j])
RULES=tuple("".join(x) for x in itertools.product("SW",repeat=3))
CONDITIONS=((4,False),(1,False),(1,True))
REQUESTS=(0,4,8,12)
S=ROOT/"results"


def assign(tag):
    return np.repeat(np.random.default_rng([3803531,SPEC[tag][0]]).integers(6101,6104,512),2)


def versions():
    return dict(code=signed(__file__,swap.__file__,teacher.__file__,sim.__file__),
         base=p.code(),models={str(s):p.signature("belief",s)for s in SEEDS},
         threshold=sha(swap.risk.ROOT/"selected.json"),gate=sha(swap.risk.ROOT/"fitted.json"))


def inputs(tag):
    return tuple(ROOT/"input"/(tag+s)for s in (".visible.npz",".teacher.npz",".json"))


def get(tag):
    a,b,c=inputs(tag)
    info=read(c)
    assert info["version"]==sha(__file__) and sha(a)==info["visible"] and sha(b)==info["teacher"]
    return load(a),load(b)


def prepare():
    import fit37
    fit37.motor.setup()
    seen=set()
    def insert(cmd,packet):
        for u,y in zip(cmd,packet,strict=True):
            signature=hashlib.sha256(u[:48].astype("<d").tobytes()+y[:48].astype("<d").tobytes()).digest()
            assert signature not in seen
            seen.add(signature)
    for root,ext in ((D/"raw","*.visible.npz"),(N/"shift/data","*.inputs.npz"),(D/"adapt/data","*standard.visible.npz"),
                     (D/"adapt/data","*vary.visible.npz"),(D/"adapt/shift/input","*standard.npz"),(D/"adapt/shift/input","*vary.npz")):
        for f in sorted(root.glob(ext)):
            q=load(f,"cmd","packet")
            insert(q["cmd"][::2],q["packet"][::2])
    for f in sorted((D/"information").glob("*_38016*.npz")):
        q=load(f,"commands","packet")
        insert(q["commands"],q["packet"])
    old=len(seen)
    records={}
    for tag in TAGS:
        a,b,c=inputs(tag)
        if not c.exists():
            z,cmd,_,ref,noise,*_=teacher.design(tag)
            x,y,_=teacher.simulate(z,cmd)
            packet=teacher.ref.receive(y,noise[:,:160])
            fit=fit37.calibration(cmd,packet)
            np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
            if tag=="role_future":
                np.testing.assert_array_equal(packet[::2],packet[1::2])
            save(a,cmd=cmd,packet=packet,ref=ref,**{"fit_"+k:v for k,v in fit.items()
                    if k in ("param","normalized","residual","score")})
            save(b,z=z,x=x,past=y[:,:,:6].astype("f"),noise=noise[:,160:])
            write(c,dict(seed=SPEC[tag][0],visible=sha(a),teacher=sha(b),version=sha(__file__),
                  initial=sha(fit37.__file__),assigned=np.bincount(assign(tag)[::2]-6101,minlength=3).tolist()))
        v,_=get(tag)
        insert(v["cmd"][::2],v["packet"][::2])
        records[tag]=read(c)
        print("input",tag,flush=True)
    assert len(seen)==old+3072
    write(ROOT/"input/locked.json",dict(previous=old,present=len(seen),independent=3072,sets=records))


def query(snap,ref,plans,mode):
    if mode=="W":
        return snap.query(ref,plans)
    coeff=laws37.config((laws37.CONTINUE,)*plans.shape[1],ref.device)
    w,path=snap.net.control(*snap.state,snap.previous,snap.measured,ref,plans,coeff,"collapse")
    return path,w


def decompose(s,w,mass,ref):
    # Jw - Js = Jensen + (J of the mean trajectory - J of a trajectory from mean parameters).
    norm=lambda x:1000.*(x-ref[:,None,None]).square().mean(-1).sqrt()
    actual=(norm(w[...,4])*mass[:,None]).sum(-1)
    mean_y=(w[...,4]*mass[:,None,:,None]).sum(2,keepdim=True)
    mu=norm(mean_y).squeeze(-1)
    point=norm(s[...,4]).squeeze(-1)
    jensen=actual-mu
    nonlinear=mu-point
    delta=lambda x:x[:,:1]-x[:,2:10]
    diff=delta(actual)-delta(point)
    npart,jpart=delta(nonlinear),delta(jensen)
    assert jensen.min()>=-3.e-5
    t.testing.assert_close(diff,npart+jpart,atol=2.e-5,rtol=1.e-5)
    return t.stack([jensen[:,0],jensen[:,2:].mean(1),jpart.abs().mean(1),npart.abs().mean(1),
                    diff.abs().mean(1),((delta(point)>.01)!=(delta(actual)>.01)).float().mean(1)],1)


def evaluation(snap,path,weight,ref):
    cost=p.old.summary(path,ref)
    gain=cost[:,:1,:,0]-cost[...,0]
    sample=cost[...,1:]-cost[:,:1,:,1:]
    grid,gw=snap.grid(path,weight)
    return ((gain*weight[:,None]).sum(2),(sample*weight[:,None,:,None]).sum(2),
            (grid*gw[:,None,:,None]).sum(2),(sample*10.*weight[:,None,:,None]).sum(2),
            (grid*10.*gw[:,None,:,None]).sum(2))


@t.inference_mode()
def batch(net,heads,u,rx,fit,goal,before,lag,filtering,ids,check=False):
    snap=p.Snapshot("belief",net,u,rx,fit)
    target=p.tensor(goal)
    offset=p.tensor(before)
    n,h=target.shape
    flags=t.tensor([[c=="W" for c in RULES[i]]for i in ids],device=offset.device,dtype=t.bool)
    basis=direction.basis(h,lag,offset)
    first=direction.first(offset,basis,lag)
    early={k:query(snap,target,first,k) for k in ("S","W")}
    options={k:direction.second("mean_dir",*early[k],target,offset,basis,lag)for k in ("S","W")}
    later=t.where(flags[:,0,None,None],options["W"],options["S"])
    plans=t.cat((first,later),1)
    results={}
    for k in ("S","W"):
        rest,w=query(snap,target,later,k)
        if check:
            np.testing.assert_array_equal(w.cpu().numpy(),early[k][1].cpu().numpy())
        path=t.cat([early[k][0],rest],1)
        results[k]=evaluation(snap,path,w,target)
    select=lambda j,d:t.where(flags[:,j,None] if d==0 else flags[:,j,None,None],results["W"][d],results["S"][d])
    g=select(1,0)
    load=t.maximum(select(2,1),select(2,2))
    allow=(g>.01)&(load<=sim.EPS).all(2)
    if filtering:
        feat=t.cat([g[...,None],select(2,3),select(2,4),g.new_full((n,17,1),h/20.),g.new_zeros(n,17,61)],-1)
        scores=t.stack([heads["mean_"+name](feat).sigmoid()for name in ("ordinary","future")]).amax((0,3))
        allow=allow&(scores<=.15)
    merit=t.where(allow,g,-t.inf)
    merit[:,0]=0.
    choice=merit.argmax(1)
    row=t.arange(n,device=offset.device)
    picked=plans[row,choice]
    record=t.cat([choice[:,None],g[row,choice,None],load[row,choice]],1)
    if check:
        t.testing.assert_close(picked[:,:lag],offset[:,:lag],atol=0.,rtol=0.)
        assert (record[:,2:]<=sim.EPS+1.e-8).all()
    terms=decompose(early["S"][0],early["W"][0],early["W"][1],target)
    return picked.cpu().numpy(),record.cpu().numpy(),terms.cpu().numpy()


@t.inference_mode()
def pilot():
    p.npred.setup()
    v=p.old.visible("pilot_shift",8)
    net=p.make("belief",6101)
    heads=swap.gate()
    fit={k:x for k,x in v.items()if k.startswith("fit_")}
    target=v["ref"][:,:20]
    before=np.zeros_like(target)
    checks=[]
    for lag,filtering in CONDITIONS:
        for ix,m in ((0,"collapse"),(7,"belief")):
            a,b,c=batch(net,heads,v["cmd"],v["packet"],fit,target,before,lag,filtering,[ix]*8,True)
            snap=p.Snapshot(m,net,v["cmd"],v["packet"],fit)
            panel=p.features(snap,target,before,lag,"mean_dir","native",True)
            old,actual,_=swap.filter_mean(panel,20,heads) if filtering else p.decision(panel)
            np.testing.assert_array_equal(a,old)
            np.testing.assert_array_equal(b[:,0],actual[:,0])
            np.testing.assert_array_equal(a[0::2],a[1::2])
            checks.append(dict(name=m,lag=lag,filtered=filtering,match=True))
        a,b,c=batch(net,heads,v["cmd"],v["packet"],fit,target,before,lag,filtering,range(8),True)
        assert np.isfinite(c).all()
    write(S/"pilot.json",dict(tests=checks,software=versions()))
    print("verified",len(checks),flush=True)


if __name__=="__main__":
    {"pilot":pilot,"input":prepare}[sys.argv[1]]()
