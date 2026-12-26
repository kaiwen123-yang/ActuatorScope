"""Lock the matched-horizon forecasts, including a raw-recurrence and a quantized-recurrence control."""
from collections import defaultdict
import sys,time
import numpy as np
import torch as t
from core38 import D,SRC,DOC,SEEDS,SPEC,read,write,load,save,sha,signed,checked,raw,physical
from horizon_data38 import T,N,FRESH,STUDY,STAGES
import horizon_train38 as learn
import horizon_feedback38 as diag
import latent_predict38 as lf
import plant38
import laws37
from predict38 import HELD
from latent_score38 import compare
from score38 import measures,MEASURES,POLICY
from closed38 import export
from queue38 import add,test

S=T/"results"
PRE=T/"pred"
LOCK=PRE/"lock.json"
PHASES=("initial",*STAGES)
MODELS=(*STUDY,"quantized")
JOBS=tuple((m,v,s) for m in MODELS for v in PHASES for s in SEEDS)
PRIMARY=("q_mrad","shaft_Nm",*POLICY)
OUT=("duration","duration_time","duration_structure","duration_extra","duration_seeds")


def parent(m):
    return "neural" if m=="quantized"else m


def source(m,stage,s):
    method=parent(m)
    original=N/"models"/f"{method}_{s}.pt"
    path=original if stage=="initial"else learn.stem(method,stage,s)
    recipe=read(path.with_suffix(".json"))["recipe"]
    if stage!="initial":
        assert recipe["initial"]==sha(original)
    assert sha(path)==read(path.with_suffix(".json"))["sha"]
    return dict(model=m,stage=stage,seed=s,original=sha(original),weight=sha(path),
                code=signed(__file__,diag.__file__,lf.__file__),training=learn.source(),data=sha(S/"verified.json"))


def extract(name,model,b):
    # Keep the old numerical path as an explicit comparison. Its packet is quantized in both loops.
    m=parent(name)
    out=lf.partial(m,model,b)
    if name!="neural":
        return out
    args=diag.start(m,model,b)
    y=diag.neural(model,*args,True)
    q,s,i=y[...,4],y[...,5],y[...,6]
    rms=lambda x:x.square().mean(-1).clamp_min(1.e-18).sqrt()
    cost=t.stack([1000*rms(q-args[3][:,None]),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)],-1)
    out.update(sequence=y.cpu().numpy(),expected=cost.cpu().numpy())
    return out


@t.inference_mode()
def pilot():
    lf.setup()
    b={k:v[:12]for k,v in lf.old.inputs("pilot_shift").items()}
    checks=[]
    for name in MODELS:
        net=lf.network(parent(name),6101)
        a=extract(name,net,b)
        v=dict(b,ref=b["ref"].copy())
        v["ref"][:,10:]+=0.02
        c=extract(name,net,v)
        np.testing.assert_array_equal(a["sequence"][:,:,:10],c["sequence"][:,:,:10])
        np.testing.assert_array_equal(a["open"],c["open"])
        for value in a.values():
            np.testing.assert_allclose(value[::2],value[1::2],rtol=1.e-5,atol=3.e-5)
        assert abs(a["sequence"][:,:,10:]-c["sequence"][:,:,10:]).max()>.001
        checks.append(dict(method=name,histories=12,common=10))
    write(S/"predict_pilot.json",dict(cases=checks,source=sha(__file__)))
    print(checks)


@t.inference_mode()
def predict(m,stage,seed):
    assert (m,stage,seed) in JOBS
    lf.setup()
    ver=source(m,stage,seed)
    net=lf.network(parent(m),seed) if stage=="initial" else learn.fetch(parent(m),stage,seed)
    token=f"{m}_{stage}_{seed}"
    files={}
    for tag in FRESH:
        b=lf.old.inputs(tag)
        n=len(b["cmd"])
        chunks=[extract(m,net,{k:a[j:j+256]for k,a in b.items()})for j in range(0,n,256)]
        predictions={k:np.concatenate([a[k]for a in chunks]) for k in chunks[0]}
        np.testing.assert_allclose(predictions["open"][:,1,:2],predictions["open"][:,3,:2],
                                   atol=2.e-5,rtol=1.e-5)
        f=PRE/f"{token}_{tag}.npz"
        save(f,**predictions)
        files[tag]=[sha(f),sha(raw(tag)),sha(physical(tag))]
    assert source(m,stage,seed)==ver
    write(PRE/(token+".json"),dict(source=ver,files=files,laws=[list(q)for q in HELD]))
    print(token,len(files))


def freeze():
    records={}
    for m,stage,seed in JOBS:
        token=f"{m}_{stage}_{seed}"
        path=PRE/(token+".json")
        info=read(path)
        assert info["source"]==source(m,stage,seed) and info["laws"]==[list(q)for q in HELD]
        for tag in FRESH:
            assert info["files"][tag]==[sha(PRE/f"{token}_{tag}.npz"),sha(raw(tag)),sha(physical(tag))]
        records[token]=sha(path)
    write(LOCK,dict(files=len(records)*len(FRESH),records=records))
    print("frozen",len(records)*len(FRESH))


def actual(tag):
    assert tag in FRESH and read(LOCK)["files"]==360
    a=checked(tag,fields=("cmd","ref","packet"))
    b=checked(tag,"teacher",("z","x","noise"))
    n=len(b["z"])
    path=[]
    for law in HELD:
        x=b["x"].copy()
        last,packet,mem=a["cmd"][:,-1],a["packet"][:,-1],np.zeros(n)
        sequence=[]
        for j in range(50):
            u,mem=laws37.reference_action(law,packet,a["ref"][:,j].astype("d"),mem,last)
            x,y,grid=plant38.simulate(b["z"],u[:,None],x,last,SPEC[tag][2]+j,4,True)
            sequence.append(np.column_stack([u,y[:,0,:6],grid[:,0]]))
            packet=plant38.ref.receive(y[:,0],b["noise"][:,j])
            last=u
        path.append(np.stack(sequence,1))
    seq=np.stack(path,1)
    p=S/(tag+".npz")
    save(p,sequence=seq[...,:7],grid=seq[...,7:])
    write(p.with_suffix(".json"),dict(version=sha(LOCK),sha=sha(p),truth=sha(raw(tag,"teacher"))))
    print(tag,seq.shape)


def score():
    stamp=read(LOCK)
    rows,timing,structure,more,seeds=[[]for _ in OUT]
    for tag in FRESH:
        v=checked(tag,fields=("ref",))
        h=checked(tag,"teacher",("truth","z"))
        p=S/(tag+".npz")
        info=read(p.with_suffix(".json"))
        assert info["version"]==sha(LOCK) and info["sha"]==sha(p) and info["truth"]==sha(raw(tag,"teacher"))
        actual=load(p)
        ext=np.where(h["z"][:,16]<SPEC[tag][2],h["z"][:,23],0.)
        data=defaultdict(list)
        for m,phase,seed in JOBS:
            token=f"{m}_{phase}_{seed}"
            path=PRE/f"{token}_{tag}.npz"
            r=PRE/f"{token}.json"
            assert sha(r)==stamp["records"][token] and sha(path)==read(r)["files"][tag][0]
            pred=load(path)
            vals=measures(pred,h["truth"],actual,v["ref"].astype("d"),ext)
            for j,key,scale in [(4,"q_mrad",1000.),(5,"shaft_Nm",1.)]:
                d=scale*(pred["sequence"][...,j]-actual["sequence"][...,j])
                for segment,sl in (("head",slice(0,10)),("tail",slice(10,50))):
                    values=np.sqrt(np.mean(d[:,:,sl]**2,-1)).mean(1)
                    vals[segment+"_"+key]=values.reshape(-1,2).mean(1)
            assert all(np.isfinite(x).all() and len(x)==512 for x in vals.values())
            data[m,phase].append(vals)
            seeds.append(dict(group=tag,model=m,version=phase,seed=seed,
                       **{k:vals[k].mean() for k in (*MEASURES,*POLICY)}))
        take=lambda name,phase,k:[v[k]for v in data[name,phase]]
        for (m,phase),values in data.items():
            row=dict(group=tag,model=m,version=phase,parents=512,seeds=len(values))
            for k in values[0]:
                row[k]=np.mean(take(m,phase,k)) if k!="external_sign" or tag in FRESH[-2:]else ""
            rows.append(row)
        for m in STUDY:
            for k in PRIMARY:
                timing.append(dict(model=m,**compare(tag,"short",k,take(m,"long",k),take(m,"short",k),160)))
        for m in STUDY[1:]:
            for k in (*MEASURES,*POLICY):
                structure.append(compare(tag,m,k,take("belief","long",k),take(m,"long",k),168))
        for m in STUDY:
            for k in (*MEASURES,*POLICY):
                for phase in STAGES:
                    more.append(dict(model=m,phase=phase,**compare(tag,"initial",k,take(m,phase,k),
                                                               take(m,"initial",k),576)))
        for phase in PHASES:
            for k in POLICY:
                more.append(dict(model="neural",phase=phase,**compare(tag,"quantized",k,
                              take("neural",phase,k),take("quantized",phase,k),576)))
        if tag in FRESH[3:6]:
            for k in ("q_mrad","shaft_Nm"):
                key="interaction_"+k
                more.append(dict(model="belief",phase="long",**compare(tag,"zero",key,
                          take("belief","long",key),take("belief","long","zero_"+k),576)))
        print(tag,len(rows),len(timing),len(structure),len(more),flush=True)
    assert list(map(len,(rows,timing,structure,more,seeds)))==[120,160,168,526,360]
    # Use "candidate" for the first value, since not every comparison has belief as the first model.
    for group in (timing,structure,more):
        for cell in group:
            cell["candidate"]=cell.pop("belief")
    for name,section in zip(OUT,(rows,timing,structure,more,seeds),strict=True):
        export(S/(name+".csv"),section)


def graph():
    base=read(DOC/"horizon_train.json")
    support=("horizon_feedback38.py","horizon_train38.py","horizon_data38.py","latent_observer38.py",
        "latent_predict38.py","latent_mechanics38.py","latent38.cu","latent_score38.py","score38.py","plant38.py")
    g={}
    add(g,"durpilot",["horizon_predict38.py","pilot"],["duration/results/predict_pilot.json"],["dursplit"],
        gpu=4600,ram=3500,sources=support)
    inputs=[]
    for m,phase,s in JOBS:
        token=f"{m}_{phase}_{s}"
        key="durforecast_"+token
        dep=f"nmodel_{parent(m)}_{s}" if phase=="initial"else f"durfit_{parent(m)}_{phase}_{s}"
        add(g,key,["horizon_predict38.py","predict",m,phase,str(s)],
            [f"duration/pred/{token}_{tag}.npz"for tag in FRESH]+[f"duration/pred/{token}.json"],
            [dep,"durpilot"],gpu=5500,ram=3500,disk=120,sources=support)
        inputs.append(key)
    add(g,"durlock",["horizon_predict38.py","lock"],["duration/pred/lock.json"],inputs,ram=3000,sources=support)
    for tag in FRESH:
        add(g,"durreal_"+tag,["horizon_predict38.py","actual",tag],
            [f"duration/results/{tag}.{k}"for k in ("npz","json")],["durlock"],cpu=2,ram=3400,disk=30,sources=support)
    add(g,"durscore",["horizon_predict38.py","score"],[f"duration/results/{k}.csv"for k in OUT],
        ["durreal_"+tag for tag in FRESH],ram=3600,sources=support)
    print("graph",len(g),test({**base,**g})-test(base))
    write(DOC/"horizon_prediction.json",g)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="pilot":
        pilot()
    elif op=="predict":
        predict(*sys.argv[2:4],int(sys.argv[4]))
    elif op=="lock":
        freeze()
    elif op=="actual":
        actual(sys.argv[2])
    elif op=="score":
        score()
    elif op=="graph":
        graph()
    else:
        raise ValueError(op)
