"""Post-lock P1/P2 reference execution, paired parent scores and cross-wave readout."""
from base39 import *
from collections import defaultdict
from scipy.stats import t as student
import forecast39 as pred
from forecast39 import FROZEN, MODELS, PAIRS, HELD, LINE, P, ak, data, seeds, WAVES
import program_score38 as sim
import real_calibrate38 as sensor
import score38 as old
from core38 import SPEC
from program_predict38 import profile

MAIN=(*old.MEASURES,*old.POLICY)
UNITS=("q_mrad","shaft_Nm")
LOAD=("state_q_mrad","state_w_rad_s","state_current_A","inertia_kg_m2","external_Nm",
      "external_changed_Nm","external_base_Nm","external_change_Nm")
TABLE=("errors","seeds","program","zero")
REPORT=P/"report"
REPORT.mkdir(exist_ok=True)


def path(tag):
    return P/("reference_"+tag+".npz")


def reference(tag):
    assert tag in data.TEST or tag==data.PILOT
    if tag!=data.PILOT:
        assert read(FROZEN)["groups"]==1664
    view,gold=data.data(tag),data.data(tag,True)
    result=[]
    for i,k in enumerate(data.KINDS):
        v,h=profile(view,i),profile(gold,i)
        y=sim.data.branch(k,h["z"],v["cmd"],h["x"],v["open"])
        seq=np.stack([sim.execute(k,v,h,law,np.zeros((len(y),50)),0,sim.start(v,h))[0]for law in HELD],1)
        np.testing.assert_array_equal(y[:,1,:2],y[:,3,:2])
        assert (abs(seq[...,0])<=.1500001).all()
        result.append(dict(truth=y,sequence=seq[...,:7],grid=seq[...,7:]))
    actual={k:np.stack([r[k]for r in result])for k in result[0]}
    if tag!=data.PILOT:
        f=path(tag)
        save(f,**actual)
        write(f.with_suffix(".json"),dict(locked=sha(FROZEN),reference=sha(f),gold=sha(data.files(tag)[1])))
    return actual


def check(m,s,tag):
    seal=pred.outputs(m,s)[-1]
    assert sha(seal)==read(FROZEN)["sources"][seal.stem]
    f=pred.file(m,s,tag)
    assert sha(f)==read(seal)["inputs"][tag][0]
    return load(f)


def unroll(v,target,ref,h):
    ext=h["teacher"][:,23].astype("d")
    x=old.measures(v,target["truth"],target,ref,ext)
    if "estimated"in v:
        for j,k,scale in [(2,"state_q_mrad",1000.),(3,"state_w_rad_s",1.),(4,"state_current_A",1.),
                          (8,"inertia_kg_m2",1.)]:
            x[k]=old.pair(abs(v["estimated"][:,j].astype("d")-h["teacher"][:,j])*scale)
    return x


def verify(v,target,ref,stats):
    own={}
    for j,name,scale in [(3,"q_mrad",1.e3),(4,"shaft_Nm",1.)]:
        r=(v["open"][...,j].astype("d")-target["truth"][...,j].astype("d"))*scale
        n,k,h=r.shape
        own[name]=(np.linalg.norm(r.reshape(n,k*h),axis=1)/np.sqrt(k*h)).reshape(-1,2).mean(1)
        two=r.reshape(-1,2,k,h)
        err=two[:,1]-two[:,0]
        double=err[:,1:]-err[:,:1]
        own["interaction_"+name]=np.linalg.norm(double.reshape(n//2,-1),axis=1)/np.sqrt((k-1)*h)
        delta=(v["sequence"][...,j+1]-target["sequence"][...,j+1])*scale
        own["feedback_"+name]=(np.linalg.norm(delta,axis=2)/np.sqrt(50)).mean(1).reshape(-1,2).mean(1)
    costa=1000.*np.linalg.norm(target["sequence"][...,4]-ref[:,None],axis=2)/np.sqrt(50)
    own["cost_mrad"]=abs(v["expected"][...,0]-costa).mean(1).reshape(-1,2).mean(1)
    assert set(own)==set(MAIN)
    err=max(float(abs(stats[k]-v).max())for k,v in own.items())
    assert err<1.e-8,err
    return err


def files(tag):
    return [P/f"pair_{tag}.npz",P/f"seeds_{tag}.csv",P/f"check_{tag}.json"]


def score(tag):
    v,h=data.data(tag),data.data(tag,True)
    f=path(tag)
    record=read(f.with_suffix(".json"))
    assert record==dict(locked=sha(FROZEN),reference=sha(f),gold=sha(data.files(tag)[1]))
    target=load(f)
    store=defaultdict(list)
    rows=[]
    gap=0.
    for m,s in PAIRS:
        a=check(m,s,tag)
        for j,kind in enumerate(data.KINDS):
            raw,gold=profile(a,j),profile(target,j)
            ref=v["ref"][j].astype("d")
            stats=unroll(raw,gold,ref,profile(h,j))
            gap=max(gap,verify(raw,gold,ref,stats))
            if j:
                dz=target["truth"][j].astype("d")-target["truth"][0].astype("d")
                predicted=a["open"][j].astype("d")-a["open"][0].astype("d")
                for field,ix,unit in [("q_mrad",3,1000.),("shaft_Nm",4,1.)]:
                    stats["program_"+field]=sim.difference(predicted,dz,ix,unit)
                    stats["progzero_"+field]=sim.difference(0.*predicted,dz,ix,unit)
            if tag not in data.TEST[-2:]:
                stats.pop("external_sign",None)
            assert all(r.shape==(512,)and np.isfinite(r).all()for r in stats.values())
            for k,d in stats.items():
                store[f"{m}.{kind}.{k}"].append(d)
            rows.append(dict(group=tag,program=kind,model=m,seed=s,**{k:stats[k].mean() for k in MAIN}))
    mean={k:np.mean(val,axis=0)for k,val in store.items()}
    assert all(len(x)==len(seeds(k.split('.')[0]))for k,x in store.items())
    p,r,stamp=files(tag)
    save(p,**mean)
    export(r,rows)
    write(stamp,dict(records=sha(r),raw=sha(p),gap=gap,rows=len(rows),parents=512))
    print(tag,gap,len(rows),flush=True)


def interval(diff,family):
    z=np.asarray(diff).reshape(-1,512)
    se=np.sqrt(z.var(axis=1,ddof=1).sum()/512)/len(z)
    gap=student.ppf(1.-.025/family,511)*se
    return dict(n=diff.size,joint_minus_other=float(z.mean()),se=float(se),
                lower=float(z.mean()-gap),upper=float(z.mean()+gap),family=family)


def outputs():
    return [REPORT/("predict_"+name+".csv") for name in ("cells","seeds","means","pairs","main","mechanism","force","state","null")]+[REPORT/"predict_check.json"]


def report():
    stats=[]
    seedrows=[]
    rows,pairs,mechanism,force,state,null=[[]for _ in range(6)]
    gap=0.
    for tag in data.TEST:
        f,c,s=files(tag)
        receipt=read(s)
        assert receipt["records"]==sha(c)and receipt["raw"]==sha(f)
        seedrows.extend(table(c))
        gap=max(gap,receipt["gap"])
        est=defaultdict(dict)
        for k,v in load(f).items():
            m,kind,key=k.split(".")
            est[m,kind][key]=v
        for kind in data.KINDS:
            joint=est["joint",kind]
            for m in MODELS:
                g=est[m,kind]
                meta=dict(group=tag,program=kind,model=m)
                rows.append(dict(**meta,n=512,seeds=len(seeds(m)),**{k:x.mean()for k,x in g.items()}))
                if m=="joint":
                    for name in UNITS:
                        q0="zero_"+name
                        null.append(dict(**meta,metric=name,estimate=joint["interaction_"+name].mean(),zero=joint[q0].mean(),
                                         **interval(joint["interaction_"+name]-joint[q0],64)))
                    continue
                def compare(out,names,size):
                    for k in names:
                        out.append(dict(**meta,metric=k,joint=joint[k].mean(),other=g[k].mean(),
                                 **interval(joint[k]-g[k],size)))
                if m in LINE:
                    compare(pairs,MAIN,3360)
                    if kind!=data.KINDS[0]:
                        compare(mechanism,("program_q_mrad","program_shaft_Nm"),720)
                if "state_q_mrad"in g:
                    compare(state,LOAD[:4],1792)
                    if tag in data.TEST[-2:]:
                        compare(force,LOAD[4:],448)
        stats.append(est)
    def vec(m,k):
        return np.stack([np.mean([e[m,z][k]for z in data.KINDS],axis=0)for e in stats])
    means,main=[],[]
    for m in MODELS:
        keys=(*MAIN,"current_A","feedback_current_A","effect_q_mrad","effect_shaft_Nm",
              "drive_mrad","speed_rad_s","packet_current_A")
        common=set.intersection(*(set(e[m,z])for e in stats for z in data.KINDS))
        means.append(dict(model=m,parents=4096,seeds=len(seeds(m)),
              **{k:vec(m,k).mean()if k in common else ""for k in (*keys,*LOAD)}))
        if m in LINE and m!="joint":
            for k in MAIN:
                joint,other=vec("joint",k),vec(m,k)
                main.append(dict(model=m,metric=k,joint=joint.mean(),other=other.mean(),**interval(joint-other,105)))
    cols=list(dict.fromkeys(k for row in rows for k in row))
    full=[{k:r.get(k,"")for k in cols}for r in rows]
    sets=(full,seedrows,means,pairs,main,mechanism,force,state,null)
    count=list(map(len,sets))
    assert count==[576,1664,18,3360,105,720,448,1792,64],count
    for f,values in zip(outputs()[:-1],sets,strict=True):
        export(f,values)
    write(outputs()[-1],dict(counts=count,largest_difference=gap,lock=sha(FROZEN),
       groups={k:sha(files(k)[-1])for k in data.TEST},tables={f.name:sha(f)for f in outputs()[:-1]}))
    print(count,gap,flush=True)


def readout():
    frozen={(m,s,w):check(m,s,w)["sensor"]for m,s in PAIRS for w in WAVES}
    paths={}
    for j,w in enumerate(WAVES):
        a=WAVES[1-j]
        train,yt,dev=ak.inputs(a),ak.targets(a),ak.inputs(w)
        p={m+"_"+str(s):sensor.calibrated(train,yt,frozen[m,s,a],dev,frozen[m,s,w],"live") for m,s in PAIRS}
        p["nominal"]=sensor.calibrated(train,yt,None,dev,None,"nominal")
        f=P/f"readout_{w}.npz"
        save(f,**p)
        paths[w]=sha(f)
    write(P/"readout.json",dict(locked=sha(FROZEN),files=paths))
    table0,means=[],[]
    for w in WAVES:
        f=P/f"readout_{w}.npz"
        assert sha(f)==paths[w]
        guess=load(f)
        y=ak.targets(w)
        ak.measure(table0,w,"nominal",0,"calibrated",guess["nominal"],y)
        for m,s in PAIRS:
            for label,v in [("frozen",frozen[m,s,w]),("calibrated",guess[m+"_"+str(s)])]:
                ak.measure(table0,w,m,s,label,v,y)
                for idx,r in enumerate(table0[-3:]):
                    e=np.split(v-y,3)[idx].reshape(-1,3)
                    np.testing.assert_allclose(np.linalg.norm(e,axis=0)/np.sqrt(len(e)),
                        [r["drive_mrad"]*.001,r["speed_rad_s"],r["current_A"]],rtol=1.e-9,atol=1.e-12)
        for m in (*MODELS,"nominal"):
            for label in ("calibrated","frozen"):
                rows=[r for r in table0 if r["wave"]==w and r["method"]==m and r["mode"]==label]
                if rows:
                    assert len(rows)==3*(len(seeds(m))if m!="nominal"else 1)
                    means.append(dict(wave=w,model=m,mode=label,records=3,windows=sum(r["n"]for r in rows)*3//len(rows),
                         **{k:np.mean([a[k]for a in rows])for k in ["drive_mrad","speed_rad_s","current_A","last_mrad","peak_error_A"]}))
    assert len(table0)==630 and len(means)==74
    export(REPORT/"ak_trials.csv",table0)
    export(REPORT/"ak_means.csv",means)
    print(len(table0),len(means),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="truth":
        reference(sys.argv[2])
    elif sys.argv[1]=="score":
        score(sys.argv[2])
    elif sys.argv[1]=="report":
        report()
    elif sys.argv[1]=="ak":
        readout()
    else:
        raise ValueError(sys.argv[1])
