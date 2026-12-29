"""Explicit full-prefix estimator and before-execution consensus tests on the same MX8 roots."""
from mx_inverse import *
from mx_flow import write
from time import perf_counter

NAMES=("full3_corrected","warm","two_density","diverse")
def solve(q,u,y,z,rounds):
    assert len(y)==len(u) and len(y) in (15,32)
    for _ in range(rounds):
        ref,J=library(q,u,z)
        z=project(y,ref,J,size=len(y),theta=z)["z"]
    return z

def consensus(d,theta,candidates):
    # Replay submitted commands on each estimated system. No per-arm measured future or truth.
    out=[]
    for i,z in enumerate(theta):
        for sub in ((2,4) if i<2 else (2,)):
            sim,_=replay(d["q0"],z,d["commands"][:d["length"]],keep=True)
            snap=sim.state()
            sim.sub=sub
            out.append(np.array([run_trial(sim,snap,d,action) for action in candidates]))
    a=np.array(out)
    doses=[]
    for k in (4,len(a)):
        val=a[:k]
        allowed=(val[:,:,1:]<=val[:,:1,1:]+1.e-7).all(axis=(0,2))
        gain=val[:,:1,0]-val[:,:,0]
        utility=gain.min(0)
        legal=allowed&(utility>1.e-7)
        j=np.argmax(np.where(legal,utility,0.))
        doses.append(candidates[j])
    return np.stack(doses)

def fit(start,out):
    old=verify(DIR/"inverse"/f"h{start}")
    prior=verify(DIR/"inverse"/f"lock{start}")
    with np.load(old/"history.npz")as z:tape=dict(z)
    with np.load(prior/"plan.npz")as z:prev=dict(z)
    np.testing.assert_array_equal(tape["iter3"],tape["full3"])
    plans=[];counts=[]
    for i in range(start,start+BLOCK):
        for ph,side in ((0,0),(0,1),(1,0),(1,1)):
            ix=4*(i-start)+2*ph+side
            d={k:a[ix]for k,a in tape.items()}
            hist,_=prefix(ROOT_D,i,ph,side)
            u=hist["u"];y=hist["y"]
            np.testing.assert_array_equal(y[:10],d["y"])
            np.testing.assert_array_equal(d["commands"][:len(u)],u)
            # Use all measurements, including the packet at the branch boundary.
            v=prev["theta"][ix]
            z1=solve(d["q0"],u,y,ZERO13.copy(),3)
            z2=solve(d["q0"],u,y,v[TYPES.index("response")],2)
            first=proposed(d,z1);second=proposed(d,z2)
            bank=[np.zeros((4,6))]
            for p in (first,second):
                for scale in (1.,.5,.25,.125):
                    if np.any(p["command"]):bank.append(p["command"]*scale)
            ensemble=[z1,z2,v[TYPES.index("response")],v[TYPES.index("iter3")]]
            x1,x2=consensus(d,ensemble,bank)
            plans.append(dict(theta=np.stack([z1,z2]),cmd=np.stack([first["command"],second["command"],x1,x2]),
                predicted=np.stack([first["estimated"],second["estimated"]]),
                base=np.stack([first["nominal"],second["nominal"]])))
            counts.append(first["trials"]+second["trials"]+len(bank)*6)
            plant.robot.cache_clear()
        print(i,flush=True)
    a={k:np.stack([row[k] for row in plans])for k in plans[0]}
    assert np.max(abs(a["theta"][:,0]-tape["iter3"]))>1.e-5
    save(out/"long.npz",**a)
    result(dict(start=start,lengths=sorted(set(map(int,tape["length"]))),calls=int(sum(counts))))

def check(start,out):
    with np.load(verify(DIR/"inverse"/f"h{start}")/"history.npz")as z:tape=dict(z)
    with np.load(dep(f"fit_{start}")/"long.npz")as z:plan_data=dict(z)
    rows=[]
    for i in range(start,start+BLOCK):
        for ph,side in ((0,0),(0,1),(1,0),(1,1)):
            ix=4*(i-start)+2*ph+side
            d={k:a[ix]for k,a in tape.items()}
            _,obj=prefix(ROOT_D,i,ph,side);snap=obj.state()
            refined=scenario(ROOT_D,i,"brake",side).arm(4)
            refs=[run_trial(arm,snap,d,np.zeros((4,6)))for arm in (obj,refined)]
            for idx,name in enumerate(NAMES):
                u=plan_data["cmd"][ix,idx]
                a,b=[run_trial(arm,snap,d,u) for arm in (obj,refined)]
                bad=(a[1:]-refs[0][1:]).max()>1.e-7
                finebad=(b[1:]-refs[1][1:]).max()>1.e-7
                gain=refs[0][0]-a[0];fine=refs[1][0]-b[0]
                value=dict(parent=i,phase=ph,side=side,method=name,change=int(np.any(u)),base=refs[0][0],
                        gain=gain,charge=int(bad),finebad=int(finebad),fine=fine,
                        added_I_rms=float(np.max(a[1:7]-refs[0][1:7])),
                        added_T_rms=float(np.max(a[7:13]-refs[0][7:13])),
                        added_I_peak=float(np.max(a[13:19]-refs[0][13:19])),
                        added_T_peak=float(np.max(a[19:25]-refs[0][19:25])))
                if idx<2:
                    value.update(mass_g=abs(.4+.2*plan_data["theta"][ix,idx,0]-(.24,.56)[side])*1000,
                        init=abs(plan_data["base"][ix,idx,0]-refs[0][0]))
                else:value.update(mass_g="",init="")
                rows.append(value)
    export(out/"observed.csv",rows)
    result(dict(rows=len(rows)))

def close(out):
    full=[];past=[]
    for i in range(0,COUNT,BLOCK):
        for records,path in ((full,dep(f"score_{i}")/"observed.csv"),
                (past,verify(DIR/"inverse"/f"score_{i}")/"outcomes.csv")):
            with path.open()as f:records.extend(list(csv.DictReader(f)))
    # One common action denominator. The earlier, duplicate 'full3' is explicitly excluded.
    records=[]
    for method in (*TYPES[:-1],*NAMES):
        a=sorted([r for r in (full if method in NAMES else past) if r["method"]==method],
                 key=lambda x:tuple(int(x[k]) for k in ("parent","phase","side")))
        assert len(a)==512
        col=lambda k:np.array([float(r[k])for r in a])
        cur=method in NAMES
        change=col("change")>0
        base=col("base" if cur else "baseline")
        gain=col("gain");fine=col("fine" if cur else "fine_gain")
        bad=(col("charge")>1.e-7)|(col("finebad" if cur else "fine_charge")>1.e-7)
        both=(gain>1.e-7)&(fine>1.e-7)&~bad
        def reduce(x):return x.reshape(COUNT,4).mean(1)
        units=reduce(gain)
        vals=dict(method=method,parents=COUNT,n=len(a),changed=int(change.sum()),both=int(both.sum()),
              bad=int(bad.sum()),worse=int((gain< -1.e-7).sum()),base=base.mean(),mean_gain=gain.mean(),
              qualified_gain=(gain*~bad).mean(),all_four_good=int((reduce(both)==1).sum()),
              any_bad=int((reduce(bad)>0).sum()),worst=gain.min(),se=units.std(ddof=1)/np.sqrt(COUNT),
              mass_MAE_g=col("mass_g").mean() if a[0]["mass_g"] else "",
              base_mae=col("init" if cur else "init_err").mean() if a[0]["mass_g"] else "")
        records.append(vals)
    for v in records:
        h=student.ppf(1-.025/len(records),COUNT-1)*v["se"]
        v.update(low=v["mean_gain"]-h,high=v["mean_gain"]+h)
    export(out/"recovered.csv",records)
    result(dict(legs=len(full),prior_rows=len(past),duplicate=512,
        calls=sum(json.loads((dep(f"fit_{i}")/"result.json").read_text())["calls"]for i in range(0,COUNT,BLOCK))))

def plan():
    verify_graph("inverse",True)
    files=SOURCES+("mx_inverse.py","mx_space.py","mx_counts.py",DIR/"inverse/summary/done.json")
    jobs={f"fit_{i}":Task("mx_longid.py",("fit",i),files=files) for i in range(0,COUNT,BLOCK)}
    lock=tuple(jobs)
    for i in range(0,COUNT,BLOCK):
        jobs[f"score_{i}"]=Task("mx_longid.py",("check",i),lock)
    jobs["summary"]=Task("mx_longid.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    elif sys.argv[1]=="fit":fit(int(sys.argv[2]),out)
    else:check(int(sys.argv[2]),out)
