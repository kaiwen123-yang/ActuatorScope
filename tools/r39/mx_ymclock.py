"""Elapsed D57 software-clock tests, interleaved paths on the same system. Never schedules a termination time."""
from mx_ymcheck import *
from dx_contactctl import joint_contact
from mx_flow import free_gpu
from mx_ykexec import LABELS as KT
from mx_yqexec import LABELS as QT
from mx_yqbank import asset
DIRECTIONS={"K":("coarse","none","three"),"Q":("previous","coarse","hybrid")}
def cases():
    seed=np.random.default_rng(67621);out=[]
    for panel,pop in (("K",KK),("Q",QQ)):
        for j in range(len(pop)//72):
            for cat in range(4):
                for i in seed.choice(np.arange(cat,72,4),size=4,replace=False):
                    r,n=pop[j*72+i]
                    out.append((panel,r,n,list(seed.permutation(DIRECTIONS[panel]))))
    assert len(out)==96 and len(set((r,n)for p,r,n,q in out))==96
    return [out[i]for i in seed.permutation(len(out))]
def baseline(panel,r,i,mode):
    label="ref_wa"if mode=="previous"else mode
    graph,names=("ykexec",KT)if panel=="K"else ("yqexec",QT)
    d=np.load(verify(DIR/graph/tag(r,i))/"scores.npz")["y"]
    assert d.shape[:2]==(3,4)and d.shape[2]==len(names)
    x=d[:,:,names.index(label)];base=d[:,:,0]
    return base[0,0],x[0,0],int(joint_contact(x,base)["joint"].all())
def compare(durations):
    out=[]
    for p,arms in DIRECTIONS.items():
        for method in arms:
            a=[v for v in durations if v["panel"]==p and v["method"]==method]
            t=np.array([v["plan_ms"]for v in a])
            miss=sum(v["misses"]for v in a)
            def total(k):return sum(v[k]for v in a)
            stable=[v for v in a if v["ready"]and not v["misses"]]
            gaps=[v["action_umrad"]for v in stable]
            out.append(dict(panel=p,method=method,n=len(a),ready=total("ready"),used=total("used"),valid=len(stable),
                failures=miss,steps=64*len(a),late=int((t>275.).sum()),plan50=np.median(t),plan95=np.quantile(t,.95),
                plan_max=t.max(),tick_max=max(v["peak_ms"]for v in a),wire=max(v["wire_gap"]for v in a),
                score=max(v["score_gap"]for v in a),peak_plan_error=max(gaps)if gaps else "",task=total("task"),
                joint=total("joint"),high=total("high"),offline=total("offline"),offline_all=total("offline_all"),
                both=sum(v["offline_all"]*v["joint"]for v in a),
                gain_mN=float(np.mean([v["gain_mN"]for v in a])),missed_good=sum(v["offline"]*(1-v["joint"])for v in a)))
    return out
def run(out):
    created=now();banks=machines(("three","none"));load=now()-created
    rows=[];warm=[];masks=[];commands=[];chosen=[]
    with ThreadPoolExecutor(1)as w,ThreadPoolExecutor(18)as pool:
        for r,i in ((4280031,20),(4280032,28)):
            s=sw_sample(r,i)
            for mode in TRIALS:
                d,*_=identity(s,r,i,banks,mode,w,pool,False)
                warm.append(d)
        for ix,(p,r,i,order)in enumerate(cases()):
            s=sw_sample(r,i)
            for rank,kind in enumerate(order):
                free=free_gpu()
                d,z,y,u,miss=identity(s,r,i,banks,kind,w,pool,True)
                # Both the real dispatch and replay are finished before reading the archived controls.
                nom=offline(r,i,kind)
                base,planned,whole=baseline(p,r,i,kind)
                q=joint_contact(y,base);expected=joint_contact(planned,base)
                delta=float(abs(nom-z).max()*1.e6)if d["ready"]and not d["misses"]else ""
                rows.append(dict(panel=p,seq=ix,position=rank,**d,free_mb=free,action_umrad=delta,
                   task=int(q["task"]),joint=int(q["joint"]),high=int(q["over5"]),offline=int(expected["joint"]),
                   offline_all=whole,gain_mN=1000.*float(base[1]-y[1]),modeled_mN=1000.*float(base[1]-planned[1])))
                masks.append(miss);commands.append(u);chosen.append(z)
            print(ix,p,r,i,round(now()-created,2),flush=True)
    summary=compare(rows)
    export(out/"warm.csv",warm);export(out/"dispatch.csv",rows);export(out/"systems.csv",summary)
    np.savez(out/"commands.npz",cmd=commands,masks=masks,plans=chosen)
    result(dict(cases=len(rows),steps=len(rows)*64,elapsed=now()-created,
          load=load,ready=sum(v["ready"]for v in rows),lost=int(np.sum(masks)),warm=len(warm),
          max_wire=max(v["wire_gap"]for v in rows),max_error=max(v["score_gap"]for v in rows)))
def plan():
    f=list(S)+["mx_ymclock.py","mx_ykexec.py","mx_yqexec.py",DIR/"ymcheck/summary/done.json",
         DIR/"ykgrade/summary/done.json",DIR/"yqgrade/summary/done.json"]
    for p,r,i,_ in cases():
        if p=="K":
            f.extend(DIR/j/tag(r,i)/"done.json"for j in ("ykbase","ykplan","ykexec"))
        else:f.extend((asset(r,i),dest(r,i)/"done.json",DIR/"yqexec"/tag(r,i)/"done.json"))
    return {"clock":Task("mx_ymclock.py",files=tuple(f),cpu=21,gpu=11500)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
