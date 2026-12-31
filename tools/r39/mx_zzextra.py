"""Time every parent omitted from the original 48, preserving the first panel, without selection."""
import mx_zzclock as original
from mx_zzclock import TF,ROOTS,DIR,tag,Task,verify,export
from mx_flow import result,dep
from pathlib import Path
import numpy as np,os,sys,json,csv
def rest():
    used={k for k,_ in original.cases()}
    all_keys=[(r,i)for r in ROOTS for i in range(72)if (r,i)not in used]
    assert len(all_keys)==96
    rng=np.random.default_rng(57002)
    return [(all_keys[j],rng.permutation(("ABC","rolling")).tolist())for j in rng.permutation(len(all_keys))]
def extended(out):
    # Identical warm-up and control code. Only sampling order and the reported denominator change.
    cases=rest()
    original.cases=lambda:cases
    original.result=lambda d:result(dict(d,seed=57002,n=96))
    original.run(out)
def close(out):
    sources=(verify(DIR/"zzclock/stream"),dep("more"))
    groups=[list(csv.DictReader(open(p/"systems.csv")))for p in sources]
    table=[];modes=("ABC","rolling")
    for name,pan in [("first",groups[0]),("additional",groups[1]),("combined",sum(groups,[]))]:
        for mode in modes:
            rows=[r for r in pan if r["mode"]==mode]
            n=len(rows);ids={(int(t["root"]),int(t["parent"]))for t in rows}
            assert len(ids)==n
            if name=="combined":assert ids=={(r,i)for r in ROOTS for i in range(72)}
            col=lambda k:np.array([float(t[k])for t in rows])
            diff=[float(t["change_rad"])for t in rows if t["change_rad"]]
            table.append(dict(set=name,mode=mode,n=n,ticks=n*64,
                **{k:int(col(k).sum())for k in ("ready","active","misses","raw_joint","task","joint","large","over5","cpu_12","joint_cpu12")},
                p50=np.median(col("plan_ms")),p95=np.quantile(col("plan_ms"),.95),max_ms=max(col("plan_ms")),
                slow_tick_ms=max(col("max_ms")),max_gate_ms=max(col("gate_ms")),max_cut_ms=max(col("cut_ms")),
                mean_gain_N=col("slide_N").mean(),matched=len(diff),above_1urad=int((np.array(diff)>1.e-6).sum())))
    export(out/"combined.csv",table)
    d=[json.loads((p/"result.json").read_text())for p in sources]
    result(dict(n=144,observations=sum(a["measured"]for a in d),replayed=sum(a["replayed"]for a in d),
                max_gap=max(a["max_gap"]for a in d),seeds=[a["seed"]for a in d]))
def plan():
    f=TF+("mx_zzclock.py","mx_zytrial.py","qx_stats.py",DIR/"zzclock/stream/done.json")
    refs=tuple(t for (r,i),_ in rest()for t in (DIR/"zxtrial"/tag(r,i)/"done.json",
           DIR/"zxtrial"/("act"+tag(r,i))/"done.json",DIR/"zytrial"/tag(r,i)/"done.json"))
    return {"more":Task("mx_zzextra.py",("more",),files=f+refs,gpu=9500),
            "combined":Task("mx_zzextra.py",("join",),("more",))}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="more":extended(out)
    else:close(out)
