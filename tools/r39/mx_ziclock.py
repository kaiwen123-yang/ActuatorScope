"""Real-time two-stage execution with a signed early bank and a k=24 posterior choice."""
from zi_stream import *
from zk_io import plant
from mx_zipre import IFILES,ALL,tag,DIR,Task,verify,result,export
from mx_zgclock import panels
from pathlib import Path
import os,sys
def cases():
    sample=[q for q,_ in panels()]
    rng=np.random.default_rng(57901)
    return [(sample[j],rng.permutation(("nominal1","pre1")).tolist())for j in rng.permutation(len(sample))]
def check(out):
    bundle=initialize();m,w=bundle[:2];posterior=ensemble("joint")
    rows=[];error=[];preflight=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(15)as pool:
        s=sw_sample(4130011,0)
        for rule in ("nominal1","pre1"):
            d,*_=timed(s,4130011,0,bundle,posterior,rule,worker,pool,False)
            preflight.append(float(d["total_ms"]))
        for (r,i,group),order in cases():
            s=sw_sample(r,i)
            q=tag(r,i)
            prior=np.load(verify(DIR/"zipre"/q)/"moves.npz")
            outcome=np.load(verify(DIR/"zipre"/("s"+q))/"scores.npz")["y"]
            for mode in order:
                row,y,z,cmd,suggestion=timed(s,r,i,bundle,posterior,mode,worker,pool)
                assert row["tap"]==0
                h=ALL.index(mode);B=outcome[0,0,0]
                diff=abs(suggestion-prior["u"][0,h-7]).max()
                if not row["misses"]:
                    u=episode(s,m,w,r,i,0,wrap(z))
                    error.append(max(abs(u["cmd"]-cmd).max(),abs(u["y"]-y).max()))
                    assert row["chosen"]==(int(prior["choice"][0])if mode=="pre1"else 0)
                status=joint_contact(y,B);gain=B[1]-y[1]
                active=bool(row["active"]and not row["misses"])
                original=joint_contact(outcome[:,:,h],outcome[:,:,0])["joint"]
                rows.append(dict(r=r,i=i,panel=group,**row,gain_N=gain,task=int(active and status["task"]),
                       joint=int(active and status["joint"]),over5=int(status["over5"]),
                       large=int(active and status["joint"]and gain>.01),gap_rad=diff,
                       joint12=int(original.all()),retained=int(original.all()and active and status["joint"])))
            print("observed",r,i,len(rows),flush=True)
            plant.robot.cache_clear()
    assert max(error,default=0.)<1.e-7
    export(out/"records.csv",rows)
    totals=[]
    for mode in ("nominal1","pre1"):
        a=[q for q in rows if q["panel"]=="panel"and q["mode"]==mode]
        get=lambda k:np.array([z[k]for z in a])
        totals.append(dict(method=mode,n=len(a),ticks=len(a)*64,
                **{k:int(get(k).sum())for k in ("ready","active","misses","task","joint","large","over5","joint12","retained")},
                p50_ms=np.median(get("total_ms")),p95_ms=np.quantile(get("total_ms"),.95),
                bank_p50=np.median(get("candidate_ms")),tail_p50=np.median(get("tail_ms")),
                tail_p95=np.quantile(get("tail_ms"),.95),max_tick=get("max_tick").max(),
                max_gap=get("gap_rad").max(),changed=int((get("gap_rad")>1.e-6).sum())))
    export(out/"comparison.csv",totals)
    result(dict(panels=24,witnesses=2,count=len(rows),replayed=len(error),max_gap=float(max(error,default=0.)),
                 warmup_ms=preflight))
def plan():
    f=IFILES+("zi_stream.py","mx_zgclock.py","mx_zghold.py",DIR/"zipre/summary/done.json")
    refs=tuple(DIR/"zipre"/(p+tag(r,i))/"done.json"for (r,i,z),_ in cases()for p in ("","s"))
    return {"time":Task("mx_ziclock.py",files=f+refs,gpu=9000)}
if __name__=="__main__":check(Path(os.environ["MX_OUT"]))
