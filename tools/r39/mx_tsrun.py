"""Interleaved first/second true wall-clock integration; the fallback always stays in the denominator."""
from ts_clock import launch,episode,close
from mx_tqexec import F,ALL
from mx_tqplan import ROOTS,SPEC,DIR,TOP,Task,verify,dep,result,tag,Path,os,sys,plant,json,np,export
from tm_program import masks
from tl_plant import pack
from pathlib import Path
from mx_tlfit import seed
CASES=tuple((r,i,(i//2+r%2)%2,(i//8)%2,2+2*((i//4)%2))for r in ROOTS for i in range(8,24))
MODES=(("neural",False),("neural",True),("classic",True))
FILES=tuple(dict.fromkeys(F+("mx_tqexec.py","ts_clock.py","mx_tsrun.py","mx_tmdev.py",
              TOP/"experiments/r39/ts_clock.md",DIR/"tqexec/summary/done.json",
              *(DIR/k/tag(r,i)/"done.json"for k in ("tqplan","tqexec") for r,i,*_ in CASES))))
def ordering():
    for t in range(2):
        rng=np.random.default_rng(90841+t)
        for k in rng.permutation(len(CASES)):
            for j in rng.permutation(len(MODES)):
                yield int(t),int(k),int(j)
def warm(pipe):
    for k,z in enumerate(MODES):
        r=4860011;i=5
        episode(pipe,r,i,k%2,0,2,*z,timed=False,group="fit",inspect=False)
def baseline(r,i,h,rep,den):
    with np.load(verify(DIR/"tqexec"/tag(r,i))/"actual.npz")as f:
        return f["y"][SPEC.index((h,rep,den))]
def measure(out,condition):
    seed(90844);pipe,proc=launch();results=[];keys=[];notes=[]
    try:
        warm(pipe)
        for order,(trial,subject,method)in enumerate(ordering()):
            r,i,h,rep,den=CASES[subject];rule,pair=MODES[method]
            a,name=episode(pipe,r,i,h,rep,den,rule,pair)
            q=baseline(r,i,h,rep,den);truth=masks(a["score"],q[0]);ideal=q[ALL.index(rule+"_twice")]
            b=dict(order=order,trial=trial,subject=subject,root=r,parent=i,increase=h,repeat=rep,density=den,method=method,
                  active=name,accepted1=int(a["accepted"][0]),accepted2=int(a["accepted"][1]),
                  move1=int(a["used"][0]),move2=int(a["used"][1]),done1_ms=a["finish"][0],done2_ms=a["finish"][1],
                  collect1_ms=a["ready"][0],collect2_ms=a["ready"][1],
                  setup_ms=a["setup"],missed=int(a["timing"][:,4].sum()),latest_ms=1000.*a["timing"][:,3].max(),
                  task=int(truth["task"]),joint=int(truth["full"]),high=int(truth["high"]),gain_mm=q[0,1]-a["score"][1],
                  ideal_mm=q[0,1]-ideal[1],gap=a["gap"],score_gap=a["scoregap"])
            notes.append(b);results.append(a);keys.append((trial,subject,method))
            print(order,method,name,b["missed"],round(b["done1_ms"],3),round(b["done2_ms"],3),flush=True)
    finally:close(pipe,proc)
    d=pack(results);idx=np.stack(keys)
    np.savez(out/"samples.npz",**d,idx=idx)
    export(out/"episodes.csv",notes);summary=[]
    for j,(rule,par)in enumerate(MODES):
        ids=np.flatnonzero(idx[:,2]==j);x=[notes[k]for k in ids]
        timing=d["timing"][ids]*1000.
        both=d["accepted"][ids].all(-1)
        same=sum(bool(both[idx[ids,1]==s].all())for s in range(len(CASES)))
        base=dict(condition=condition,method=j,rule=rule,parallel=int(par),episodes=len(ids),parents=len(CASES),
             cycles=timing.shape[0]*48,missed=sum(q["missed"]for q in x),cycle99_ms=np.quantile(timing[:,:,3],.99),
             max_ms=timing[:,:,3].max(),both=int(both.sum()),every=same,task=sum(v["task"]for v in x),
             joint=sum(v["joint"]for v in x),high=sum(v["high"]for v in x),gain_mm=np.mean([v["gain_mm"]for v in x]),
             if_on_time_mm=np.mean([v["ideal_mm"]for v in x]))
        for t in range(2):
            end=d["finish"][ids,t];wait=d["ready"][ids,t]
            summary.append(dict(**base,stage=t,accept=int(d["accepted"][ids,t].sum()),moved=int(d["used"][ids,t].sum()),
              calculate50=np.median(d["compute"][ids,t]),finish50_ms=np.median(end),finish95_ms=np.quantile(end,.95),
              finish_max_ms=end.max(),received50_ms=np.median(wait),received95_ms=np.quantile(wait,.95)))
    export(out/"timing.csv",summary)
    result(dict(condition=condition,episodes=len(notes),parents=len(CASES),cycles=len(notes)*48,
          cmd_gap=max(t["gap"]for t in notes),score_gap=max(t["score_gap"]for t in notes),methods=MODES))
def plan():return {"summary":Task("mx_tsrun.py",("concurrent",),files=FILES,cpu=3)}
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]),sys.argv[1])
