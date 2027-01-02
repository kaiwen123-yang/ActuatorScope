"""Four interleaved two-decision controllers in identical single-condition software-clock runs."""
from taf_clock import METHODS,episode,launch,close
from mx_taeplan import FILES,DIR,TOP,ROOTS,Task,verify,result,export,os,sys,Path,np,tag
from tl_plant import pack
from tm_program import masks
CASES=tuple((r,i,(i//2+r%2)%2,(i//3)%2,2+2*((i//4)%2))for r in ROOTS for i in range(16,28))
F=FILES+("taf_clock.py","taf_parallel.py","ts_clock.py","mx_taeplan.py","mx_taeexec.py",
          TOP/"experiments/r39/taf_clock.md",DIR/"taeexec/summary/done.json",DIR/"taeplan/summary/done.json",
          *(DIR/f/tag(r,i)/"done.json"for f in ("taeplan","taeexec")for r,i,*_ in CASES))
def plan():return {"summary":Task("mx_tafrun.py",files=F,cpu=11)}
def sequence():
    for j in range(2):
        rng=np.random.default_rng(95197+j)
        for p in rng.permutation(len(CASES)):
            for m in rng.permutation(len(METHODS)):yield j,int(p),int(m)
def measure(out):
    pipe,p=launch();rows=[];history=[];cases=[]
    try:
        for k,m in enumerate(METHODS):
            episode(pipe,4980011,0,k%2,0,2,m,False,"fit",False)
        for index,(iteration,parent,mode) in enumerate(sequence()):
            c=CASES[parent];m=METHODS[mode]
            x,event=episode(pipe,*c,m)
            a=x["accepted"];u=x["timing"];pre=x["baseline"];y=x["score"]
            mask=masks(y,pre)
            rows.append(dict(index=index,repeat=iteration,subject=parent,root=c[0],parent=c[1],gain=c[2],noise=c[3],
               density=c[4],method=m,case=event,choice=int(x["chosen"]),accepted1=int(a[0]),accepted2=int(a[1]),
               both=int(a.all()),updated=int(x["used"][1]),missed=int(u[:,4].sum()),cycle_ms=1.e3*u[:,3].max(),
               finish1=x["finish"][0],finish2=x["finish"][1],receive1=x["got"][0],receive2=x["got"][1],
               first_calc=x["cost"][0],second_calc=x["cost"][1],
               task=int(mask["task"]),full=int(mask["full"]),high=int(mask["high"]),
               realized_mm=pre[1]-y[1],timely_mm=pre[1]-x["ideal"][1],gap=float(x["gap"]),score_gap=float(x["score_gap"])))
            cases.append((iteration,parent,mode));history.append(x)
            print(index,m,event,*(round(z,2) for z in x["finish"]),flush=True)
    finally:close(pipe,p)
    v=pack(history);key=np.asarray(cases)
    np.savez(out/"trace.npz",cases=key,**v)
    export(out/"cases.csv",rows);table=[]
    for j,m in enumerate(METHODS):
        ix=np.flatnonzero(key[:,2]==j)
        a=v["accepted"][ix];parents=key[ix,1]
        accepted=a.all(1)
        data=[rows[u]for u in ix]
        block=dict(method=m,n=len(ix),parents=len(CASES),both=int(accepted.sum()),
            twice=int(sum(accepted[parents==u].all()for u in range(len(CASES)))),
            later_only=sum(q["case"]=="late_only"for q in data),first_only=sum(q["case"]=="first_only"for q in data),
            hold=sum(q["case"]=="hold"for q in data),missed=sum(q["missed"]for q in data),
            maximum_ms=max(q["cycle_ms"]for q in data),task=sum(q["task"]for q in data),
            full=sum(q["full"]for q in data),high=sum(q["high"]for q in data),
            actual_mm=np.mean([q["realized_mm"]for q in data]),timely_mm=np.mean([q["timely_mm"]for q in data]))
        for slot in (0,1):
            t=v["finish"][ix,slot]
            table.append(dict(**block,stage=slot,accepted=int(a[:,slot].sum()),
                 compute_ms50=np.median(v["cost"][ix,slot]),complete_ms50=np.median(t),
                 complete_ms95=np.quantile(t,.95),complete_max=t.max()))
    export(out/"times.csv",table)
    result(dict(n=len(rows),cycles=len(rows)*48,parents=len(CASES),missed=sum(q["missed"]for q in rows),
          gap=float(v["gap"].max()),score_gap=float(v["score_gap"].max())))
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]))
