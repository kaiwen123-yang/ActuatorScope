"""Summarize all repeated future-change episodes. Keep the old failure set separate."""
from base39 import *
import ramp_run39 as engine
from ramp_run39 import BASIC,METHODS,WIDTH,TAGS,KINDS,REPS,ROOT,R,FINAL,original,sim
from jobs39 import job,run

FIELDS=("qualified_mrad","gain_mrad","bad","harmed","altered","large","grid_peak_Nm",
        "positive_peak_Nm","observed_peak_Nm","grid_peak_A","upper_025","over_1")
CHECK=R/"ramp_verified.json"


def choose(q,route):
    # Named policy index per arm; routing is constant across noise repeats for the same history.
    n=len(route)
    assert q.shape[:3]==(REPS,4,n)
    return q[:,route,np.arange(n)]


def rows(tag,j):
    origin=original.get(tag,"main")
    before=original.get(tag,"dev")
    original_delta=origin["cost"][j,:,:,11]-before["cost"][j,:,:,11]
    selected=original_delta>.25
    route,_=engine.proposal(tag,j)
    frozen=read(FINAL)
    cells=[]
    history=[]
    all_raw={}
    full=[]
    for duration in WIDTH:
        assert frozen["records"][engine.files(tag,j,duration)[1].name]==sha(engine.files(tag,j,duration)[1])
        run=engine.verify(tag,j,duration)
        for ix,m in enumerate(METHODS):
            s=np.full(1024,ix,int)if ix<4 else route[ix-4]
            x=choose(run["change"],s)
            g=x[...,0]
            actual=choose(run["first"],s)
            triggered=actual>=0
            high=x[...,11]
            if duration==0 and m=="strict15":
                np.testing.assert_allclose(high,original_delta,rtol=0.,atol=1.e-9)
            risk=(x[...,1:]>sim.EPS).any(-1)
            if not duration:
                all_raw[m]=x.copy()
            gain=np.where(risk,0.,g)
            event=lambda v:v.reshape(REPS,512,2).any(2)
            parent=event(triggered)
            exposed=event(triggered&risk)
            tail=high>.25
            summary=dict(group=tag,driver=KINDS[j],method=m,duration_ms=duration,
                   parents=512,arms=g.size,fired=int(parent.sum()),exposed=int(exposed.sum()),
                   qualified_mrad=gain.mean(),gain_mrad=g.mean(),bad=event(risk).mean(),
                   harmed=event(g< -sim.EPS).mean(),altered=parent.mean(),
                   large=event((x[...,1:]>.01).any(-1)).mean(),grid_peak_Nm=high.mean(),
                   positive_peak_Nm=high.clip(min=0.).mean(),observed_peak_Nm=x[...,3].mean(),grid_peak_A=x[...,9].mean(),
                   upper_025=int(tail.sum()),over_1=int((high>1.).sum()),max_rise=high.max(),
                   worst_arm=g.min(),changed_by_width=int((abs(x-all_raw[m])>1.e-8).any(-1).sum()),
                   early=int((s!=0).sum())if ix>3 else "")
            cells.append(summary)
            full.append((duration,m,event(tail).any(0)))
            for r,q in zip(*np.where(selected),strict=True):
                history.append(dict(group=tag,driver=KINDS[j],method=m,duration_ms=duration,
                        parent=q//2,arm=q%2,repeat=r,prior=original_delta[r,q],rise=high[r,q],
                        gain=g[r,q],bad=int(risk[r,q]),changed=int(triggered[r,q]),
                        selected=BASIC[s[q]],peak_tick=choose(run["peak"],s)[r,q]))
    return cells,history,full


def report():
    out=[]
    critical=[]
    seen={}
    for k in TAGS:
        for j in range(4):
            a,b,c=rows(k,j)
            out.extend(a)
            critical.extend(b)
            for w,m,f in c:
                key=k,w,m
                seen[key]=seen.get(key,np.zeros(512,bool))|f
            print(k,j,len(b),flush=True)
    summary=[]
    for m in METHODS:
        for w in WIDTH:
            key=lambda q:q["duration_ms"]==w and q["method"]==m
            selected=list(filter(key,critical))
            group=list(filter(key,out))
            assert len(selected)==88 and len(group)==8
            f=sum(x["fired"]for x in group)
            e=sum(x["exposed"]for x in group)
            r=dict(method=m,duration_ms=w,parents=1024,arms=65536,
                 fired=f,exposed=e,conditional=e/f if f else "",
                 **{v:np.mean([x[v]for x in group])for v in FIELDS[:-2]},
                 **{v:sum(x[v]for x in group)for v in FIELDS[-2:]},
                 max_rise=max(x["max_rise"]for x in group),min_gain=min(x["worst_arm"]for x in group),
                 affected_parents=sum(int(seen[k,w,m].sum())for k in TAGS),
                 old_88_count=sum(x["rise"]>.25 for x in selected),
                 old_88_mean=np.mean([x["rise"]for x in selected]),
                 old_88_peak=max(x["rise"]for x in selected),old_88_changed=sum(x["changed"]for x in selected))
            if m=="strict15"and w==0:
                assert r["upper_025"]==r["old_88_count"]==88 and r["affected_parents"]==8
            summary.append(r)
    assert len(critical)==2112 and len(out)==192 and len(summary)==24
    for name,items in (("conditions",out),("old",critical),("summary",summary)):
        export(R/("ramp_"+name+".csv"),items)
    write(CHECK,dict(prior=sha(FINAL),source={**engine.source(),**signed(__file__)},parents=1024,
         anchors=88,total=read(FINAL)["executed"],routes=len(critical)))
    print(len(summary),len(critical),read(FINAL)["executed"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    elif sys.argv[1]=="test":
        trial=engine.verify("loop6",3,0)
        picks=np.arange(1024)%4
        for q in trial.values():
            expected=np.stack([q[:,p,i]for i,p in enumerate(picks)],1)
            np.testing.assert_array_equal(choose(q,picks),expected)
        print("all routing fields",len(trial),flush=True)
    else:
        work=[job("summary",["ramp_score39.py","report"],[R/f"ramp_{k}.csv"for k in
                 ("conditions","old","summary")]+[CHECK],sources=[Path(engine.__file__),*engine.STATIC],
                 inputs=[FINAL,ROOT/"first/frozen.json"])]
        run("rampscore",work,dict(cpu=1,gpu=1),check="--check"in sys.argv)
