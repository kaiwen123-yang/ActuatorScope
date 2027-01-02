from mx_tdgplan import (F,POP,DIR,Path,os,sys,np,json,Task,verify,dep,result,export,tag,NAMES,RULES,SPEC)
from mx_tagexec import replay,KEYS
from tdd_wave import LABELS,TYPE,assess
from tt_columns import statistics
from tc_score import paired,holm
TESTS=(("supported","transfer"),("supported","initial"),("supported","classic4"),("no_dead","transfer"),
       ("supported","no_dead"),("transfer","initial"))
def plan():
    f=F+(DIR/"tdgplan/summary/done.json",)
    q={tag(r,i):Task("mx_tdgscore.py",(r,i),files=f+(DIR/"tdgplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tdgscore.py",("summary",),tuple(q));return q
def run(r,i,d,w,group="dev",spec=SPEC):
    x,c=replay(r,i,d,group,spec)
    e,g,q=assess(r,i,group,w)
    return dict(**x,**e),dict(**c,wave_gap=g,impulse_N=q)
def grade(data,pop=POP):
    y=data["y"];z=data["results"];b=data["accuracy"]
    t=statistics(y,NAMES,pop,TESTS,3)
    assert z.shape==(len(pop),2,len(RULES),3,8)
    assert all(np.isfinite(q).all()for q in (y,z,b))
    t["estimates"]=[];t["forecast"]=[];t["paired"]=[];primary=[]
    roots=np.asarray(pop)[:,0]
    for j,k in enumerate(RULES):
        p=dict(zip(KEYS,b[:,:,j].mean((0,1))))
        p["past_peak"]=int(b[:,:,j,-1].any(1).sum())
        t["estimates"].append(dict(method=k,n=len(pop),**p))
        for h,c in enumerate(("P1","P2")):
            for l,kind in enumerate(TYPE):
                t["forecast"].append(dict(controller=c,method=k,outcome=kind,n=len(pop),
                        **dict(zip(LABELS,z[:,h,j,l].mean(0)))))
    for l,r in TESTS:
        for h,c in enumerate(("P1","P2")):
            for j,k in enumerate(TYPE):
                for field in ("shaft_mNm","load_N","speed_mrad_s"):
                    m=LABELS.index(field)
                    diff=z[:,h,RULES.index(r),j,m]-z[:,h,RULES.index(l),j,m]
                    v=dict(controller=c,left=l,right=r,kind=k,field=field,
                           **paired(diff,np.arange(len(pop)),roots,True))
                    t["paired"].append(v)
                    if (l,r)in TESTS[:2]and field=="shaft_mNm"and k=="action":primary.append(v)
    assert len(primary)==4;holm(primary)
    return t
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[];meta=[]
        for r,i in POP:
            p=dep(tag(r,i))
            with np.load(p/"actual.npz")as f:rows.append(dict(f))
            meta.append(json.loads((p/"result.json").read_text()))
        t=grade({k:np.stack([b[k]for b in rows])for k in rows[0]})
        for k,v in t.items():export(out/(k+".csv"),v)
        result(dict(parents=len(POP),physical=len(POP)*10,control=len(POP)*len(SPEC)*len(NAMES),
            executions=sum(q["calls"] for q in meta),gap=max(max(q["gap"],q["wave_gap"])for q in meta)))
    else:
        r,i=map(int,sys.argv[1:])
        p=verify(DIR/"tdgplan"/tag(r,i))
        with np.load(p/"plans.npz")as f:d=dict(f)
        with np.load(p/"waves.npz")as f:w=dict(f)
        a,c=run(r,i,d,w);np.savez(out/"actual.npz",**a);result(c)
