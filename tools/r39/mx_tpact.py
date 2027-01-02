"""Independent execution: never construct, modify or tune a direction from its outcome."""
from mx_tpplan import (FILE,TOP,DIR,Task,POP,ROOTS,tag,asset,retrieve,verify,dep,result,export,
                       Path,os,sys,plant,sw_sample,T,NAMES,json,np)
from zk_io import load_control,weigh,episode
from zk_solve import wrap
from yc_feedback import evaluate
from tc_score import evaluate as paired,save
LABELS=("hold","wide","short","fraction","wa",*NAMES)
TESTS=(("cone_small","tiny"),("cone","coarse"),("equal_new","equal_old"),("cone_small","nodual_small"),
       ("cone_small","coarse"),("cone","no_model"),("coarse","wa"))
SOURCE=FILE+("mx_tpplan.py","mx_tpact.py","tc_score.py","zk_io.py","yc_feedback.py","zk_solve.py",
             DIR/"tpplan/summary/done.json")
def run(r,i,d,m,weights):
    s=sw_sample(r,i);ys=[];amp=[];act=[];n=0;gap=0.;check=0.;drift=[]
    for j,w in enumerate(weights):
        w=w[0]
        for rep in (0,1):
            for l,den in enumerate((2,4)):
                h=j*2+l;memo={};a=[];inc=[];bound=[];traces=[]
                for u in d["reference"][h]:
                    key=u.tobytes()
                    if key not in memo:
                        q=episode(s,m,w,r,i,0,wrap(u),sub=den,rep=rep)
                        if not memo:hold=q["cmd"]
                        np.testing.assert_array_equal(q["cmd"][:25],d["cmd"][h])
                        np.testing.assert_array_equal(q["cmd"][:30],hold[:30])
                        memo[key]=q["y"];n+=1
                    a.append(memo[key])
                start=d["alpha"][h];R=d["raw"][h].astype(float)
                assert abs(np.max(abs(T@start[-1]))-np.max(abs(T@start[-2])))<1.e-11
                group={}
                for v,H in zip(start,d["H"][h],strict=True):
                    z=(T@v).reshape(39,6);key=(v.tobytes(),H.tobytes())
                    if key not in group:
                        q=evaluate(s,m,w,r,i,0,den,rep,z,H,R)
                        group[key]=q;n+=1
                    q=group[key]
                    gap=max(gap,float(abs(q["cmd"][:30]-hold[:30]).max()))
                    check=max(check,float(q["bounds"]-abs(z).max()))
                    inc.append(abs(z).max());bound.append(abs(q["cmd"]-hold).max());a.append(q["y"])
                    traces.append(np.sqrt(np.mean((q["cmd"][25:]-hold[25:]-z)**2)))
                amp.append(inc);act.append(bound);ys.append(a);drift.append(traces)
    plant.robot.cache_clear()
    assert gap==0. and check<1.e-9 and np.isfinite(ys).all()
    return dict(y=np.stack(ys),plan=np.stack(amp),actual=np.stack(act),drift=np.stack(drift)),dict(
                root=r,parent=i,calls=n,gap=gap,over=check)
def plan():
    jobs={tag(r,i):Task("mx_tpact.py",(r,i),files=SOURCE+(asset(r,i),))for r,i in POP}
    jobs["summary"]=Task("mx_tpact.py",("summary",),tuple(jobs));return jobs
def grade(out):
    meta=[];values=[]
    for r,i in POP:
        p=dep(tag(r,i));meta.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"tested.npz")as f:values.append(dict(f))
    v={k:np.stack([d[k]for d in values])for k in values[0]}
    y=v["y"];results=paired(y,LABELS,POP,TESTS)
    # Compact per-parent primary endpoints, with full-precision global and stratum estimates.
    keys=("root","parent","method","task","joint","large","high","cells","slide_mN","worst_pct")
    results["parents"]=[{k:(round(t[k],9)if k in ("slide_mN","worst_pct")else t[k])for k in keys}for t in results["parents"]]
    rows=[]
    for j,k in enumerate(NAMES):
        x=v["plan"][...,j];b=v["actual"][...,j]
        rows.append(dict(method=k,n=x.size,nonzero=int((x>1.e-12).sum()),peak_urad=x.max()*1.e6,avg_urad=x.mean()*1.e6,
                         real_peak_urad=b.max()*1.e6,real_avg_urad=b.mean()*1.e6,drift_urad=v["drift"][...,j].mean()*1.e6))
    results["amplitudes"]=rows;results["checks"]=meta;save(out,results)
    result(dict(roots=ROOTS,n=len(POP),logical=int(np.prod(y.shape[:-1])),calls=sum(t["calls"]for t in meta),
             gap=max(t["gap"] for t in meta),above=max(t["over"] for t in meta),methods=LABELS))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);v,b=run(r,i,retrieve(r,i),load_control(["fuse"]),weigh())
        np.savez(out/"tested.npz",**v);result(b)
