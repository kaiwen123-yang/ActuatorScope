"""Blind 482 comparison of finite-movement planning interventions in an actually executed loop."""
from mx_tjplan import (SOURCE_J,POP,DIR,link,plans,tag,KIND,T,Task,result,verify,dep,export,Path,os,sys,np,json)
from mx_tgref import (FILES,view,get,NAMES as BASE,sw_sample,plant,evaluate,weigh,load_control)
from tc_score import save,evaluate as compare
NAMES=(*BASE,*KIND[:-1])
PAIRS=(("paired","coarse"),("paired","tiny"),("small","tiny"),("paired","single"),("paired","direct"),
       ("paired","nofee"),("paired","no_model"),("matched_new","matched_old"),("read_old","coarse"),
       ("read_new","paired"),("pure_new","paired"))
SRC=tuple(dict.fromkeys(SOURCE_J+FILES+("mx_tjexec.py","mx_tgref.py","tc_score.py",
                   DIR/"tgref/summary/done.json",DIR/"tjplan/summary/done.json")))
def locked(r,i):
    with np.load(verify(DIR/"tjplan"/tag(r,i))/"planned.npz")as q:return dict(q)
def run(r,i):
    d=plans(r,i,("cmd","raw"));base=get(r,i);p=locked(r,i)
    m=load_control(["fuse"]);weights=weigh();s=sw_sample(r,i)
    y=[];calls=0;gap=0.;prefix=0.;changes=[];amps=[];rates=[]
    for h,w in enumerate(weights):
        for rep in (0,1):
            for z,den in enumerate((2,4)):
                j=2*h+z;slot=h*4+rep*2+z
                R=d["raw"][j].astype(float)
                old=base["hold"][slot]
                np.testing.assert_array_equal(old[:25],d["cmd"][j])
                bank={};scores=[];diff=[];siz=[];bound=[]
                for name,u,H in zip(KIND,p["alpha"][j],p["H"][j],strict=True):
                    key=(u.tobytes(),H.tobytes())
                    v=(T@u).reshape(39,6)
                    if key not in bank:
                        q=evaluate(s,m,w[0],r,i,0,den,rep,v,H,R)
                        bank[key]=q;calls+=1
                    q=bank[key]
                    prefix=max(prefix,float(abs(q["cmd"][:30]-old[:30]).max()))
                    scores.append(q["y"]);diff.append(q["cmd"][25:]-old[25:])
                    siz.append(abs(v).max());bound.append(q["bounds"])
                gap=max(gap,float(abs(scores[-1]-base["y"][slot,BASE.index("coarse")]).max()))
                y.append(scores[:-1]);changes.append(diff[:-1]);amps.append(siz[:-1]);rates.append(bound[:-1])
    plant.robot.cache_clear()
    assert gap<1.e-7 and prefix<1.e-12 and np.isfinite(y).all()
    return dict(y=np.asarray(y),deviation=np.asarray(changes,dtype="f"),dose=np.array(amps),bound=np.array(rates)),dict(
        root=r,parent=i,gap=gap,prefix=prefix,calls=calls,logical=len(KIND)*12)
def plan():
    p={tag(r,i):Task("mx_tjexec.py",(r,i),files=SRC+(link(r,i),DIR/"tjplan"/tag(r,i)/"done.json",
        DIR/"tgref"/tag(r,i)/"done.json"))for r,i in POP}
    p["summary"]=Task("mx_tjexec.py",("summary",),tuple(p))
    return p
def grade(out):
    labels=[];doses=[];checks=[]
    for r,i in POP:
        p=dep(tag(r,i));checks.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"observed.npz")as v:
            labels.append(np.concatenate((get(r,i)["y"],v["y"]),1))
            doses.append(np.stack((v["dose"],v["bound"],abs(v["deviation"]).max((2,3))),2))
    y=np.stack(labels);d=np.stack(doses);a=compare(y,NAMES,POP,PAIRS)
    q=[]
    for j,k in enumerate(KIND[:-1]):
        v=d[:,:,j];u=v[...,0]
        q.append(dict(method=k,parents=len(POP),cells=u.size,active=int((u>1.e-10).sum()),
                    planned_mean_urad=u.mean()*1.e6,planned_max_urad=u.max()*1.e6,shadow_max_urad=v[...,1].max()*1.e6,
                    actual_max_urad=v[...,2].max()*1.e6,actual_mean_urad=v[...,2].mean()*1.e6))
    assert abs(d[:,:,KIND.index("matched_new"),0]-d[:,:,KIND.index("matched_old"),0]).max()<1.e-10
    a.update(doses=q,checks=checks);save(out,a)
    result(dict(n=len(POP),methods=NAMES,logical=int(np.prod(y.shape[:-1])),extra_calls=sum(c["calls"]for c in checks),
                reference_gap=max(c["gap"]for c in checks),prefix=max(c["prefix"]for c in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        v,h=run(*map(int,sys.argv[1:]))
        np.savez(out/"observed.npz",**v);result(h)
